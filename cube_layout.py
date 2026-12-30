#!/usr/bin/env python
"""Where each sticker really sits on one cube (SPEC 5.4). Writes <out>/cube_<hand>.json.

One fit of all marker poses and all cube poses to the corners in both eyes. It never opens a
Vive file, and it never writes into the session folder. The recording used here may not be used
as a test later.

Example:
  python cube_layout.py --session REC-decrypted --rig rig.json \\
      --stereo calib/head_camera_SERIAL.json --hand right --out calib
"""
from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

import read_cube
from vb import cube_pose, ego, geom, limits
from vb.rig import HANDS, load_rig
from vb.stop import Stop, run_main

# SPEC? "pictures from different directions" (SPEC 5.4) has no number, and vb/limits.py has none.
# A pair counts only if the camera looked at it from directions this far from their mean.
PAIR_SPREAD_MIN_DEG = 5.0     # proposal; move to vb/limits.py
# speed only, not a limit: most pictures of one combination of markers that go into the fit
MAX_PICTURES_PER_SET = 60
MAX_ITERATIONS = 60


# ------------------------------------------------------------------ collecting
def layout_picture(context, left, right) -> tuple:
    """(seen twice, IDs left out, corners of each eye) of one picture, in this process or a worker."""
    dictionary, ids = context
    a = cube_pose.find_markers(left, dictionary, ids)
    b = cube_pose.find_markers(right, dictionary, ids)
    twice = a.duplicates | b.duplicates
    out = [i for f in (a, b) for i, how in f.how.items() if how != "own" and i not in twice]
    eyes = tuple({i: c for i, c in f.corners.items() if i not in twice and f.how[i] == "own"}
                 for f in (a, b))
    return twice, out, eyes


def collect(session, rig, hand: str, workers: int = 1) -> tuple:
    """([{video_frame, eyes: (left corners, right corners)}], duplicates, left out) for the pictures
    with two or more markers of this hand. Only markers whose edge correction was measured on their
    own are used: a steep face with the shift of the others would pull the sticker places.
    left out: ID -> how often a marker in one eye of one picture was dropped for that."""
    ids = set(rig.ids(hand))
    pictures, duplicates, left_out = [], {}, {}
    bar = tqdm(total=session.pictures, desc="finding markers", unit="pic", mininterval=1.0)
    pictures_of = ((v, None if t is None else (left, right)) for v, t, left, right in session.frames())
    for v, result in read_cube.in_order(layout_picture, (rig.dictionary, ids), pictures_of, workers):
        bar.update(1)
        if result is None:  # no time
            continue
        twice, dropped, eyes = result
        for i in twice:
            duplicates[i] = duplicates.get(i, 0) + 1
        for i in dropped:
            left_out[i] = left_out.get(i, 0) + 1
        if len(set(eyes[0]) | set(eyes[1])) >= 2:
            pictures.append({"video_frame": v, "eyes": eyes})
    bar.close()
    return pictures, duplicates, left_out


# ------------------------------------------------------------------ starting values, from the data
def marker_from_stereo(stereo, side_m: float, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """T_C0_M of one marker from its triangulated corners. No two-fold answer, unlike one eye."""
    a = cv2.undistortPoints(left[:, None], stereo.K0, stereo.D0)[:, 0]
    b = cv2.undistortPoints(right[:, None], stereo.K1, stereo.D1)[:, 0]
    X = cv2.triangulatePoints(np.eye(3, 4), stereo.T_C1_C0[:3], a.T, b.T)
    return rigid(cube_pose.marker_corners(side_m), (X[:3] / X[3]).T)


def rigid(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Best rigid pose T with Q = T @ P (Kabsch)."""
    p, q = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - p).T @ (Q - q))
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ d @ U.T
    return geom.make(R, q - R @ p)


# SPEC? 5.4 asks for 20 pictures for each pair. Only pictures in which BOTH eyes see both markers
# count here (stricter): one eye alone has two answers for a single square.
def pair_data(stereo, rig, pictures: list) -> dict:
    """(i, j) -> {"relative": [T_Mi_Mj], "directions": [where the camera is, seen from marker i]}
    from the pictures in which both eyes see both markers."""
    out = {}
    for pic in pictures:
        left, right = pic["eyes"]
        poses = {i: marker_from_stereo(stereo, rig.side_m(i), left[i], right[i])
                 for i in sorted(set(left) & set(right))}
        for i, j in combinations(sorted(poses), 2):
            d = out.setdefault((i, j), {"relative": [], "directions": []})
            d["relative"].append(geom.inv(poses[i]) @ poses[j])
            eye = geom.inv(poses[i])[:3, 3]
            d["directions"].append(eye / np.linalg.norm(eye))
    return out


def spread_deg(directions: list) -> float:
    """Largest angle between a viewing direction and the mean direction."""
    d = np.array(directions)
    mean = d.mean(0)
    mean /= np.linalg.norm(mean)
    return float(np.degrees(np.arccos(np.clip(d @ mean, -1, 1)).max()))


def typical(poses: list) -> np.ndarray:
    """Mean of the poses near the middle one (the medoid), so that bad pictures do not count."""
    sample = poses[::max(1, len(poses) // 200)]
    R = np.array([T[:3, :3] for T in sample])
    centre = sample[int(np.argmax(np.einsum("aij,bij->ab", R, R).sum(1)))]
    near = [T for T in poses
            if geom.pose_error(centre, T)[1] < np.radians(20) and geom.pose_error(centre, T)[0] < 0.02]
    return geom.mean_pose(near or [centre])


def groups(edges: dict) -> list:
    """Sets of markers that are linked through usable pairs."""
    out = []
    for i, j in edges:
        joined = {i, j}
        for g in [g for g in out if g & joined]:
            joined |= g
            out.remove(g)
        out.append(joined)
    return out


def chain(group: set, edges: dict) -> dict:
    """T_root_M for each marker of the group, along the pairs with the most pictures."""
    root = min(group)
    T = {root: np.eye(4)}
    while len(T) < len(group):
        n, i, j = max((edges[e]["n"], *e) for e in edges if (e[0] in T) != (e[1] in T) and set(e) <= group)
        if i in T:
            T[j] = T[i] @ edges[(i, j)]["T"]
        else:
            T[i] = T[j] @ geom.inv(edges[(i, j)]["T"])
    return T


def choose(pictures: list, group: set) -> list:
    """Pictures with two or more markers of the group; at most MAX_PICTURES_PER_SET of each combination."""
    sets = {}
    for pic in pictures:
        seen = tuple(sorted((set(pic["eyes"][0]) | set(pic["eyes"][1])) & group))
        if len(seen) >= 2:
            sets.setdefault(seen, []).append(pic)
    out = []
    for same in sets.values():
        pick = np.linspace(0, len(same) - 1, min(len(same), MAX_PICTURES_PER_SET)).round().astype(int)
        out += [same[k] for k in pick]
    return sorted(out, key=lambda p: p["video_frame"])


# ------------------------------------------------------------------ the joint fit
def _observations(stereo, rig, pic: dict, markers: dict) -> list:
    """[(view, marker id, corners in the marker frame)] for each marker and eye of one picture."""
    out = []
    eyes = ((pic["eyes"][0], stereo.K0, stereo.D0, None), (pic["eyes"][1], stereo.K1, stereo.D1, stereo.T_C1_C0))
    for found, K, D, T in eyes:
        for i in sorted(set(found) & set(markers)):
            c = cube_pose.marker_corners(rig.side_m(i))
            out.append((cube_pose._View(K, D, T, c, found[i]), i, c))
    return out


def start_pose(stereo, rig, pic: dict, markers: dict):
    """T_C0_Q of one picture with the current marker places, or None."""
    views, starts = [], []
    eyes = ((pic["eyes"][0], stereo.K0, stereo.D0, None), (pic["eyes"][1], stereo.K1, stereo.D1, stereo.T_C1_C0))
    for found, K, D, T in eyes:
        ids = sorted(set(found) & set(markers))
        if not ids:
            continue
        obj = np.vstack([cube_pose.marker_corners(rig.side_m(i)) @ markers[i][:3, :3].T + markers[i][:3, 3]
                         for i in ids])
        img = np.vstack([found[i] for i in ids])
        views.append(cube_pose._View(K, D, T, obj, img))
        if len(ids) >= 2:
            starts += [T0 if T is None else geom.inv(T) @ T0 for T0 in cube_pose._sqpnp(obj, img, K, D)]
        else:  # one marker in this eye: both answers, the other eye decides
            n, rvecs, tvecs, _ = cv2.solvePnPGeneric(cube_pose.marker_corners(rig.side_m(ids[0])), img, K, D,
                                                     flags=cv2.SOLVEPNP_IPPE_SQUARE)
            for k in range(n):
                T0 = geom.make(cv2.Rodrigues(rvecs[k])[0], tvecs[k]) @ geom.inv(markers[ids[0]])
                starts.append(T0 if T is None else geom.inv(T) @ T0)
    fits = [f for f in (cube_pose._refine(views, T0) for T0 in starts) if f]
    return min(fits, key=lambda f: f[0])[1] if fits else None


def _linearise(obs: list, x: np.ndarray, markers: dict, order: list) -> tuple:
    """(errors, derivative by the picture pose, derivative by the free marker poses) of one picture.
    The pose of a marker moves as R <- exp(w) R, t <- t + v. order: the free markers."""
    Rq = cv2.Rodrigues(x[:3])[0]
    r, Jp, Jm = [], [], []
    for view, i, corners in obs:
        R, t = markers[i][:3, :3], markers[i][:3, 3]
        turned = corners @ R.T
        res, J = view.residual(x, turned + t)
        M = np.zeros((len(res), 6 * len(order)))
        if i in order:
            k = 6 * order.index(i)
            by_point = J[:, 3:6] @ Rq  # derivative of the pixels by a corner in the cube frame
            for c in range(4):
                a = turned[c]
                skew = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
                M[2 * c:2 * c + 2, k:k + 3] = -by_point[2 * c:2 * c + 2] @ skew
                M[2 * c:2 * c + 2, k + 3:k + 6] = by_point[2 * c:2 * c + 2]
        r.append(res)
        Jp.append(J)
        Jm.append(M)
    return np.concatenate(r), np.vstack(Jp), np.vstack(Jm)


def _cost(errors: list) -> float:
    """soft-L1 as in cube_pose."""
    f = limits.ROBUST_SCALE_PX
    return float(sum(f * f * np.sum(np.sqrt(1 + (r / f) ** 2) - 1) for r in errors))


def joint_fit(observations: list, poses: list, markers: dict) -> tuple:
    """Fit all picture poses (T_C0_Q) and marker poses (T_Q_M) together. Levenberg-Marquardt; the
    picture poses are taken out of the equations first (they do not depend on each other).
    The marker with the lowest ID is held, which fixes the frame. -> (poses, markers, errors)"""
    order = sorted(markers)[1:]
    xs = [np.r_[cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3]] for T in poses]
    markers = dict(markers)
    n = 6 * len(order)
    damping = 1e-4
    lin = [_linearise(o, x, markers, order) for o, x in zip(observations, xs)]
    cost = _cost([l[0] for l in lin])
    bar = tqdm(total=MAX_ITERATIONS, desc="fitting the sticker places", unit="step", mininterval=1.0)
    for _ in range(MAX_ITERATIONS):
        bar.update(1)
        S, g = np.zeros((n, n)), np.zeros(n)
        blocks = []
        for r, Jp, Jm in lin:
            w = 1.0 / np.sqrt(1 + (r / limits.ROBUST_SCALE_PX) ** 2)
            Hpp = Jp.T @ (w[:, None] * Jp)
            Hpp += damping * np.diag(np.diag(Hpp)) + 1e-12 * np.eye(6)
            Hpm = Jp.T @ (w[:, None] * Jm)
            gp = Jp.T @ (w * r)
            inv_pp = np.linalg.inv(Hpp)
            S += Jm.T @ (w[:, None] * Jm) - Hpm.T @ inv_pp @ Hpm
            g += Jm.T @ (w * r) - Hpm.T @ inv_pp @ gp
            blocks.append((inv_pp, Hpm, gp))
        S += damping * np.diag(np.diag(S)) + 1e-12 * np.eye(n)
        dm = -np.linalg.solve(S, g)
        new_markers = dict(markers)
        for k, i in enumerate(order):
            w, v = dm[6 * k:6 * k + 3], dm[6 * k + 3:6 * k + 6]
            new_markers[i] = geom.make(geom.exp_so3(w) @ markers[i][:3, :3], markers[i][:3, 3] + v)
        new_xs = [x - inv_pp @ (gp + Hpm @ dm) for x, (inv_pp, Hpm, gp) in zip(xs, blocks)]
        new_lin = [_linearise(o, x, new_markers, order) for o, x in zip(observations, new_xs)]
        new_cost = _cost([l[0] for l in new_lin])
        if new_cost < cost:
            done = cost - new_cost < 1e-7 * cost
            xs, markers, lin, cost = new_xs, new_markers, new_lin, new_cost
            damping = max(damping / 10, 1e-7)
            if done:
                break
        else:
            damping *= 10
            if damping > 1e6:
                break
    bar.close()
    out = [geom.make(cv2.Rodrigues(x[:3])[0], x[3:]) for x in xs]
    return out, markers, [l[0] for l in lin]


def align_to_cad(rig, hand: str, markers: dict) -> dict:
    """The frame of the cube is free in the fit: choose it so that all measured corners are
    as near as possible to their CAD places."""
    P, Q = [], []
    for i, T in sorted(markers.items()):
        c = cube_pose.marker_corners(rig.side_m(i))
        cad = rig.T_Q_M(hand, i)
        P.append(c @ T[:3, :3].T + T[:3, 3])
        Q.append(c @ cad[:3, :3].T + cad[:3, 3])
    G = rigid(np.vstack(P), np.vstack(Q))
    return {i: G @ T for i, T in markers.items()}


# ------------------------------------------------------------------ the whole job
def layout(session, stereo, rig, hand: str, workers: int = 1) -> dict:
    """The content of cube_<hand>.json without the inputs. rig must still have the CAD places."""
    pictures, duplicates, left_out = collect(session, rig, hand, workers)
    many = [i for i, n in sorted(duplicates.items()) if n > limits.DUPLICATE_MAX_PICTURES]
    if many:
        raise Stop("duplicate_id", f"marker {many[0]} is seen twice in one picture in {duplicates[many[0]]} "
                                   "pictures. Take the second sticker with this ID out of the view.")
    print("comparing the marker pairs ...", file=sys.stderr, flush=True)
    edges, pairs = {}, {}
    for pair, data in sorted(pair_data(stereo, rig, pictures).items()):
        n, spread = len(data["relative"]), spread_deg(data["directions"])
        used = n >= limits.STICKER_MIN_PICTURES and spread >= PAIR_SPREAD_MIN_DEG
        pairs[f"{pair[0]}-{pair[1]}"] = {"pictures": n, "spread_deg": round(spread, 1), "used": used}
        if used:
            edges[pair] = {"n": n, "T": typical(data["relative"])}
    linked = groups(edges)
    if not linked:
        # SPEC? section 6 has no code for "too few pictures of any pair"; `coverage` is the nearest
        raise Stop("coverage", f"no two markers were seen together by both eyes in "
                               f"{limits.STICKER_MIN_PICTURES} pictures from different directions. "
                               "Record again and turn the cube slowly, two faces in view.")
    group = max(linked, key=lambda g: (len(g), sum(e["n"] for k, e in edges.items() if set(k) <= g)))
    markers = chain(group, edges)
    used, poses = [], []
    for pic in tqdm(choose(pictures, group), desc="start poses", unit="pic", mininterval=1.0):
        T = start_pose(stereo, rig, pic, markers)
        if T is not None:
            used.append(pic)
            poses.append(T)
    observations = [_observations(stereo, rig, p, markers) for p in used]
    poses, markers, errors = joint_fit(observations, poses, markers)
    markers = align_to_cad(rig, hand, markers)
    rms = float(np.sqrt(np.mean(np.concatenate(errors) ** 2)))

    by_marker = {i: [] for i in markers}
    for obs, r in zip(observations, errors):
        for k, (_, i, _) in enumerate(obs):
            by_marker[i].append(r[8 * k:8 * k + 8])
    out, wrong = {}, []
    for i in rig.ids(hand):
        cad = rig.T_Q_M(hand, i)
        item = {"face": rig.face(i), "side_mm": 1000 * rig.side_m(i), "measured": i in markers}
        item["T_Q_M"] = (markers[i] if i in markers else cad).tolist()
        if i in markers:
            shift_m, turn = geom.pose_error(cad, markers[i])
            item.update(shift_mm=1000 * shift_m, shift_deg=float(np.degrees(turn)), pictures=len(by_marker[i]),
                        rms_px=float(np.sqrt(np.mean(np.concatenate(by_marker[i]) ** 2))))
            if shift_m > limits.STICKER_POS_M or np.degrees(turn) > limits.STICKER_ROT_DEG:
                wrong.append(f"{i} ({rig.face(i)}): {1000 * shift_m:.1f} mm, {np.degrees(turn):.1f} deg")
        out[str(i)] = item
    if wrong:
        raise Stop("sticker", f"not where the CAD has it: {'; '.join(wrong)}. Wrong face or wrong size: "
                              "compare the stickers with MARKERS.md.")
    if rms > limits.HIGH_ERROR_PX:
        raise Stop("sticker", f"the sticker places do not explain the pictures ({rms:.2f} px). Check that no "
                              "sticker is loose, bent or on the wrong face, and record again.")
    return {"hand": hand, "markers": out, "left_out_not_own": {str(i): n for i, n in sorted(left_out.items())}, "pairs": pairs, "rms_px": rms, "pictures_used": len(used),
            "pictures_with_two_markers": len(pictures), "_used": used}


def distance_value(stereo, rig, hand: str, pictures: list) -> dict:
    """check_distance with the fitted places (rig must hold them already)."""
    poses = []
    for pic in tqdm(pictures, desc="distance check", unit="pic", mininterval=1.0):
        left, right = (cube_pose.Found(corners=c) for c in pic["eyes"])
        poses.append(cube_pose.solve_cube(rig, stereo, hand, left, right))
    return vars(ego.check_distance(poses)).copy()


def parse(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Real place of every sticker of one cube. Example: python cube_layout.py "
                    "--session REC-decrypted --rig rig.json --stereo calib/head_camera_SERIAL.json "
                    "--hand right --out calib")
    ap.add_argument("--session", required=True, help="decrypted session folder, recorded for this")
    ap.add_argument("--rig", required=True)
    ap.add_argument("--stereo", required=True)
    ap.add_argument("--hand", required=True, choices=HANDS)
    ap.add_argument("--out", required=True, help="folder for cube_<hand>.json, normally calib")
    ap.add_argument("--force", action="store_true")
    read_cube.add_workers_option(ap)
    args = ap.parse_args(argv)
    if read_cube.inside(Path(args.out), Path(args.session)):
        ap.error("--out must not be inside the session folder: the recording is never written to")
    return args


def main(argv=None) -> None:
    args = parse(argv)
    cv2.setNumThreads(4)  # SPEC 0.8
    rig = load_rig(args.rig)
    target = Path(args.out) / f"cube_{args.hand}.json"
    if target.exists() and not args.force:
        raise Stop("exists", f"{target} exists already. Give another --out, or add --force.")
    session, stereo = read_cube.open_session(args.session, args.stereo)
    print("checking the lens calibration against the pictures", file=sys.stderr, flush=True)
    miss = read_cube.stereo_check(session, stereo)
    result = layout(session, stereo, rig, args.hand,
                    args.workers or read_cube.default_workers())
    used = result.pop("_used")

    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".new")
    folder = Path(args.session).resolve()
    video = read_cube.entry(folder / "video.h265")
    # the fitted places are loaded through the same function that will read them later
    read_cube.write_json(part, {"hand": args.hand, "markers": result["markers"]})
    try:
        rig.use_layout(part)
        distance = distance_value(stereo, rig, args.hand, used)
    finally:
        part.unlink()
    result["inputs"] = {"session": {"path": str(folder), "sha256": video["sha256"]},
                        "video": video,
                        "timing": read_cube.entry(folder / ego.TIMING),
                        "rig": read_cube.entry(args.rig),
                        "stereo": read_cube.entry(args.stereo, source=stereo.source, serial=stereo.serial)}
    result["epipolar_miss_px"] = miss.median_px
    result["epipolar_status"] = miss.status
    result["distance"] = distance
    read_cube.write_json(target, result)

    for i, m in result["markers"].items():
        if m["measured"]:
            print(f"marker {i:>2} {m['face']:11} {m['shift_mm']:5.2f} mm {m['shift_deg']:5.2f} deg from CAD")
        else:
            print(read_cube.red(f"marker {i:>2} {m['face']:11} not measured: CAD place kept"), file=sys.stderr)
    print(f"fit: {result['rms_px']:.2f} px from {result['pictures_used']} pictures")
    print(read_cube.red(distance["line"]) if distance["red"] else distance["line"], file=sys.stderr)
    print(f"written: {target}\nDo not use this recording as a test.")


if __name__ == "__main__":
    sys.exit(run_main(main))
