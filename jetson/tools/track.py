#!/usr/bin/env python3
"""Model the two cubes from their own recordings, then track another recording and compare it with the trackers.

    .venv/bin/python track.py        (the project's python)

1. Cube model: where each sticker really is, from takes/model_right and takes/model_left (stickers stay where they are).
2. Camera pose and tracker-to-cube offsets: from the same two takes.
3. Test: takes/calib_all_1, which was used for neither. Camera cube pose against the tracker's prediction.
Writes tools/cube_model.json and ~/vive_recordings/track_calib_all_1/. PROVISIONAL camera calibration.
"""
import csv, json, pickle, sys
from pathlib import Path
import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import solve_view as sv
from solve_view import PROJECT, T_of, x_of
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
import cube_layout
from vb import cube_pose, geom, rig as R
from vb.vive_io import load_vive

OUT = Path.home() / "vive_recordings/track_calib_all_1"
CACHE = TOOLS / "cache"
HANDS = ("right", "left")


def angle(A, B):
    return np.degrees(np.arccos(np.clip((np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2, -1, 1)))


def sightings(name, rig, stereo):
    """{picture time: {marker: T_camera_marker}} of one take; cached because reading video is slow."""
    f = CACHE / f"seen_{name}.pkl"
    if f.is_file():
        return pickle.loads(f.read_bytes())
    out = {}
    for t, i, T in sv.observe(PROJECT / "takes" / name, rig, stereo):
        out.setdefault(t, {})[i] = T
    f.write_bytes(pickle.dumps(out))
    print(f"read {name}: {len(out)} pictures with a marker", flush=True)
    return out


def cube_from(marks, model, rig):
    """T_camera_cube from all markers of one picture: rigid fit of their 3D corners."""
    P, Q = [], []
    for i, T in marks.items():
        c = cube_pose.marker_corners(rig.side_m(i))
        P.append(geom.inv(np.eye(4)) @ np.c_[c, np.ones(4)].T)
        Q.append(T @ np.c_[c, np.ones(4)].T)
        P[-1] = model[i] @ P[-1]
    return cube_layout.rigid(np.hstack(P)[:3].T, np.hstack(Q)[:3].T)


def build_model(seen, start, rig):
    model = dict(start)
    pictures = [{i: T for i, T in m.items() if i in model} for m in seen.values()]
    pictures = [m for m in pictures if len(m) >= 2]
    for _ in range(25):
        cand = {i: [] for i in model}
        for m in pictures:
            Q = cube_from(m, model, rig)
            for i, T in m.items():
                cand[i].append(geom.inv(Q) @ T)
        for i, c in cand.items():
            if len(c) >= 10:
                c = np.array(c)
                mid = np.median(c[:, :3, 3], 0)
                keep = np.linalg.norm(c[:, :3, 3] - mid, axis=1) < 0.012
                if keep.sum() >= 10:
                    model[i] = geom.mean_pose(c[keep])
        # the cube frame itself is free: keep it where the starting model has it
        P, Q = [], []
        for i in model:
            c = np.c_[cube_pose.marker_corners(rig.side_m(i)), np.ones(4)].T
            P.append((model[i] @ c)[:3].T)
            Q.append((start[i] @ c)[:3].T)
        G = cube_layout.rigid(np.vstack(P), np.vstack(Q))
        model = {i: G @ T for i, T in model.items()}
    return model, {i: len(c) for i, c in cand.items()}, len(pictures)


def main():
    rig = R.load_rig(PROJECT / "rig.json")
    stereo = R.load_stereo(next((PROJECT / "calib").glob("head_camera_*[0-9].json")))
    cv2.setNumThreads(1)
    sol = json.loads((TOOLS / "view_solution.json").read_text())
    face_id = {(m["hand"], m["face"]): int(i) for i, m in sol["markers"].items()}
    start = {}
    for i, m in sol["markers"].items():
        turn = np.eye(4)
        turn[:3, :3] = Rot.from_euler("z", 90 * round(m["roll_deg"] / 90), degrees=True).as_matrix()
        start[int(i)] = rig.T_Q_M(m["hand"], face_id[m["hand"], m["on_face"]]) @ turn

    takes = {n: sightings(n, rig, stereo) for n in ("model_right", "model_left", "calib_all_1")}
    model, saved = {}, {}
    for h in HANDS:
        ids = rig.ids(h)
        part, n, pictures = build_model(takes[f"model_{h}"], {i: start[i] for i in ids}, rig)
        model.update(part)
        print(f"{h} cube model from {pictures} pictures with two or more markers:")
        for i in ids:
            shift, turn = geom.pose_error(start[i], part[i])
            print(f"   {i}: {1000 * shift:4.1f} mm, {np.degrees(turn):4.1f} deg from 'on that face, turned that way'  n={n[i]}")
            saved[i] = {"hand": h, "T_Q_M": part[i].tolist(), "shift_mm": 1000 * shift,
                        "turn_deg": float(np.degrees(turn)), "pictures": n[i]}
    (TOOLS / "cube_model.json").write_text(json.dumps(saved, indent=1))

    def poses(name, hand):
        ids = set(rig.ids(hand))
        out = []
        for t, marks in sorted(takes[name].items()):
            m = {i: T for i, T in marks.items() if i in ids}
            if m:
                out.append((t, cube_from(m, model, rig), len(m)))
        return out

    vive = {n: load_vive(PROJECT / "takes" / n / "vive", rig) for n in takes}

    def track_at(name, hand, t, slow):
        tr = vive[name][hand]
        if slow:
            return sv.tracker_at(tr, t)
        k = np.searchsorted(tr.t_us, t)
        if k <= 0 or k >= len(tr.t_us) or not (tr.ok[k - 1] and tr.ok[k]):
            return None
        w = (t - tr.t_us[k - 1]) / (tr.t_us[k] - tr.t_us[k - 1])
        T = geom.mean_pose(np.array([tr.T_W_X[k - 1], tr.T_W_X[k]]))
        T[:3, 3] = (1 - w) * tr.T_W_X[k - 1][:3, 3] + w * tr.T_W_X[k][:3, 3]
        return T

    # fit camera pose and tracker->cube on the two model takes (slow pictures with two or more markers)
    fit_data = []
    for k, h in enumerate(HANDS):
        for t, C, n in poses(f"model_{h}", h):
            W = track_at(f"model_{h}", h, t, True)
            if W is not None and n >= 2:
                fit_data.append((k, W, C))
    K = np.array([d[0] for d in fit_data])
    W = np.array([d[1] for d in fit_data])
    C = np.array([d[2] for d in fit_data])
    pts = np.array([[0, 0, 0, 1], [.05, 0, 0, 1], [0, .05, 0, 1], [0, 0, .05, 1]], float).T

    def resid(x):
        Ci = geom.inv(T_of(x[:6]))
        B = np.array([T_of(x[6:12]), T_of(x[12:18])])
        return ((Ci @ W @ B[K]) @ pts - C @ pts)[:, :3].ravel()

    T_W_C = np.array(sol["T_W_C"])
    B0 = [geom.mean_pose(np.array([geom.inv(w) @ T_W_C @ c for k, w, c in fit_data if k == j])) for j in range(2)]
    fit = least_squares(resid, np.r_[x_of(T_W_C), x_of(B0[0]), x_of(B0[1])], loss="soft_l1", f_scale=0.006, max_nfev=200)
    T_W_C = T_of(fit.x[:6])
    T_Tr_Q = {"right": T_of(fit.x[6:12]), "left": T_of(fit.x[12:18])}
    print(f"camera and offsets fitted on {len(fit_data)} pictures; camera at {np.round(T_W_C[:3, 3], 3).tolist()} m")

    # small constant delay between picture arrival and tracker time, from the model takes only
    def delay_error(dt):
        e = []
        for h in HANDS:
            for t, c, n in poses(f"model_{h}", h)[::3]:
                w = track_at(f"model_{h}", h, t + dt, False)
                if w is not None and n >= 2:
                    e.append(np.linalg.norm((T_W_C @ c)[:3, 3] - (w @ T_Tr_Q[h])[:3, 3]))
        return float(np.mean(np.minimum(e, 0.03)))

    dt = min(np.arange(-120000, 121000, 10000), key=delay_error)
    print(f"picture time correction {dt / 1000:+.0f} ms")

    # test on the other recording
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(6, 2, figsize=(16, 15), sharex="col")
    summary = {}
    t0 = min(takes["calib_all_1"])
    for col, h in enumerate(HANDS):
        rows = []
        for t, c, n in poses("calib_all_1", h):
            w = track_at("calib_all_1", h, t + dt, False)
            if w is None:
                continue
            a, b = T_W_C @ c, w @ T_Tr_Q[h]
            slow = sv.tracker_at(vive["calib_all_1"][h], t + dt) is not None
            rows.append(((t - t0) / 1e6, a, b, n, slow, 1000 * np.linalg.norm(a[:3, 3] - b[:3, 3]), angle(a, b)))
        sec = np.array([r[0] for r in rows])
        A = np.array([r[1] for r in rows])
        B = np.array([r[2] for r in rows])
        two = np.array([r[3] >= 2 for r in rows])
        slow = np.array([r[4] for r in rows])
        ep = np.array([r[5] for r in rows])
        er = np.array([r[6] for r in rows])
        summary[h] = {}
        print(f"{h.upper()} on the test recording:")
        for label, use in (("2+ markers, slow", two & slow), ("2+ markers, all", two), ("every picture", two | ~two)):
            if use.sum():
                s = [np.median(ep[use]), np.percentile(ep[use], 90), np.median(er[use]), np.percentile(er[use], 90)]
                summary[h][label] = [int(use.sum())] + [round(float(v), 2) for v in s]
                print(f"   {label:18} n={use.sum():5d}  position typical {s[0]:.1f} mm, 9/10 under {s[1]:.1f}"
                      f"   rotation typical {s[2]:.1f} deg, 9/10 under {s[3]:.1f}")
        ref = B[0, :3, :3]
        rc = Rot.from_matrix(ref.T @ A[:, :3, :3]).as_rotvec(degrees=True)
        rt = Rot.from_matrix(ref.T @ B[:, :3, :3]).as_rotvec(degrees=True)
        good = two
        for r, (label, cam, tr) in enumerate(
                [(f"{n} (mm)", 1000 * A[:, j, 3], 1000 * B[:, j, 3]) for j, n in enumerate("xyz")]):
            ax = axes[r, col]
            ax.plot(sec, tr, ".", ms=1.5, label="tracker")
            ax.plot(sec[good], cam[good], ".", ms=1.5, label="camera")
            ax.set_ylabel(label)
        axes[3, col].plot(sec, np.linalg.norm(rt, axis=1), ".", ms=1.5)
        axes[3, col].plot(sec[good], np.linalg.norm(rc, axis=1)[good], ".", ms=1.5)
        axes[3, col].set_ylabel("turned from first pose (deg)")
        axes[4, col].plot(sec[good], ep[good], ".", ms=1.5, color="k")
        axes[4, col].set_ylabel("position difference (mm)")
        axes[4, col].set_ylim(0, 40)
        axes[5, col].plot(sec[good], er[good], ".", ms=1.5, color="k")
        axes[5, col].set_ylabel("rotation difference (deg)")
        axes[5, col].set_ylim(0, 20)
        axes[5, col].set_xlabel("seconds")
        axes[0, col].set_title(f"{h} gripper")
        axes[0, col].legend(markerscale=5)
        with open(OUT / f"{h}.csv", "w", newline="") as f:
            out = csv.writer(f)
            out.writerow("t_s markers slow cam_x cam_y cam_z trk_x trk_y trk_z cam_qx cam_qy cam_qz cam_qw "
                         "trk_qx trk_qy trk_qz trk_qw pos_diff_mm rot_diff_deg".split())
            for (s, a, b, n, sl, p, q) in rows:
                out.writerow([round(s, 3), n, int(sl), *np.round(a[:3, 3], 5), *np.round(b[:3, 3], 5),
                              *np.round(Rot.from_matrix(a[:3, :3]).as_quat(), 5),
                              *np.round(Rot.from_matrix(b[:3, :3]).as_quat(), 5), round(p, 2), round(q, 2)])
    fig.tight_layout()
    fig.savefig(OUT / "motion.png", dpi=110)
    (OUT / "summary.json").write_text(json.dumps(
        {"delay_ms": float(dt) / 1000, "T_W_C": T_W_C.tolist(),
         "T_Tr_Q": {h: T.tolist() for h, T in T_Tr_Q.items()}, "test": summary}, indent=1))
    print("saved", OUT)


if __name__ == "__main__":
    main()
