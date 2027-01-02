#!/usr/bin/env python3
"""Where the head camera is in the tracker world, and where every marker sits relative to its tracker.

    .venv/bin/python solve_view.py TAKE      (the project's python; TAKE has vive/ and camera/S_*)

For each picture with a marker seen by both eyes, taken while its tracker moved slowly:
    T_world_tracker * T_tracker_marker = T_world_camera * T_camera_marker
Unknowns: one camera pose and one pose per marker. Nothing is assumed about which face a sticker is on.
Writes tools/view_solution.json. PROVISIONAL: it rests on the provisional camera calibration.
"""
import json, sys
from pathlib import Path
import numpy as np

TOOLS = Path(__file__).resolve().parent
PROJECT = TOOLS.parent.parent
sys.path.insert(0, str(PROJECT))
import cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
import cube_layout, read_cube
from vb import cube_pose, ego, geom, rig as R
from vb.vive_io import load_vive

STEP = 3                              # every third picture
MAX_M_S, MAX_DEG_S = 0.08, 25.0       # "slow": a time error of 10 ms then moves under 1 mm


def T_of(x):
    T = np.eye(4)
    T[:3, :3] = Rot.from_rotvec(x[:3]).as_matrix()
    T[:3, 3] = x[3:]
    return T


def x_of(T):
    return np.r_[Rot.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]


def picture(context, left, right):
    dictionary, ids = context
    out = []
    for gray in (left, right):
        f = cube_pose.find_markers(gray, dictionary, ids)
        out.append({i: c for i, c in f.corners.items() if i not in f.duplicates and f.how[i] == "own"})
    return out


def observe(take, rig, stereo):
    session_dir = sorted((take / "camera").glob("S_*"))[-1]
    s = ego.EgoSession(session_dir, ego_nominal(session_dir))
    # The project's reader gives no time after a timing hiccup, which would drop the rest of the take.
    # record_head.py times every picture, so use those, on the same footing as the reader's times.
    meta = np.genfromtxt(session_dir / "h265_frame_meta.csv", delimiter=",", names=True, dtype=None, encoding=None)
    pts = np.full(s.pictures, np.nan)
    pts[meta["video_frame"].astype(int)] = meta["frame_pts_us"]
    offset = np.nanmedian(np.where(np.isfinite(s.t_us), s.t_us - pts, np.nan))
    frames = ((pts[v] + offset, (l, r)) for v, _, l, r in s.frames(step=STEP))
    ids = set(rig.ids())
    out = []
    for t, res in read_cube.in_order(picture, (rig.dictionary, ids), frames, 3):
        if res is None:
            continue
        for i in set(res[0]) & set(res[1]):
            side = rig.side_m(i)
            T = cube_layout.marker_from_stereo(stereo, side, res[0][i], res[1][i])
            out.append((float(t), int(i), T))
    return out


def ego_nominal(session_dir):
    return R.load_stereo(session_dir / "stereo_calibration.bin")


def tracker_at(track, t):
    """Pose at time t (us) if the tracker was tracked and slow then, else None."""
    k = np.searchsorted(track.t_us, t)
    lo, hi = np.searchsorted(track.t_us, [t - 1e5, t + 1e5])
    if k <= 0 or k >= len(track.t_us) or hi - lo < 10 or not track.ok[lo:hi].all():
        return None
    a, b = track.T_W_X[lo], track.T_W_X[hi - 1]
    dt = (track.t_us[hi - 1] - track.t_us[lo]) / 1e6
    shift, turn = geom.pose_error(a, b)
    if shift / dt > MAX_M_S or np.degrees(turn) / dt > MAX_DEG_S:
        return None
    return track.T_W_X[k]


def main():
    take = Path(sys.argv[1])
    rig = R.load_rig(PROJECT / "rig.json")
    stereo = R.load_stereo(next((PROJECT / "calib").glob("head_camera_*[0-9].json")))
    cv2.setNumThreads(1)
    seen = observe(take, rig, stereo)
    print("marker sightings in both eyes:", len(seen), flush=True)
    vive = load_vive(take / "vive", rig)
    hand_of = {i: h for h in ("right", "left") for i in rig.ids(h)}
    obs = []
    for t, i, T_C_M in seen:
        T = tracker_at(vive[hand_of[i]], t)
        if T is not None:
            obs.append((hand_of[i], i, T, T_C_M))
    count = {i: sum(o[1] == i for o in obs) for i in hand_of}
    obs = [o for o in obs if count[o[1]] >= 8]
    ids = sorted({o[1] for o in obs})
    print("used (tracker slow):", len(obs), "per marker:", {i: count[i] for i in ids}, flush=True)

    hands = ("right", "left")
    W = np.array([o[2] for o in obs])
    C = np.array([o[3][:3, 3] for o in obs])
    is_left = np.array([o[0] == "left" for o in obs])

    # start: every marker centre is within 23 mm of its cube's middle; solve camera pose and the two middles
    def centres(x):
        T = T_of(x[:6])
        c = np.where(is_left[:, None], x[9:12], x[6:9])
        in_world = np.einsum("nij,nj->ni", W[:, :3, :3], c) + W[:, :3, 3]
        return (C @ T[:3, :3].T + T[:3, 3] - in_world).ravel()

    cad_mid = {h: (geom.inv(rig.T_B_G_cad(h)) @ rig.T_B_Q)[:3, 3] for h in hands}
    rng = np.random.default_rng(0)
    best = None
    for k in range(24):
        x0 = np.r_[Rot.random(random_state=rng).as_rotvec(), np.mean(W[:, :3, 3], 0), cad_mid["right"], cad_mid["left"]]
        fit = least_squares(centres, x0, loss="soft_l1", f_scale=0.03, max_nfev=60)
        if best is None or fit.cost < best.cost:
            best = fit
    T_W_C = T_of(best.x[:6])
    print("start: camera at", np.round(T_W_C[:3, 3], 3).tolist(),
          "cube middles from tracker (mm)", np.round(best.x[6:] * 1000).astype(int).reshape(2, 3).tolist(), flush=True)

    start = [x_of(T_W_C)]
    for i in ids:
        cand = [geom.inv(o[2]) @ T_W_C @ o[3] for o in obs if o[1] == i]
        start.append(x_of(geom.mean_pose(np.array(cand))))
    x0 = np.concatenate(start)

    corner = {i: np.c_[cube_pose.marker_corners(rig.side_m(i)), np.ones(4)] for i in ids}
    K = np.array([ids.index(o[1]) for o in obs])
    P = np.array([corner[o[1]] for o in obs])                      # n x 4 x 4
    measured = np.array([corner[o[1]] @ o[3].T for o in obs])[..., :3]

    def resid(x):
        T_C_W = geom.inv(T_of(x[:6]))
        M = np.array([T_of(x[6 + 6 * k:12 + 6 * k]) for k in range(len(ids))])
        A = T_C_W @ W @ M[K]
        return (np.einsum("nij,nkj->nki", A, P)[..., :3] - measured).ravel()

    from scipy.sparse import lil_matrix
    S = lil_matrix((12 * len(obs), len(x0)), dtype=int)
    for n, k in enumerate(K):
        S[12 * n:12 * n + 12, 0:6] = 1
        S[12 * n:12 * n + 12, 6 + 6 * k:12 + 6 * k] = 1
    fit = least_squares(resid, x0, jac_sparsity=S, loss="soft_l1", f_scale=0.008, x_scale="jac", max_nfev=80)
    d = np.linalg.norm(resid(fit.x).reshape(len(obs), 4, 3), axis=2).mean(1) * 1000
    T_W_C = T_of(fit.x[:6])
    print("fit: typical %.1f mm, 9 of 10 under %.1f mm" % (np.median(d), np.percentile(d, 90)))

    out = {"take": str(take), "frame": "z-up world, as load_vive() and the dashboard", "T_W_C": T_W_C.tolist(),
           "fit_typical_mm": float(np.median(d)), "fit_p90_mm": float(np.percentile(d, 90)), "markers": {}}
    for k, i in enumerate(ids):
        h = hand_of[i]
        T = T_of(fit.x[6 + 6 * k:12 + 6 * k])
        cad = geom.inv(rig.T_B_G_cad(h)) @ rig.T_B_Q @ rig.T_Q_M(h, i)
        shift, turn = geom.pose_error(cad, T)
        mine = d[K == k]
        out["markers"][str(i)] = {"hand": h, "face": rig.face(i), "T_Tr_M": T.tolist(), "T_Tr_M_cad": cad.tolist(),
                                  "shift_mm": 1000 * shift, "turn_deg": float(np.degrees(turn)),
                                  "sightings": int((K == k).sum()), "residual_mm": float(np.median(mine))}
        print(f"  {h:5} {i} {rig.face(i):10} from CAD: {1000 * shift:5.1f} mm {np.degrees(turn):6.1f} deg"
              f"   residual {np.median(mine):4.1f} mm  n={int((K == k).sum())}")
    (TOOLS / "view_solution.json").write_text(json.dumps(out, indent=1))
    print("saved", TOOLS / "view_solution.json")


if __name__ == "__main__":
    main()
