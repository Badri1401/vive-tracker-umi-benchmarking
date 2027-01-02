#!/usr/bin/env python3
"""Head-worn mode: the camera moves with the cam tracker.     (the project's python)

    python head.py fit TAKE    find where the camera sits on the cam tracker (head offset recording)
    python head.py test TAKE   compare camera and trackers on another take with that offset; nothing fitted

    T_world_head(t) * T_head_camera * T_camera_cube(t)  =  T_world_tracker(t) * T_tracker_cube
The cube model and tracker->cube offsets come from track.py, so they must not have changed since.
"""
import json, sys
from pathlib import Path
import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import track as tk
import solve_view as sv
import cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from solve_view import PROJECT, T_of, x_of
from vb import geom, rig as R
from vb.vive_io import load_vive

OFFSET = TOOLS / "head_offset.json"
EDGE_PX = 750


def pose_at(tr, t):
    """Pose interpolated at time t (us), or None."""
    k = np.searchsorted(tr.t_us, t)
    if k <= 0 or k >= len(tr.t_us) or not (tr.ok[k - 1] and tr.ok[k]):
        return None
    w = (t - tr.t_us[k - 1]) / (tr.t_us[k] - tr.t_us[k - 1])
    a, b = tr.T_W_X[k - 1], tr.T_W_X[k]
    T = a.copy()
    T[:3, :3] = a[:3, :3] @ Rot.from_rotvec(w * Rot.from_matrix(a[:3, :3].T @ b[:3, :3]).as_rotvec()).as_matrix()
    T[:3, 3] = (1 - w) * a[:3, 3] + w * b[:3, 3]
    return T


def main():
    mode, name = sys.argv[1], sys.argv[2]
    rig = R.load_rig(PROJECT / "rig.json")
    stereo = R.load_stereo(next((PROJECT / "calib").glob("head_camera_*[0-9].json")))
    cv2.setNumThreads(1)
    s = json.loads((tk.OUT / "summary.json").read_text())
    model = {int(i): np.array(m["T_Q_M"]) for i, m in json.loads((TOOLS / "cube_model.json").read_text()).items()}
    T_Tr_Q = {h: np.array(T) for h, T in s["T_Tr_Q"].items()}
    seen = tk.sightings(name, rig, stereo)
    vive = load_vive(PROJECT / "takes" / name / "vive", rig)
    cubes = []                                       # picture time, hand, T_camera_cube, number of markers
    for t, marks in sorted(seen.items()):
        for h in tk.HANDS:
            m = {i: T for i, T in marks.items() if i in set(rig.ids(h))}
            if m:
                cubes.append((t, h, tk.cube_from(m, model, rig), len(m)))

    # The lens calibration never covered the picture edges: cube poses there are badly wrong, so leave them out.
    everything = len(cubes)
    cubes = [c for c in cubes if np.hypot(*(cv2.projectPoints(c[2][:3, 3].reshape(1, 3), np.zeros(3), np.zeros(3),
             stereo.K0, stereo.D0)[0].ravel() - np.array([960, 600]))) < EDGE_PX]
    print(f"left out, cube more than {EDGE_PX} px from the picture centre: {everything - len(cubes)} of {everything}", flush=True)

    def rows(dt, use):
        out = []
        for t, h, C, n in use:
            H, W = pose_at(vive["reference"], t + dt), pose_at(vive[h], t + dt)
            if H is not None and W is not None:
                out.append((h, H, W @ T_Tr_Q[h], C, n, t))
        return out

    pts = np.array([[0, 0, 0, 1], [.05, 0, 0, 1], [0, .05, 0, 1], [0, 0, .05, 1]], float).T

    def resid(x, data):
        H = np.array([d[1] for d in data])
        B = np.array([d[2] for d in data])
        C = np.array([d[3] for d in data])
        return ((H @ T_of(x) @ C) @ pts - B @ pts)[:, :3].ravel()

    if mode == "fit":
        two = [c for c in cubes if c[3] >= 2]
        if len(two) < 100:
            sys.exit(f"only {len(two)} pictures with two markers: record again")
        heads = [pose_at(vive["reference"], c[0]) for c in two[::10]]
        heads = np.array([T for T in heads if T is not None])
        spread = Rot.from_matrix(heads[0][:3, :3].T @ heads[:, :3, :3]).as_rotvec(degrees=True)
        print("head turned over (deg, three axes):", np.round(np.ptp(spread, axis=0)).astype(int).tolist(), flush=True)
        best = None
        rng = np.random.default_rng(0)
        data = rows(s["delay_ms"] * 1000, two)
        for k in range(12):
            x0 = np.r_[Rot.random(random_state=rng).as_rotvec(), 0, 0, 0]
            fit = least_squares(resid, x0, args=(data[::5],), loss="soft_l1", f_scale=0.008, max_nfev=80)
            if best is None or fit.cost < best.cost:
                best = fit
        x, dt = best.x, s["delay_ms"] * 1000
        for _ in range(2):                           # offset, then delay, then offset again
            dt = min(dt + np.arange(-40000, 41000, 10000),
                     key=lambda d: np.mean(np.minimum(np.abs(resid(x, rows(d, two[::3]))), 0.03)))
            data = rows(dt, two)
            x = least_squares(resid, x, args=(data,), loss="soft_l1", f_scale=0.008, max_nfev=100).x
        OFFSET.write_text(json.dumps({"take": name, "T_H_C": T_of(x).tolist(), "delay_ms": float(dt) / 1000}, indent=1))
        print(f"camera sits {np.round(1000 * T_of(x)[:3, 3]).astype(int).tolist()} mm from the head tracker's origin, "
              f"picture time correction {dt / 1000:+.0f} ms")
    else:
        o = json.loads(OFFSET.read_text())
        x, dt = x_of(np.array(o["T_H_C"])), o["delay_ms"] * 1000
        data = rows(dt, cubes)

    for h in tk.HANDS:
        mine = [d for d in data if d[0] == h]
        if not mine:
            print(f"{h:5}: cube not seen")
            continue
        e = np.array([(1000 * np.linalg.norm((d[1] @ T_of(x) @ d[3])[:3, 3] - d[2][:3, 3]),
                       tk.angle(d[1] @ T_of(x) @ d[3], d[2])) for d in mine])
        print(f"{h:5}: n={len(e):4d} | position typical {np.median(e[:, 0]):.1f} mm, 9/10 under {np.percentile(e[:, 0], 90):.1f}"
              f" | rotation typical {np.median(e[:, 1]):.1f} deg, 9/10 under {np.percentile(e[:, 1], 90):.1f}")


if __name__ == "__main__":
    main()
