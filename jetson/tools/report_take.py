#!/usr/bin/env python3
"""Fixed-camera take against the fitted model: a plot, per-part errors and the home return. Nothing is fitted.
    .venv/bin/python report_take.py TAKE      -> ~/vive_recordings/TAKE/"""
import json, sys
from pathlib import Path
import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import track as tk
import cv2
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as Rot
from head import pose_at
from solve_view import PROJECT
from vb import geom, rig as R
from vb.vive_io import load_vive


def main():
    name = sys.argv[1]
    out_dir = Path.home() / "vive_recordings" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    rig = R.load_rig(PROJECT / "rig.json")
    stereo = R.load_stereo(next((PROJECT / "calib").glob("head_camera_*[0-9].json")))
    cv2.setNumThreads(1)
    s = json.loads((tk.OUT / "summary.json").read_text())
    model = {int(i): np.array(m["T_Q_M"]) for i, m in json.loads((TOOLS / "cube_model.json").read_text()).items()}
    T_W_C, dt = np.array(s["T_W_C"]), s["delay_ms"] * 1000
    seen = tk.sightings(name, rig, stereo)
    vive = load_vive(PROJECT / "takes" / name / "vive", rig)
    ref0 = load_vive(PROJECT / "takes/model_right/vive", rig)["reference"]
    ref = vive["reference"]
    shift, turn = geom.pose_error(geom.mean_pose(ref0.T_W_X[ref0.ok]), geom.mean_pose(ref.T_W_X[ref.ok]))
    print(f"cam tracker {1000 * shift:.0f} mm, {np.degrees(turn):.1f} deg from where it was at the fit")

    t0 = min(seen)
    sec_all = np.arange(0, (max(seen) - t0) / 1e6, 0.1)
    moving = {}
    for h in tk.HANDS:
        P = np.array([np.full(3, np.nan) if (T := pose_at(vive[h], t0 + 1e6 * x)) is None else T[:3, 3] for x in sec_all])
        v = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1) / 0.1]
        moving[h] = np.convolve(np.nan_to_num(v) > 0.02, np.ones(30) / 30, "same") > 0.15
    part = np.where(moving["right"] & moving["left"], "both", np.where(moving["right"], "right", np.where(moving["left"], "left", "rest")))

    fig, axes = plt.subplots(6, 2, figsize=(16, 15), sharex=True)
    result = {}
    for col, h in enumerate(tk.HANDS):
        T_Tr_Q = np.array(s["T_Tr_Q"][h])
        rows = []
        for t, marks in sorted(seen.items()):
            m = {i: T for i, T in marks.items() if i in set(rig.ids(h))}
            tr = pose_at(vive[h], t + dt)
            if m and tr is not None:
                a, b = T_W_C @ tk.cube_from(m, model, rig), tr @ T_Tr_Q
                rows.append(((t - t0) / 1e6, a, b, 1000 * np.linalg.norm(a[:3, 3] - b[:3, 3]), tk.angle(a, b)))
        sec = np.array([r[0] for r in rows])
        A, B = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
        ep, er = np.array([r[3] for r in rows]), np.array([r[4] for r in rows])
        label = part[np.clip((sec * 10).astype(int), 0, len(part) - 1)]
        print(f"{h.upper()} (cube seen in {len(rows)} pictures)")
        for p in ("right", "left", "both", "rest", "all"):
            use = np.ones(len(rows), bool) if p == "all" else label == p
            if use.sum() < 30:
                continue
            v = [float(np.median(ep[use])), float(np.percentile(ep[use], 90)), float(np.median(er[use])), float(np.percentile(er[use], 90))]
            result[f"{h} {p}"] = [int(use.sum())] + [round(x, 2) for x in v]
            what = {"right": "right moving alone", "left": "left moving alone", "both": "both moving", "rest": "at rest", "all": "whole run"}[p]
            print(f"   {what:20} n={use.sum():5d} | position typical {v[0]:4.1f} mm, 9/10 under {v[1]:4.1f} | rotation {v[2]:.1f} deg, 9/10 under {v[3]:.1f}")
        # home: first and last 3 s of the run, tracker and camera each against itself
        first, last = sec < sec[0] + 3, sec > sec[-1] - 3
        for who, X in (("tracker", B), ("camera", A)):
            d, ang = geom.pose_error(geom.mean_pose(X[first]), geom.mean_pose(X[last]))
            result[f"{h} home return {who}"] = [round(1000 * float(d), 1), round(float(np.degrees(ang)), 1)]
            print(f"   end against start, by {who:7}: {1000 * d:5.1f} mm, {np.degrees(ang):4.1f} deg")
        for r, n in enumerate("xyz"):
            axes[r, col].plot(sec, 1000 * B[:, r, 3], ".", ms=1.2, label="tracker")
            axes[r, col].plot(sec, 1000 * A[:, r, 3], ".", ms=1.2, label="camera")
            axes[r, col].set_ylabel(f"{n} (mm)")
        ref_R = B[0, :3, :3]
        for X in (B, A):
            axes[3, col].plot(sec, np.linalg.norm(Rot.from_matrix(ref_R.T @ X[:, :3, :3]).as_rotvec(degrees=True), axis=1), ".", ms=1.2)
        axes[3, col].set_ylabel("turned from start (deg)")
        axes[4, col].plot(sec, ep, ".", ms=1.2, color="k"); axes[4, col].set_ylim(0, 40); axes[4, col].set_ylabel("position difference (mm)")
        axes[5, col].plot(sec, er, ".", ms=1.2, color="k"); axes[5, col].set_ylim(0, 20); axes[5, col].set_ylabel("rotation difference (deg)")
        axes[5, col].set_xlabel("seconds"); axes[0, col].set_title(f"{h} gripper"); axes[0, col].legend(markerscale=5)
    fig.tight_layout()
    fig.savefig(out_dir / "motion.png", dpi=110)
    (out_dir / "errors.json").write_text(json.dumps(result, indent=1))
    print("saved", out_dir)


if __name__ == "__main__":
    main()
