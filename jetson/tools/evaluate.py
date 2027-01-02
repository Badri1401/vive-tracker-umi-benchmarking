#!/usr/bin/env python3
"""Test other takes with the already fitted cube model, camera pose, offsets and delay (from track.py).
Nothing is fitted here.     .venv/bin/python evaluate.py TAKE [TAKE ...]"""
import json, sys
from pathlib import Path
import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import track as tk
import solve_view as sv
import cv2
from solve_view import PROJECT
from vb import geom, rig as R
from vb.vive_io import load_vive


def main():
    rig = R.load_rig(PROJECT / "rig.json")
    stereo = R.load_stereo(next((PROJECT / "calib").glob("head_camera_*[0-9].json")))
    cv2.setNumThreads(1)
    s = json.loads((tk.OUT / "summary.json").read_text())
    model = {int(i): np.array(m["T_Q_M"]) for i, m in json.loads((TOOLS / "cube_model.json").read_text()).items()}
    T_W_C = np.array(s["T_W_C"])
    T_Tr_Q = {h: np.array(T) for h, T in s["T_Tr_Q"].items()}
    dt = s["delay_ms"] * 1000
    ref0 = load_vive(PROJECT / "takes/model_right/vive", rig)["reference"]
    ref0 = geom.mean_pose(ref0.T_W_X[ref0.ok])
    results = {}
    for name in sys.argv[1:]:
        seen = tk.sightings(name, rig, stereo)
        vive = load_vive(PROJECT / "takes" / name / "vive", rig)
        ref = vive["reference"]
        shift, turn = geom.pose_error(ref0, geom.mean_pose(ref.T_W_X[ref.ok]))
        print(f"== {name}: cam tracker {1000 * shift:.0f} mm, {np.degrees(turn):.1f} deg from where it was at the fit", flush=True)
        for h in tk.HANDS:
            tr, ids, rows, moved = vive[h], set(rig.ids(h)), [], []
            for t, marks in sorted(seen.items()):
                m = {i: T for i, T in marks.items() if i in ids}
                k = np.searchsorted(tr.t_us, t + dt)
                if not m or k <= 0 or k >= len(tr.t_us) or not (tr.ok[k - 1] and tr.ok[k]):
                    continue
                a = T_W_C @ tk.cube_from(m, model, rig)
                b = tr.T_W_X[k] @ T_Tr_Q[h]
                rows.append((1000 * np.linalg.norm(a[:3, 3] - b[:3, 3]), tk.angle(a, b)))
                moved.append(b[:3, 3])
            if not rows:
                print(f"   {h:5}: cube not seen")
                continue
            e = np.array(rows)
            travel = 1000 * np.ptp(np.array(moved), axis=0).max()
            v = [float(np.median(e[:, 0])), float(np.percentile(e[:, 0], 90)),
                 float(np.median(e[:, 1])), float(np.percentile(e[:, 1], 90))]
            results[f"{name} {h}"] = [len(e), round(float(travel))] + [round(x, 2) for x in v]
            print(f"   {h:5}: n={len(e):4d} moved {travel:3.0f} mm | position typical {v[0]:.1f} mm, 9/10 under {v[1]:.1f}"
                  f" | rotation typical {v[2]:.1f} deg, 9/10 under {v[3]:.1f}", flush=True)
    (tk.OUT / "other_takes.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
