#!/usr/bin/env python3
"""PROVISIONAL head camera calibration from ONE recording that does not meet calib_camera.py's rules.

    python provisional_calib.py SESSION     (run with the project's .venv python)

Writes calib/head_camera_<serial>.json with "passed": false. Good enough to try the check takes.
calib_offsets.py and compare.py will not accept it, on purpose. Replace it with a real calibration.
"""
import json, sys
from pathlib import Path
import numpy as np

PROJECT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT))
import cv2
import calib_camera as cc
from vb import ego, rig
from vb.board import make_board

SQUARE, MARKER = 30.0, 22.0          # A4 print; only the lens distance depends on it, see below
session = Path(sys.argv[1])
cv2.setNumThreads(4)
factory = rig.load_stereo(session / "stereo_calibration.bin")
s = ego.EgoSession(session, factory)
spec = cc.Board("A4", 8, 6, SQUARE, MARKER, "DICT_5X5_100", False)
board = make_board(SQUARE, MARKER)
objp = cc.corner_points(board)
views = cc.places(cc.read_clip(s, board, spec, "read"))
size = s.picture_size


def stereo_of(c):
    return rig.Stereo(c.lens[0].K, c.lens[0].D, c.lens[1].K, c.lens[1].D, c.T_C1_C0, size,
                      factory.serial, "own5", None)


# held-out check: fit on two thirds of the places, judge on the other third
train, held = [v for i, v in enumerate(views) if i % 3 != 2], views[2::3]
held_out = cc.judge(held, objp, stereo_of(cc.fit_stereo(train, objp, size, 5, factory)), size)
calib = cc.fit_stereo(views, objp, size, 5, factory)
st = stereo_of(calib)
baseline = 1000 * float(np.linalg.norm(st.T_C1_C0[:3, 3]))
out = {"serial": factory.serial, "source": "own5", "passed": False, "size": list(size),
       "K0": st.K0.tolist(), "D0": st.D0.tolist(), "K1": st.K1.tolist(), "D1": st.D1.tolist(),
       "T_C1_C0": st.T_C1_C0.tolist(), "T_C0_IMU": None,
       "note": "PROVISIONAL: one recording, too few places, picture edges not covered, not tested on a second one",
       "numbers": {"places": len(views), "held_out": held_out, "baseline_mm_if_A4_30mm": baseline,
                   "fit_rms_px": [calib.lens[0].rms_px, calib.lens[1].rms_px]}}
(PROJECT / "calib").mkdir(exist_ok=True)
path = PROJECT / "calib" / f"head_camera_{factory.serial}.json"
if path.exists():
    sys.exit(f"{path} exists already; not overwritten.")
path.write_text(json.dumps(out, indent=2, default=float) + "\n")
print(json.dumps(out["numbers"], indent=2, default=float))
for k in ("K0", "K1"):
    print(k, np.round(np.array(out[k]), 1).tolist())
print("saved", path)
