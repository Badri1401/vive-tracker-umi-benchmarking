#!/usr/bin/env python3
"""Unofficial stillness pre-check on a dashboard recording (poses.csv).

NOT the guide's check_still.py. It borrows the limits from step 7 of the guide
(1 mm / 0.2 deg around the middle position, 0.5 mm / 0.1 deg between halves),
but how check_still.py computes these is unknown. Here:
  around  = 95th percentile distance from the median position / mean rotation
  halves  = distance between the first-half and second-half middle poses

Usage: python3 still_precheck.py ~/vive_recordings/recording_XXXX
"""
import csv
import sys
from pathlib import Path

import numpy as np


def mean_quat(q):
    q = q * np.where(q @ q[0] < 0, -1.0, 1.0)[:, None]
    m = q.mean(axis=0)
    return m / np.linalg.norm(m)


def angle_deg(q, ref):
    return np.degrees(2 * np.arccos(np.clip(np.abs(q @ ref), 0, 1)))


def main(folder):
    data = {}
    with open(Path(folder) / "poses.csv", newline="") as f:
        for r in csv.DictReader(f):
            data.setdefault(r["tracker"], []).append(
                [float(r[k]) for k in ("t_s", "x_m", "y_m", "z_m", "qw", "qx", "qy", "qz")]
            )
    if not data:
        sys.exit("No poses in this recording.")
    all_ok = True
    for name, rows in sorted(data.items()):
        a = np.array(rows)
        t, p, q = a[:, 0], a[:, 1:4] * 1000, a[:, 4:8]
        first = t < (t[0] + t[-1]) / 2
        if first.all() or not first.any():
            print(f"{name}: too few poses")
            all_ok = False
            continue
        d = np.linalg.norm(p - np.median(p, axis=0), axis=1)
        ang = angle_deg(q, mean_quat(q))
        dh = np.linalg.norm(np.median(p[first], axis=0) - np.median(p[~first], axis=0))
        ah = angle_deg(mean_quat(q[~first])[None], mean_quat(q[first]))[0]
        around_mm, around_deg = np.percentile(d, 95), np.percentile(ang, 95)
        ok = around_mm <= 1 and around_deg <= 0.2 and dh <= 0.5 and ah <= 0.1
        all_ok &= bool(ok)
        print(f"{name}: {len(a)} poses, {t[-1] - t[0]:.0f} s, longest gap {np.diff(t).max():.2f} s")
        print(f"   around middle: {around_mm:.3f} mm (max {d.max():.3f}), {around_deg:.3f} deg (max {ang.max():.3f})")
        print(f"   between halves: {dh:.3f} mm, {ah:.3f} deg   -> {'within limits' if ok else 'OUTSIDE limits'}")
    print("PRE-CHECK ONLY:", "within limits" if all_ok else "outside limits")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
