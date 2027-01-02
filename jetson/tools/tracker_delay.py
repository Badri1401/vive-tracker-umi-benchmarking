#!/usr/bin/env python3
"""Delay between the trackers, without a rig: all of them fixed to ONE stiff thing (a book, a box) and twisted by hand.

    python3 tracker_delay.py TAKE          # a take made with record_take.py TAKE --no-camera

Every point of a stiff body turns at the same speed, so the turning speeds must be the same curve; where each tracker
sits does not matter. The time shift that fits best is the delay. 5 s pieces show how far to trust it.
"""
import csv, json, sys
from itertools import combinations
from pathlib import Path
import numpy as np

RIG = json.loads((Path(__file__).resolve().parent.parent.parent / "rig.json").read_text())
ROLE = {RIG[k]["tracker_serial"]: n for k, n in (("right", "R"), ("left", "L"), ("reference", "cam"))}
STEP, SPAN = 0.004, 0.040          # seconds: grid, and the time over which a turn is measured


def load(folder):
    dev = {d["dev"]: d["serial"] for d in json.load(open(folder / "vive.json"))["devices"]}
    T, R = {}, {}
    with open(folder / "vive.csv") as f:
        for r in csv.DictReader(f):
            k = ROLE.get(dev[int(r["dev"])])
            if k and r["valid"] == "1" and r["m00"]:
                T.setdefault(k, []).append(int(r["t_pc_ns"]) / 1e9)
                R.setdefault(k, []).append([float(r[f"m{i}{j}"]) for i in range(3) for j in range(3)])
    return {k: (np.array(T[k]), np.array(R[k]).reshape(-1, 3, 3)) for k in T}


def speed(t, R):
    """Turning speed (deg/s) at the middle of each step of SPAN."""
    n = round(SPAN / STEP); d = np.linalg.norm(R[n:] - R[:-n], axis=(1, 2)) / np.sqrt(8)
    v = np.degrees(2 * np.arcsin(np.clip(d, 0, 1))) / (t[n:] - t[:-n])
    h = np.hanning(13)[1:-1]; h /= h.sum()                 # smoothed the same way for every tracker: moves nothing
    return ((t[n:] + t[:-n]) / 2)[5:-5], np.convolve(v, h, "valid")


def delay(a, b, lo, hi):
    """ms by which b comes after a, between lo and hi, and how alike the curves are (1 = the same)."""
    g = np.arange(lo, hi, STEP); x = np.interp(g, *a); lags = np.arange(-60, 61) / 1000
    c = np.array([np.corrcoef(x, np.interp(g + s, *b))[0, 1] for s in lags]); i = int(np.argmax(c))
    if 8 <= i < len(c) - 8:                                # top of a parabola through +-8 ms around the best shift
        q = np.polyfit(np.arange(-8, 9), c[i-8:i+9], 2); return 1000 * lags[i] - q[1] / (2 * q[0]), c[i]
    return 1000 * lags[i], c[i]


def report(tracks):
    w = {k: speed(*v) for k, v in tracks.items()}
    lo, hi = max(v[0][0] for v in w.values()) + .1, min(v[0][-1] for v in w.values()) - .1
    for a, b in combinations(sorted(w), 2):
        part = [delay(w[a], w[b], s, s + 5) for s in np.arange(lo, hi - 5, 5)
                if np.percentile(np.interp(np.arange(s, s + 5, STEP), *w[a]), 90) > 60]
        part = [d for d, c in part if c > .9]
        d, c = delay(w[a], w[b], lo, hi)
        if len(part) < 3 or c < .9:
            print(f"{a} and {b}: NOT MEASURED (match {c:.2f}, {len(part)} good pieces). Twist faster, or something was loose."); continue
        print(f"{b} comes {np.median(part):+.1f} ms after {a} (pieces {min(part):+.1f} to {max(part):+.1f}, {len(part)} of them, match {c:.3f})")


if __name__ == "__main__":
    report(load(Path(__file__).resolve().parent.parent.parent / "takes" / sys.argv[1] / "vive"))
