#!/usr/bin/env python3
"""Improve the base station calibration from a triangle check made in the dashboard.

    python3 tools/live_tracker/calibrate_triangle.py                  newest triangle check
    python3 tools/live_tracker/calibrate_triangle.py --apply          also install the result, if it is better

It solves the station positions again from the corners where the tracker rested, then replays the same recording with the
old and the new calibration and compares both with the true triangle. With two or more laps, it also solves from the first
half only and tests on the second half, so that a lucky fit does not count as an improvement.
"""
import argparse
import gzip
import json
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import triangle
from live_tracker import CLI, CONFIG, same_calibration

SENSOR = {b"W", b"B", b"A", b"i", b"I", b"Y", b"S", b"POSE", b"VELOCITY", b"LOG"}


def cut(raw, out, start, end):
    """Copy the device setup and the data between two times. The file may still be growing."""
    with gzip.open(raw, "rb") as src, gzip.open(out, "wb", compresslevel=1) as dst:
        try:
            for line in src:
                f = line.split(None, 3)
                try:
                    t = float(f[0])
                except (IndexError, ValueError):
                    continue
                if t > end:
                    return
                if t >= start or (len(f) > 2 and f[2] not in SENSOR):
                    dst.write(line)
        except EOFError:
            pass


def cli(*args):
    return subprocess.Popen([str(CLI), *map(str, args), "--playback-factor", "0"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, text=True, errors="replace")


def solve(rec, base, out):
    """Starts from the known calibration for the stations' factory data, but clears their positions."""
    return cli("--playback", rec, "--init-configfile", base, "--configfile", out, "--force-calibrate", "--gss-desired-coverage", -1, "--v", 10)


def replay(rec, config, tracker):
    copy = config.with_suffix(".replay.json")
    shutil.copy(config, copy)
    p = cli("--playback", rec, "--configfile", copy, "--disable-calibrate", "--record-stdout", "--no-record-rawlight", "--no-record-imu", "--no-record-angle")
    poses = []
    for line in p.stdout:
        f = line.split()
        if len(f) >= 10 and f[2] == "POSE" and f[1] == tracker:
            poses.append((float(f[0]), [float(v) for v in f[3:6]]))
    p.wait()
    return poses


def score(poses, visits, info):
    corners = []
    for v in visits:
        rest = [p for t, p in poses if v["t"] - 2 <= t <= v["t"]]
        if len(rest) < 20:
            sys.exit(f"The replay has too little data at corner {v['name']}")
        corners.append((v["name"], [sum(a) / len(rest) for a in zip(*rest)]))
    path = []
    for t, p in poses:
        if visits[0]["t"] <= t <= visits[-1]["t"] and (not path or sum((a - b) ** 2 for a, b in zip(p, path[-1])) >= 0.0005 ** 2):
            path.append(p)
    return triangle.compare(corners, path, info["leg1_mm"] / 1000, info["leg2_mm"] / 1000)


def show(title, r):
    sides = "  ".join(f"{s['side']} {s['measured_mm']:.2f} ({s['error_mm']:+.2f})" for s in r["sides"])
    print(f"{title:<22} corners {r['corner_rms_mm']:.2f} mm   path {r['path']['rms_mm']:.2f} mm typical, {r['path']['max_mm']:.2f} largest   "
          f"angle {r['angle_deg']:.2f}   scale x{r['scale_needed']:.4f}\n{'':<22} {sides}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("check", nargs="?", type=Path, help="triangle_HHMMSS.json in a session folder")
    ap.add_argument("--apply", action="store_true", help="install the new calibration if it is better (the old one is backed up)")
    args = ap.parse_args()
    check = args.check or max(Path.home().glob("vive_recordings/*/triangle_*.json"), key=lambda p: p.stat().st_mtime, default=None)
    if not check:
        sys.exit("No triangle check found. Make one in the dashboard first.")
    info, raw, old = json.loads(check.read_text()), check.parent / "raw.rec.gz", check.parent / "calibration.json"
    visits, name = info["visits"], info.get("code") or info["tracker"]
    print(f"{check}\n{len(visits)} corner stops, true sides {info['leg1_mm']} and {info['leg2_mm']} mm")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        base = tmp / "old.json"
        shutil.copy(old, base)
        half = len(visits) // 2 if len(visits) >= 7 else None
        jobs = {"all": (info["start_s"] - 1, info["end_s"] + 1)}
        if half:
            jobs["first"] = (info["start_s"] - 1, visits[half]["t"] - 3.5)
        running = []
        for key, (a, b) in jobs.items():
            cut(raw, tmp / f"{key}.rec.gz", a, b)
            running.append((key, solve(tmp / f"{key}.rec.gz", base, tmp / f"{key}.json")))
        for key, p in running:
            log = p.communicate()[0]
            print(f"solve ({key}): {log.count('Adding scene')} resting points used")
            if log.count("Position found for LH") < 2 or (tmp / f"{key}.json").read_text().count('"PositionSet":"1"') < 2:
                sys.exit("The solver did not find both stations, so nothing was changed.")
        test = half and {v["name"] for v in visits[half:]} == {"A", "B", "C"}
        configs = [base, tmp / "all.json"] + ([tmp / "first.json"] if test else [])
        with ThreadPoolExecutor() as pool:
            poses = list(pool.map(lambda c: replay(tmp / "all.rec.gz", c, name), configs))
        before, after = poses[:2]
        r0, r1 = score(before, visits, info), score(after, visits, info)
        show("Old calibration", r0)
        show("New calibration", r1)
        better = r1["corner_rms_mm"] < r0["corner_rms_mm"] and r1["path"]["rms_mm"] < r0["path"]["rms_mm"]
        if test:
            t0 = score(before, visits[half:], info)
            t1 = score(poses[2], visits[half:], info)
            show("Unseen laps, old", t0)
            show("Unseen laps, new", t1)
            better = better and t1["corner_rms_mm"] < t0["corner_rms_mm"]
        else:
            print("Fewer than two laps, so the result could not be tested on unseen data.")
        if r0["wrong_shape"]:
            sys.exit("The traced shape does not match the stated sides. Nothing was changed.")
        shutil.copy(tmp / "all.json", check.with_name(check.stem + "_calibration.json"))
        print("Better: yes" if better else "Better: no")
        if args.apply and better:
            if not same_calibration(CONFIG, old):
                sys.exit(f"{CONFIG} has changed since this recording, so it was left alone.")
            backup = CONFIG.with_name(time.strftime("config.before_%Y%m%d_%H%M%S.json"))
            shutil.copy(CONFIG, backup)
            shutil.copy(tmp / "all.json", CONFIG)
            print(f"Installed. The old calibration is in {backup}")


if __name__ == "__main__":
    main()
