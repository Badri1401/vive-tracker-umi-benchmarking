#!/usr/bin/env python
"""Tests of the set-up that need no offsets (SPEC 5.6): still, knock, ruler, refit, placements, home,
axes, lasers and bar.

Exit code: 0 passed (or a report without pass or fail), 1 failed, 2 stopped.

Example:
  python check_still.py --still takes/still_1/vive
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple, Optional

import numpy as np
from scipy.spatial.transform import Rotation
from tqdm import tqdm

import compare
import sync
from vb import cube_pose, ego, geom, home, limits
from vb.rig import HANDS, load_rig, load_stereo
from vb.stop import Stop, run_main
from vb.vive_io import load_vive

HERE = Path(__file__).resolve().parent


# ------------------------------------------------------------------ still stretches
class Stretch(NamedTuple):
    t0: float            # seconds
    t1: float
    T: np.ndarray        # mean pose over the stretch


def still_stretches(t: np.ndarray, T: np.ndarray, min_s: float) -> list:
    """Stretches of min_s or more that vb/home.py calls still (stand limits). t in seconds; NaN poses
    are left out."""
    T = np.asarray(T, float)
    ok = np.isfinite(T[:, 0, 0])
    runs = home.still_runs(1e6 * np.asarray(t, float), T, ok, limits.STILL_POSE_STAND_M_S,
                           np.radians(limits.STILL_POSE_STAND_DEG_S))
    return [Stretch(float(t[a]), float(t[b]), geom.mean_pose(T[a:b + 1][ok[a:b + 1]]))
            for a, b in runs if t[b] - t[a] >= min_s]


def track_stretches(track, min_s: float) -> list:
    """Vive stretches; times in seconds on the PC clock."""
    return still_stretches(track.t_us / 1e6, track.T_W_X, min_s)


def gripper(vive, hand: Optional[str], min_s: float) -> tuple:
    """(hand, stretches): --hand, else the hand tracker with the most still places."""
    if hand:
        return hand, track_stretches(vive[hand], min_s)
    found = {h: track_stretches(vive[h], min_s) for h in HANDS if h in vive}
    best = max(found, key=lambda h: len(found[h]))       # the gripper on the table has one stretch
    return best, found[best]


def mm_deg(A: np.ndarray, B: np.ndarray) -> tuple:
    d, a = geom.pose_error(A, B)
    return 1000 * d, float(np.degrees(a))


def median_pose(T: np.ndarray) -> np.ndarray:
    M = geom.mean_pose(T)
    M[:3, 3] = np.median(T[:, :3, 3], axis=0)
    return M


def verdict(passed: bool, what: str) -> int:
    if passed:
        print(f"{what}: passed")
        return 0
    print(sync.red(f"{what}: FAILED"))
    return 1


def note_file(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": sync.sha256(path)}


def new_file(path: Path, force: bool) -> Path:
    if path.exists() and not force:
        raise Stop("exists", f"{path} exists already. Give another --out, or add --force.")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


# ------------------------------------------------------------------ --still, --knock
def still_test(vive) -> int:
    """1 s medians of every tracker in the log."""
    passed = True
    for role, tr in vive.roles.items():
        t = (tr.t_us - tr.t_us[0]) / 1e6
        if not tr.ok.any():
            print(sync.red(f"{role}: no valid pose"))
            passed = False
            continue
        share = tr.ok.sum() / (len(tr.ok) + tr.dropped_slow)
        t, T = t[tr.ok], tr.T_W_X[tr.ok]
        second = np.floor(t).astype(int)
        medians = [median_pose(T[second == s]) for s in np.unique(second)]
        overall = median_pose(T)
        mid = 0.5 * (t[0] + t[-1])

        def worst(pairs):
            values = np.array([mm_deg(a, b) for a, b in pairs] or [(0.0, 0.0)])
            return values[:, 0].max(), values[:, 1].max()

        rows = [("1 s medians against the whole", worst((overall, m) for m in medians),
                 limits.STILL_POS_M, limits.STILL_ROT_DEG),
                ("second half against first half", worst([(median_pose(T[t < mid]), median_pose(T[t >= mid]))]),
                 limits.STILL_HALVES_POS_M, limits.STILL_HALVES_ROT_DEG),
                ("largest step from second to second", worst(zip(medians[:-1], medians[1:])),
                 limits.STILL_STEP_POS_M, limits.STILL_STEP_ROT_DEG)]
        print(f"{role} ({tr.serial}), {t[-1] - t[0]:.0f} s:")
        for name, (mm, deg), pos_m, rot_deg in rows:
            ok = mm <= 1000 * pos_m and deg <= rot_deg
            passed &= ok
            print(f"  {name:36s} {mm:6.2f} mm {deg:5.2f} deg   limit {1000 * pos_m:.1f} mm "
                  f"{rot_deg:.1f} deg{'' if ok else '   TOO MUCH'}")
        ok = share >= limits.STILL_VALID_SHARE
        passed &= ok
        print(f"  {'valid':36s} {100 * share:.2f} %          limit {100 * limits.STILL_VALID_SHARE:.1f} %"
              f"{'' if ok else '   TOO FEW'}")
        if t[-1] - t[0] < limits.STILL_PLANNED_S - 5:
            print(sync.red(f"  only {t[-1] - t[0]:.0f} s recorded; the test is planned with "
                           f"{limits.STILL_PLANNED_S:.0f} s"))
    return verdict(passed, "still test")


def knock_test(folder: Path, rig) -> int:
    """Does SteamVR report a pushed station? Reading the log stops with world_moved if it does."""
    try:
        vive = load_vive(folder, rig)
    except Stop as stop:
        if stop.code != "world_moved" or not (folder / "stations.csv").is_file():
            raise
        print(f"a station moved: {stop.text.split(' Fix ')[0]}")
        print("knock test: passed (SteamVR reports a pushed station)")
        return 0
    if not vive.stations:
        print(sync.red("the log has no station pose, so a pushed station cannot be seen. The camera-stand "
                       "tracker, home and the board are the only protection."))
    else:
        print(sync.red(f"no station moved by more than {1000 * limits.STATION_POS_M:.0f} mm or "
                       f"{limits.STATION_ROT_DEG} deg. If you pushed one: SteamVR does not report it."))
    return verdict(False, "knock test")


# ------------------------------------------------------------------ --ruler
def ruler_runs(stretches: list, marks_m: np.ndarray, tol_m: np.ndarray) -> list:
    """Every run of neighbouring stretches whose steps follow the marks: (first index, slope, direction)."""
    n = len(marks_m)
    A = np.c_[np.ones(n), marks_m]
    out = []
    for i in range(len(stretches) - n + 1):
        P = np.array([s.T[:3, 3] for s in stretches[i:i + n]])
        d = np.linalg.lstsq(A, P, rcond=None)[0][1]          # position = start + d * mark
        length = np.linalg.norm(d)
        if length < 1e-6:
            continue
        along = P @ (d / length)
        if np.all(np.abs(np.diff(along) - np.diff(marks_m)) <= tol_m):
            out.append((i, float(length), d / length))
    return out


def one_run(stretches: list, marks_m: np.ndarray, tol_m: np.ndarray, system: str) -> tuple:
    found = ruler_runs(stretches, marks_m, tol_m)
    if len(found) != 1:
        raise Stop("ruler_count", f"the {system} list has {len(stretches)} still places and "
                                  f"{len(found) or 'no'} runs of {len(marks_m)} that follow the marks. Rest "
                                  "2 s at every mark, three passes, and record again.")
    return found[0]


def ruler_test(vive, args) -> int:
    marks = np.array([float(x) for x in args.marks.split(",")]) / 1000
    marks_m = np.tile(marks, limits.RULER_PASSES)
    steps = np.abs(np.diff(marks_m))
    hand, seen = gripper(vive, args.hand, limits.RULER_STILL_S)
    # SPEC? high_error poses count here: a wrong marker size or focal length makes the error high, and
    # this test has to end as "slope fails", not as "too few still places"
    cubes = sync.read_cube_csv(args.cube, ("ok", "high_error"))
    if hand not in cubes:
        raise Stop("ruler_count", f"{args.cube} has no {hand} cube. Give the cube.csv of this take.")
    cube = cubes[hand]
    cube_seen = still_stretches((cube.t_us - cube.t_us[0]) / 1e6, cube.T, limits.RULER_STILL_S)
    _, slope_v, _ = one_run(seen, marks_m, np.full(len(steps), limits.RULER_STEP_VIVE_M), "Vive")
    _, slope_c, axis = one_run(cube_seen, marks_m, limits.RULER_STEP_CUBE_SHARE * steps, "cube")
    angle = float(np.degrees(np.arccos(min(abs(axis[2]), 1.0))))
    if args.direction == "away" and angle > limits.RULER_AWAY_MAX_DEG:
        raise Stop("ruler_direction", f"the ruler is {angle:.0f} deg to the viewing axis; 'away' needs at most "
                                      f"{limits.RULER_AWAY_MAX_DEG:.0f}. Point it away from the camera.")
    if args.direction == "across" and angle < limits.RULER_ACROSS_MIN_DEG:
        raise Stop("ruler_direction", f"the ruler is {angle:.0f} deg to the viewing axis; 'across' needs at least "
                                      f"{limits.RULER_ACROSS_MIN_DEG:.0f}. Lay it across the picture.")
    passed = True
    print(f"{hand} gripper, ruler {args.direction}, {angle:.0f} deg to the viewing axis")
    for name, slope in (("Vive", slope_v), ("cube", slope_c)):
        off = slope - 1
        ok = abs(off) <= limits.RULER_SLOPE_SHARE
        passed &= ok
        print(f"  {name:4s} slope {slope:.4f} ({100 * off:+.2f} %), limit {100 * limits.RULER_SLOPE_SHARE:.1f} %"
              f"{'' if ok else '   slope fails'}")
    return verdict(passed, "ruler test")


# ------------------------------------------------------------------ --refit, --placements
def largest_shift(poses: list) -> tuple:
    """Largest position and angle change between neighbours (poses of the tracker in the world)."""
    values = np.array([mm_deg(a, b) for a, b in zip(poses[:-1], poses[1:])])
    return values[:, 0].max(), values[:, 1].max()


def control_means(track) -> list:
    t = (track.t_us - track.t_us[0]) / 1e6
    out = []
    for k in range(limits.CONTROL_MEANS):
        use = track.ok & (t >= k * limits.CONTROL_APART_S) & (t < k * limits.CONTROL_APART_S + limits.CONTROL_MEAN_S)
        # half of the samples a 5 s window has at the rate the logger must reach
        if use.sum() < 0.5 * limits.CONTROL_MEAN_S * limits.VIVE_MIN_POLLS_S:
            raise Stop("refit_count", f"the control log has no data for part {k + 1} of {limits.CONTROL_MEANS}. "
                                      "Record one still log of 60 s.")
        out.append(geom.mean_pose(track.T_W_X[use]))
    return out


def refit_test(vive, control, args) -> int:
    hand, seen = gripper(vive, args.hand, limits.REFIT_STILL_S)
    if seen:
        first = seen[0].T[:3, 3]
        seen = [s for s in seen if np.linalg.norm(s.T[:3, 3] - first) <= limits.HOME_CLUSTER_M]
    if len(seen) != limits.REFIT_STRETCHES:
        raise Stop("refit_count", f"{len(seen)} still stretches of {limits.REFIT_STILL_S:.0f} s at the first "
                                  f"place, needed {limits.REFIT_STRETCHES} (five refits). Record again.")
    passed = True
    for name, poses, pos_m, rot_deg in (
            ("refit", [s.T for s in seen], limits.REFIT_POS_M, limits.REFIT_ROT_DEG),
            ("control", control_means(control[hand]), limits.REFIT_CONTROL_POS_M, limits.REFIT_CONTROL_ROT_DEG)):
        mm, deg = largest_shift(poses)
        ok = mm <= 1000 * pos_m and deg <= rot_deg
        passed &= ok
        print(f"{name:8s} largest shift {mm:.2f} mm {deg:.2f} deg, limit {1000 * pos_m:.1f} mm "
              f"{rot_deg:.2f} deg{'' if ok else '   TOO MUCH'}")
    return verdict(passed, f"refit test ({hand})")


def placements_test(vive, folder: Path, args) -> int:
    out = new_file(Path(args.out) / "home.json", args.force)
    hand, seen = gripper(vive, args.hand, limits.HOME_STILL_S)
    if seen:
        middle = np.median([s.T[:3, 3] for s in seen], axis=0)
        seen = [s for s in seen if np.linalg.norm(s.T[:3, 3] - middle) <= limits.HOME_CLUSTER_M]
    if len(seen) != limits.PLACEMENTS_COUNT:
        raise Stop("placement_count", f"{len(seen)} placements of {limits.HOME_STILL_S:.0f} s in home, needed "
                                      f"{limits.PLACEMENTS_COUNT}. Lift and put back ten times, 4 s each.")
    mean = geom.mean_pose([s.T for s in seen])
    mean[:3, 3] = np.mean([s.T[:3, 3] for s in seen], axis=0)
    off = np.array([mm_deg(mean, s.T) for s in seen])
    # position scatter is measured in the world, not in the tracker frame: the length is the same
    pos = float(np.sqrt(np.mean([np.sum((s.T[:3, 3] - mean[:3, 3]) ** 2) for s in seen])))
    deg = float(np.sqrt(np.mean(off[:, 1] ** 2)))
    limit_mm = 1000 * float(np.clip(limits.HOME_SCATTER_FACTOR * pos, limits.HOME_POS_MIN_M, limits.HOME_POS_MAX_M))
    limit_deg = float(np.clip(limits.HOME_SCATTER_FACTOR * deg, limits.HOME_ROT_MIN_DEG, limits.HOME_ROT_MAX_DEG))
    sync.write_json(out, {"limit_mm": limit_mm, "limit_deg": limit_deg, "scatter_mm": 1000 * pos,
                          "scatter_deg": deg, "placements": len(seen), "hand": hand,
                          "inputs": {"vive_csv": note_file(folder / "vive.csv")},
                          "date": datetime.date.today().isoformat()})
    print(f"{len(seen)} placements ({hand}): scatter {1000 * pos:.2f} mm {deg:.2f} deg; home limit "
          f"{limit_mm:.2f} mm {limit_deg:.2f} deg\nwritten: {out}")
    return 0


# ------------------------------------------------------------------ --home
def home_limit(calib: Path) -> tuple:
    """(mm, degrees, where from): the same keys and fallback as compare.py."""
    path = calib / "home.json"
    if not path.is_file():
        return 1000 * limits.HOME_POS_M, limits.HOME_ROT_DEG, "default"
    try:
        data = json.loads(path.read_text())
        return float(data["limit_mm"]), float(data["limit_deg"]), str(path)
    except (ValueError, KeyError, TypeError) as err:
        raise Stop("home_moved", f"{path} cannot be read ({err}). Run check_still.py --placements again.")


def home_test(take: Path, rig, args) -> int:
    path = take / "sync.json"
    if not path.is_file():
        raise Stop("sync", f"{path} is missing. Run process_take.py or sync.py for this take first.")
    match = json.loads(path.read_text())
    bursts = sorted((float(b["start_pc_us"]), float(b["end_pc_us"])) for b in match["bursts"])
    vive = load_vive(take / "vive", rig)
    limit_mm, limit_deg, source = home_limit(Path(args.out))
    if match["passed"] is not True:
        print(sync.red("the clock match of this take did not pass"))
    cubes = sync.read_cube_csv(take / "cube.csv") if (take / "cube.csv").is_file() else {}
    # the hands compare.py would check, by its own function
    like = SimpleNamespace(vive=vive, bursts=bursts,
                           cube={h: {"status": np.where(c.ok, "ok", "none")} for h, c in cubes.items()})
    passed = True
    for hand in ([args.hand] if args.hand else compare.hands_of(like) or match["hands"]):
        track = vive[hand]
        # the same two functions as compare.py, so that both give the same number
        windows = home.find_home(track, bursts[0][0], bursts[-1][1])
        d, angle = home.home_shift(track, windows)
        results = [("Vive", (1000 * d, float(np.degrees(angle))))]
        if match["stage"] == "stand" and hand in cubes:
            cube, means = cubes[hand], []
            for window in windows:       # the same stretch, on the camera clock
                t0, t1 = [match["t0_ego_us"] + (x - match["a_us"]) / match["b"] for x in window]
                use = cube.ok & (cube.t_us >= t0) & (cube.t_us <= t1)
                if use.sum() >= limits.STILL_POSE_MIN_PICTURES:
                    means.append(geom.mean_pose(cube.T[use]))
            if len(means) == 2:
                results.append(("cube", mm_deg(*means)))
            else:
                print(sync.red(f"{hand}: the cube is not seen in both home places"))
        for name, (mm, deg) in results:
            ok = mm <= limit_mm and deg <= limit_deg
            if name == "Vive":          # SPEC? the verdict is Vive's; the cube number is reported
                passed &= ok
            print(f"{hand} {name}: home at the end against the start {mm:.3f} mm {deg:.3f} deg, limit "
                  f"{limit_mm:.2f} mm {limit_deg:.2f} deg ({source}){'' if ok else '   MOVED'}")
    return verdict(passed, "home")


# ------------------------------------------------------------------ --axes
def push_runs(stretches: list) -> list:
    """Runs of six places whose 1st, 3rd and 5th movement go to +y, +x, +z of base_link. The poses
    of the stretches are base_link poses."""
    out = []
    for i in range(len(stretches) - 5):
        good = True
        for k, axis in ((0, 1), (2, 0), (4, 2)):
            A, B = stretches[i + k].T, stretches[i + k + 1].T
            move = A[:3, :3].T @ (B[:3, 3] - A[:3, 3])
            length = np.linalg.norm(move)
            if length < limits.PUSH_MIN_M or np.degrees(np.arccos(np.clip(move[axis] / length, -1, 1))) \
                    > limits.PUSH_MAX_DEG:
                good = False
        if good:
            out.append(i)
    return out


def axes_test(take: Path, rig, args) -> int:
    vive = load_vive(take / "vive", rig)
    # SPEC? one-marker poses count here: only directions to 20 deg are checked, and a pushed gripper
    # often shows a single face
    cubes = sync.read_cube_csv(take / "cube.csv", ("ok", "one_marker", "high_error"))
    hand, seen = gripper(vive, args.hand, limits.RULER_STILL_S)
    if hand not in cubes:
        raise Stop("axes", f"cube.csv has no {hand} cube. Process this take first.")
    cube = cubes[hand]
    cube_seen = still_stretches((cube.t_us - cube.t_us[0]) / 1e6, cube.T, limits.RULER_STILL_S)
    to_base = {"Vive": (seen, geom.inv(rig.T_B_G_cad(hand))), "cube": (cube_seen, geom.inv(rig.T_B_Q))}
    for name, (places, T_X_B) in to_base.items():
        runs = push_runs([s._replace(T=s.T @ T_X_B) for s in places])
        if len(runs) != 1:
            raise Stop("axes", f"the {name} list ({len(places)} still places) does not show the pushes "
                               "fingertips, back, right, back, up exactly once, each 100 mm or more. "
                               "Record the axes take again.")
        print(f"{hand} {name}: fingertips = +y, right = +x, up = +z")
    return verdict(True, "axes test")


# ------------------------------------------------------------------ --lasers
def laser_numbers(folder: Path, rig) -> tuple:
    """(share of pictures with a rig marker, mean brightness of the brightest 0.1 % of the pixels)."""
    session = ego.EgoSession(folder, load_stereo(folder / "stereo_calibration.bin"))
    ids = set(rig.ids())
    found, bright = [], []
    bar = tqdm(total=len(range(0, session.pictures, limits.LASER_STEP)), desc=folder.name, unit="pic", mininterval=1.0)
    for _, _, left, right in session.frames(step=limits.LASER_STEP):
        seen = [cube_pose.find_markers(g, rig.dictionary, ids) for g in (left, right)]
        found.append(any(f.raw or f.duplicates for f in seen))
        pixels = np.concatenate([left.ravel(), right.ravel()])
        k = max(1, int(round(limits.LASER_BRIGHT_SHARE * len(pixels))))
        bright.append(float(np.partition(pixels, -k)[-k:].mean()))
        bar.update(1)
    bar.close()
    return float(np.mean(found)), float(np.mean(bright))


def lasers_test(on: Path, off: Path, rig) -> int:
    for name, folder in (("stations on ", on), ("stations off", off)):
        share, bright = laser_numbers(folder, rig)
        print(f"{name}: markers found in {100 * share:.1f} % of the pictures, brightest 0.1 % of the "
              f"pixels {bright:.1f} of 255")
    print("no pass or fail: compare the two lines")
    return 0


# ------------------------------------------------------------------ --bar
def bar_test(folder: Path, vive, args) -> int:
    out = new_file(Path(args.out) / "bar.json", args.force)
    right, left = vive["right"], vive["left"]
    t0 = right.t_us[0]
    signals = [sync.Signal((tr.t_us - t0) / 1e6, tr.T_W_X, limits.VIVE_MAX_GAP_S) for tr in (right, left)]
    t = signals[0].t
    other, ok = geom.interp_poses(signals[1].t, left.T_W_X, left.ok, t, limits.VIVE_MAX_GAP_S)
    ok &= right.ok

    # delay between the two, from their turning speeds
    grid, speed = sync.grid_speed(signals[0])
    have = grid[np.isfinite(speed)]
    delay_ms = None
    if len(have) and np.degrees(np.nanstd(speed)) >= limits.BAR_MIN_TURN_DEG_S:
        pick = have[np.linspace(0, len(have) - 1, min(limits.BAR_WINDOWS, len(have))).round().astype(int)]
        half = limits.SPEED_WINDOW_S / 2
        print("comparing the two trackers ...", file=sys.stderr, flush=True)
        fit = sync.fine_match(signals[0], signals[1], pick - half, pick + half, 0.0)
        if fit.match >= limits.BURST_MIN_MATCH:
            delay_ms = 1000 * fit.shift_s
            if fit.at_edge or abs(fit.shift_s) > limits.BAR_DELAY_S:
                raise Stop("tracker_delay", f"the two trackers are {delay_ms:+.1f} ms apart (at most "
                                            f"{1000 * limits.BAR_DELAY_S:.0f}). Use the same connection for both "
                                            "and record again.")

    R = right.T_W_X[ok]
    rel = np.swapaxes(R[:, :3, :3], 1, 2) @ other[ok, :3, :3]
    pos = np.einsum("nji,nj->ni", R[:, :3, :3], other[ok, :3, 3] - R[:, :3, 3])
    if not len(rel):
        raise Stop("role_missing", "the two trackers have no valid pose at the same time.")
    centre = np.median(pos, axis=0)
    mean_R = geom.mean_pose([geom.make(M, 0) for M in rel])[:3, :3]
    d_mm = 1000 * np.linalg.norm(pos - centre, axis=1)
    d_deg = np.degrees(Rotation.from_matrix(mean_R.T @ rel).magnitude())
    # speed of the middle of the bar over 100 ms
    mid = np.full((len(t), 3), np.nan)
    mid[ok] = 0.5 * (right.T_W_X[ok, :3, 3] + other[ok, :3, 3])
    speed_mm = np.linalg.norm(np.array([np.interp(t + limits.BAR_SPEED_S / 2, t[ok], mid[ok, k])
                                        - np.interp(t - limits.BAR_SPEED_S / 2, t[ok], mid[ok, k])
                                        for k in range(3)]), axis=0)[ok] / limits.BAR_SPEED_S * 1000
    groups = []
    edges = list(limits.BAR_GROUPS_MM_S) + [np.inf]
    for lo, hi in zip(edges[:-1], edges[1:]):
        use = (speed_mm >= lo) & (speed_mm < hi)
        row = {"speed_mm_s": [lo, None if np.isinf(hi) else hi], "samples": int(use.sum())}
        if use.any():
            for name, values in (("pos_mm", d_mm[use]), ("deg", d_deg[use])):
                row[name] = {"median": float(np.median(values)), "p90": float(np.percentile(values, 90)),
                             "max": float(values.max())}
        groups.append(row)
    sync.write_json(out, {"delay_ms": delay_ms, "length_mm": float(1000 * np.linalg.norm(centre)),
                          "groups": groups, "inputs": {"vive_csv": note_file(folder / "vive.csv")},
                          "date": datetime.date.today().isoformat()})
    print(f"trackers {1000 * np.linalg.norm(centre):.0f} mm apart; against their median, by speed of the bar:")
    for g in groups:
        lo, hi = g["speed_mm_s"]
        text = (f"{g['pos_mm']['median']:5.2f} mm {g['deg']['median']:5.2f} deg typical, "
                f"{g['pos_mm']['p90']:5.2f} mm {g['deg']['p90']:5.2f} deg at 90 %") if g["samples"] else "-"
        print(f"  {f'{lo}-{hi}' if hi else f'above {lo}':>10} mm/s: {g['samples']:7d} samples  {text}")
    print(sync.red("delay between the trackers not measured: turn the bar more") if delay_ms is None
          else f"delay between the trackers {delay_ms:+.1f} ms")
    print(f"written: {out}")
    return 0


# ------------------------------------------------------------------ main
def parse(argv) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Tests of the set-up (SPEC 5.6). Example: python check_still.py --still takes/still_1/vive")
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--still", metavar="LOG")
    what.add_argument("--knock", metavar="LOG")
    what.add_argument("--ruler", metavar="LOG", help="with --cube, --marks, --direction")
    what.add_argument("--refit", metavar="LOG", help="with --control")
    what.add_argument("--placements", metavar="LOG")
    what.add_argument("--bar", metavar="LOG")
    what.add_argument("--home", metavar="TAKE")
    what.add_argument("--axes", metavar="TAKE")
    what.add_argument("--lasers", nargs=2, metavar=("SESSION_ON", "SESSION_OFF"))
    ap.add_argument("--control", metavar="LOG", help="one still log of 60 s, for --refit")
    ap.add_argument("--cube", help="cube.csv of the ruler take")
    ap.add_argument("--marks", help="ruler marks in mm, for example 0,100,200,300")
    ap.add_argument("--direction", choices=("across", "away"))
    ap.add_argument("--hand", choices=HANDS, help="default: the tracker that moved")
    ap.add_argument("--rig", help="default: rig.json next to this script")
    ap.add_argument("--out", default=str(HERE / "calib"), help="folder of home.json and bar.json")
    ap.add_argument("--force", action="store_true", help="overwrite home.json or bar.json")
    args = ap.parse_args(argv)
    if args.ruler and not (args.cube and args.marks and args.direction):
        ap.error("--ruler needs --cube, --marks and --direction")
    if args.refit and not args.control:
        ap.error("--refit needs --control")
    return args


def run(args) -> int:
    take = args.home or args.axes
    rig = load_rig(sync.rig_of_take(Path(take), args.rig) if take else args.rig or HERE / "rig.json")
    if args.lasers:
        return lasers_test(Path(args.lasers[0]), Path(args.lasers[1]), rig)
    if args.knock:
        return knock_test(Path(args.knock), rig)
    if args.home:
        return home_test(Path(args.home), rig, args)
    if args.axes:
        return axes_test(Path(args.axes), rig, args)
    folder = Path(args.still or args.ruler or args.refit or args.placements or args.bar)
    vive = load_vive(folder, rig)
    if args.still:
        return still_test(vive)
    if args.ruler:
        return ruler_test(vive, args)
    if args.refit:
        return refit_test(vive, load_vive(args.control, rig), args)
    if args.placements:
        return placements_test(vive, folder, args)
    return bar_test(folder, vive, args)


def main(argv=None) -> int:
    def go() -> int:
        args = parse(argv)
        with warnings.catch_warnings():
            warnings.simplefilter("always", UserWarning)    # the Vive warnings belong to the result
            return run(args)

    return run_main(go)


if __name__ == "__main__":
    sys.exit(main())
