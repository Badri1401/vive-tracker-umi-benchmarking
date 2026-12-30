#!/usr/bin/env python
"""Match the camera clock and the Vive PC clock of one take by the turning speed (SPEC 5.7, 4.4).

Writes <take>/sync.json:  t_pc_us = a_us + b * (t_ego_us - t0_ego_us).
Exit code: 0 passed, 1 written but the middle burst did not pass (or there is none), 2 stopped.

Example:
  python sync.py --take takes/calib_right --stage stand
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
from scipy.signal import find_peaks
from tqdm import tqdm

from vb import geom, limits
from vb.rig import HANDS, load_rig
from vb.stop import Stop, run_main
from vb.vive_io import load_vive

HERE = Path(__file__).resolve().parent


def red(text: str) -> str:
    return f"\033[31m{text}\033[0m" if sys.stderr.isatty() else f"RED: {text}"


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, data: dict) -> None:
    """Whole file or nothing."""
    path = Path(path)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(part, path)


# ------------------------------------------------------------------ inputs
@dataclass
class CubeTrack:
    """All timed pictures of one hand: t_us camera clock, T_C_Q (NaN where not usable)."""
    t_us: np.ndarray
    T: np.ndarray
    pictures: int        # rows of this hand, with and without time

    @property
    def ok(self) -> np.ndarray:
        return np.isfinite(self.T[:, 0, 0])


def read_cube_csv(path, statuses: tuple = ("ok",)) -> dict:
    """hand -> CubeTrack. By default only status ok with two or more markers gives a pose (SPEC 5.7);
    a check that needs other poses names their statuses."""
    path = Path(path)
    if not path.is_file():
        raise Stop("no_match", f"{path} is missing. Run process_take.py or read_cube.py for this take first.")
    rows = {h: [] for h in HANDS}
    count = {h: 0 for h in HANDS}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            hand = row["hand"]
            count[hand] += 1
            if not row["t_us"]:
                continue
            T = np.full((4, 4), np.nan)
            if row["status"] in statuses and (row["status"] == "one_marker" or int(row["n_markers"]) >= 2):
                T = geom.make(geom.R_from_quat([float(row[k]) for k in ("qx", "qy", "qz", "qw")]),
                              [float(row[k]) for k in "xyz"])
            rows[hand].append((float(row["t_us"]), T))
    out = {}
    for hand, data in rows.items():
        if not data:
            continue
        data.sort(key=lambda r: r[0])
        out[hand] = CubeTrack(np.array([d[0] for d in data]), np.array([d[1] for d in data]), count[hand])
    return out


class Signal(NamedTuple):
    """Poses of one system with their own time in seconds, and how far apart two may be."""
    t: np.ndarray
    T: np.ndarray
    max_gap: float


def speed_between(sig: Signal, t0: np.ndarray, t1: np.ndarray) -> np.ndarray:
    """Turning speed (rad/s) over the windows t0..t1; NaN where a pose is missing or too far away."""
    t0, t1 = np.ravel(t0), np.ravel(t1)
    out = np.full(len(t0), np.nan)
    if len(t0) == 0:
        return out
    # only the part of the log that is asked for: this function is called often
    a = max(np.searchsorted(sig.t, t0.min()) - 2, 0)
    b = np.searchsorted(sig.t, t1.max()) + 2
    t, T = sig.t[a:b], sig.T[a:b]
    if len(t) < 2:
        return out
    good = np.isfinite(T[:, 0, 0])
    _, ok0 = geom.interp_poses(t, T, good, t0, sig.max_gap)
    _, ok1 = geom.interp_poses(t, T, good, t1, sig.max_gap)
    use = ok0 & ok1
    if use.any():
        out[use] = geom.turn_between(t, T, t0[use], t1[use])
    return out


def grid_speed(sig: Signal) -> tuple:
    """(grid times from 0, turning speed): turn between two times 33 ms apart, 100 per second."""
    grid = np.arange(0.0, sig.t[-1] + 1e-9, 1.0 / limits.SPEED_GRID_HZ)
    half = limits.SPEED_WINDOW_S / 2
    return grid, speed_between(sig, grid - half, grid + half)


def vive_signal(vive, hand: str, stage: str, t0_us: float) -> Signal:
    """Gripper in the Vive world (head: relative to the head tracker), seconds after t0_us."""
    g = vive[hand]
    T = g.T_W_X
    if stage == "head":
        h = vive["head"]
        H, _ = geom.interp_poses(h.t_us, h.T_W_X, h.ok, g.t_us, limits.VIVE_MAX_GAP_S * 1e6)
        Rt = np.swapaxes(H[:, :3, :3], 1, 2)
        rel = np.full_like(T, np.nan)
        rel[:, :3, :3] = Rt @ T[:, :3, :3]
        rel[:, :3, 3] = np.einsum("nij,nj->ni", Rt, T[:, :3, 3] - H[:, :3, 3])
        rel[:, 3] = [0, 0, 0, 1]
        T = rel
    return Signal((g.t_us - t0_us) / 1e6, T, limits.VIVE_MAX_GAP_S)


# ------------------------------------------------------------------ coarse match
class Coarse(NamedTuple):
    shift_s: float       # vive time = camera time + shift_s
    match: float
    second: float        # best value more than 0.1 s away; -1 if there is none
    ok: bool


def sliding_correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Correlation of a with b[k : k + len(a)] for every k; NaN samples of either are left out."""
    ma, mb = np.isfinite(a) * 1.0, np.isfinite(b) * 1.0
    A, B = np.where(ma > 0, a, 0.0), np.where(mb > 0, b, 0.0)
    shifts = len(b) - len(a) + 1
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    Fa = [np.conj(np.fft.rfft(x, n)) for x in (ma, A, A * A)]
    Fb = [np.fft.rfft(x, n) for x in (mb, B, B * B)]

    def c(i, j):
        return np.fft.irfft(Fa[i] * Fb[j], n)[:shifts]

    N = np.round(c(0, 0))
    Sx, Sy, Sxy, Sxx, Syy = c(1, 0), c(0, 1), c(1, 1), c(2, 0), c(0, 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        vx, vy = Sxx - Sx**2 / N, Syy - Sy**2 / N
        r = (Sxy - Sx * Sy / N) / np.sqrt(vx * vy)
    enough = (N >= max(limits.COARSE_MIN_OVERLAP_SHARE * ma.sum(), 3)) & (vx > 1e-9) & (vy > 1e-9)
    return np.where(enough, np.clip(r, -1, 1), -1.0)


def coarse_match(cube_speed: np.ndarray, vive_speed: np.ndarray) -> Coarse:
    """Offset unknown: every shift that keeps the whole camera stretch inside the Vive log."""
    if len(vive_speed) < len(cube_speed):
        raise Stop("log_short", f"the Vive log ({len(vive_speed) / limits.SPEED_GRID_HZ:.0f} s) is shorter "
                                f"than the camera recording ({len(cube_speed) / limits.SPEED_GRID_HZ:.0f} s). "
                                "Start log_vive.py before the camera and stop it after; record again.")
    r = sliding_correlation(cube_speed, vive_speed)
    k = int(np.argmax(r))
    lag = np.arange(len(r)) / limits.SPEED_GRID_HZ
    far = np.abs(lag - lag[k]) > limits.COARSE_PEAK_APART_S
    second = float(r[far].max()) if far.any() else -1.0
    best = float(r[k])
    ok = best >= limits.COARSE_MIN_MATCH and best - second >= limits.COARSE_PEAK_GAP
    return Coarse(float(lag[k]), best, second, bool(ok))


def choose_hand(cubes: dict, vive, stage: str, t0_us: float, vive_t0_us: float,
                wanted: Optional[str]) -> tuple:
    """(hand, Coarse, cube Signal, vive Signal, vive grid speed). Stops serials_swapped, no_match."""
    signals = {}
    for hand, c in cubes.items():
        if c.ok.sum() < 2 or (wanted and hand != wanted):
            continue
        sig = Signal((c.t_us - t0_us) / 1e6, c.T, limits.FINE_WINDOW_MAX_S)
        _, speed = grid_speed(sig)
        if np.isfinite(speed).any():
            signals[hand] = (sig, speed)
    if not signals:
        raise Stop("no_match", "no cube pose with two or more markers to match with"
                               + (f" for the {wanted} hand" if wanted else "") + ". Show the cube to the camera.")
    vives = {}
    for hand in HANDS:  # both trackers, also for a hand without cube poses: the serials may be swapped
        if hand in signals or hand in vive:      # vive[hand] stops if a needed tracker is not in the log
            sig = vive_signal(vive, hand, stage, vive_t0_us)
            vives[hand] = (sig, grid_speed(sig)[1])
    # the hand that moved most is tried first
    order = sorted(signals, key=lambda h: -np.nanpercentile(signals[h][1], 90))
    matches = {h: {tracker: coarse_match(signals[h][1], speed) for tracker, (_, speed) in vives.items()}
               for h in order}
    # Two hands that twist together both pass, and no single gap of 0.05 shows a swap. Both cubes
    # preferring the other tracker does.  # SPEC? stricter than SPEC 5.7, can only add a stop
    if len(matches) == 2 and len(vives) == 2:
        crossed = [(m[o], m[h]) for h, m in matches.items() for o in m if o != h]
        if all(res.ok and res.match > own.match + limits.SWAP_BOTH_HANDS_GAIN for res, own in crossed):
            raise Stop("serials_swapped", "each cube moves more like the other hand's tracker. Check the two "
                                          "tracker_serial fields in rig.json.")
    seen = []
    for hand in order:
        cube_sig, cube_speed = signals[hand]
        results = matches[hand]
        own = results[hand]
        for other, res in results.items():
            # SPEC? also with a good own match: two hands that twist together match both trackers
            if other != hand and res.ok and (not own.ok or res.match > own.match + limits.COARSE_PEAK_GAP):
                raise Stop("serials_swapped",
                           f"the {hand} cube moves like the {other} tracker (match {res.match:.2f}, own "
                           f"{own.match:.2f}). Check the two tracker_serial fields in rig.json.")
        if own.ok:
            sig, speed = vives[hand]
            return hand, own, cube_sig, sig, speed
        seen.append(f"{hand}: best {own.match:.2f}, next {own.second:.2f}")
    raise Stop("no_match", f"the camera and Vive motion do not fit ({'; '.join(seen)}; needed "
                           f"{limits.COARSE_MIN_MATCH:.2f} and {limits.COARSE_PEAK_GAP:.2f} above the next). "
                           "Give the log of this take, and record with the twists and clear movements.")


# ------------------------------------------------------------------ bursts
class Group(NamedTuple):
    t0: float            # first and last peak (or the hand-set window), seconds
    t1: float

    @property
    def mid(self) -> float:
        return 0.5 * (self.t0 + self.t1)


def find_bursts(grid: np.ndarray, speed: np.ndarray) -> list:
    """Groups of 8 or more peaks above 100 deg/s, 0.15 to 0.40 s apart."""
    peaks, _ = find_peaks(np.nan_to_num(speed), height=np.radians(limits.BURST_PEAK_DEG_S),
                          prominence=np.radians(limits.BURST_PROMINENCE_DEG_S))
    out, run = [], []
    for t in grid[peaks]:
        if run and not limits.BURST_PEAK_MIN_S - 1e-6 <= t - run[-1] <= limits.BURST_PEAK_MAX_S + 1e-6:
            if len(run) >= limits.BURST_PEAKS:
                out.append(Group(run[0], run[-1]))
            run = []
        run.append(float(t))
    if len(run) >= limits.BURST_PEAKS:
        out.append(Group(run[0], run[-1]))
    return out


def pick_bursts(groups: list, length_s: float) -> dict:
    """{'start', 'end', 'middle'?} from groups in camera seconds; stop burst if one is not usable."""
    listed = ", ".join(f"{g.mid:.1f}" for g in groups) or "none"
    hint = (f"Twist groups found at {listed} s after the first picture with a time (the camera has times for "
            f"{length_s:.1f} s). Record again, or set the three times with --bursts.")
    if len(groups) < 2:
        raise Stop("burst", f"the start or end burst is missing. {hint}")
    start, end = groups[0], groups[-1]
    for name, g in (("start", start), ("end", end)):
        if g.t0 < 0 or g.t1 > length_s:
            raise Stop("burst", f"the {name} burst is outside the camera's main stretch. {hint}")
    # without this, start + middle would pass as start + end when the end burst was not done
    if end.mid / length_s <= limits.BURST_MIDDLE_MAX_SHARE or start.mid / length_s >= limits.BURST_MIDDLE_MAX_SHARE:
        raise Stop("burst", f"the start or end burst is missing: the end burst must be in the last quarter. {hint}")
    out = {"start": start, "end": end}
    inner = [g for g in groups[1:-1]
             if limits.BURST_MIDDLE_MIN_SHARE <= g.mid / length_s <= limits.BURST_MIDDLE_MAX_SHARE]
    if inner:
        out["middle"] = min(inner, key=lambda g: abs(g.mid / length_s - 0.5))
    return out


def picture_windows(cube: Signal, g: Group) -> tuple:
    """(t0, t1) from picture to picture inside the burst, both with a cube pose, at most 70 ms apart."""
    good = np.isfinite(cube.T[:, 0, 0])
    t = cube.t[good]
    t0, t1 = t[:-1], t[1:]
    use = (t1 - t0 <= limits.FINE_WINDOW_MAX_S + 1e-9) & (t0 >= g.t0 - limits.BURST_MARGIN_S) & (t1 <= g.t1 + limits.BURST_MARGIN_S)
    return t0[use], t1[use]


class Fine(NamedTuple):
    shift_s: float
    match: float
    at_edge: bool
    windows: int


def fine_match(a_sig: Signal, b_sig: Signal, t0: np.ndarray, t1: np.ndarray, around_s: float) -> Fine:
    """Shift of b against a (b time = a time + shift), both speeds over the same windows."""
    a = speed_between(a_sig, t0, t1)
    t0, t1, a = t0[np.isfinite(a)], t1[np.isfinite(a)], a[np.isfinite(a)]
    steps = int(round(limits.FINE_RANGE_S / limits.FINE_STEP_S))
    shifts = around_s + np.arange(-steps, steps + 1) * limits.FINE_STEP_S
    none = Fine(around_s, -1.0, False, len(a))
    if len(a) < limits.BURST_MIN_WINDOWS:
        return none
    b = speed_between(b_sig, t0[None, :] + shifts[:, None], t1[None, :] + shifts[:, None]).reshape(len(shifts), -1)
    use = np.isfinite(b).all(axis=0)     # the same windows for every shift
    if use.sum() < limits.BURST_MIN_WINDOWS:
        return none
    x = a[use] - a[use].mean()
    y = b[:, use] - b[:, use].mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.nan_to_num((y @ x) / np.sqrt((y * y).sum(axis=1) * (x @ x)), nan=-1.0)
    k = int(np.argmax(r))
    return Fine(float(shifts[k]), float(r[k]), k in (0, len(shifts) - 1), int(use.sum()))


# ------------------------------------------------------------------ one take
def two_takes_warning(session: Optional[str], vive_meta: dict) -> Optional[str]:
    """Wall-clock starts of camera and Vive log; only a warning, never used for the match."""
    try:
        camera = json.loads((Path(session) / "meta.json").read_text())["started_unix_ms"]
        apart = abs(float(camera) - float(vive_meta["started_unix_ms"])) / 1000
    except (OSError, TypeError, KeyError, ValueError):
        return None
    if apart <= limits.TAKE_APART_S:
        return None
    return f"the camera and the Vive log started {apart / 60:.0f} minutes apart: two different takes?"


def cube_json(take: Path) -> dict:
    try:
        return json.loads((take / "cube.json").read_text())
    except (OSError, ValueError):
        return {}


def rig_of_take(take: Path, rig_arg: Optional[str]) -> Path:
    """--rig, else the rig.json that read_cube.py used, else the one next to the scripts."""
    if rig_arg:
        return Path(rig_arg)
    used = cube_json(take).get("inputs", {}).get("rig", {}).get("path")
    if used and Path(used).is_file():
        return Path(used)
    return HERE / "rig.json"


def match_take(take: Path, rig_path: Path, stage: str, hand: Optional[str] = None,
               bursts_s: Optional[list] = None) -> dict:
    """The content of sync.json. Stops instead of ever giving a doubtful offset."""
    rig = load_rig(rig_path)
    cubes = read_cube_csv(take / "cube.csv")
    if not cubes:
        raise Stop("no_match", f"{take / 'cube.csv'} has no picture with a time.")
    t0_us = float(min(c.t_us[0] for c in cubes.values()))
    length = float(max(c.t_us[-1] for c in cubes.values()) - t0_us) / 1e6
    bar = tqdm(total=4, desc="matching the clocks", unit="step")
    vive = load_vive(take / "vive", rig)
    bar.update(1)
    # vive times are kept relative to the start of the log, camera times to the first timed picture
    vive_t0_us = float(min(vive[h].t_us[0] for h in HANDS if h in vive))
    hand, coarse, cube_sig, vive_sig, vive_speed = choose_hand(cubes, vive, stage, t0_us, vive_t0_us, hand)
    bar.update(1)
    vive_grid = np.arange(len(vive_speed)) / limits.SPEED_GRID_HZ
    if bursts_s:
        if len(bursts_s) not in (2, 3) or sorted(bursts_s) != list(bursts_s):
            raise Stop("burst", "--bursts takes the start, middle and end time (or start and end), in order.")
        groups = [Group(t - limits.BURST_HAND_HALF_S, t + limits.BURST_HAND_HALF_S) for t in bursts_s]
        picked = {"start": groups[0], "end": groups[-1]}
        if len(groups) == 3:
            picked["middle"] = groups[1]
        found = groups
    else:
        found = [Group(g.t0 - coarse.shift_s, g.t1 - coarse.shift_s) for g in find_bursts(vive_grid, vive_speed)]
        picked = pick_bursts(found, length)
    bar.update(1)

    fits = {}
    for name in ("start", "middle", "end"):
        if name not in picked:
            continue
        t0, t1 = picture_windows(cube_sig, picked[name])
        fit = fine_match(cube_sig, vive_sig, t0, t1, coarse.shift_s)
        if fit.match < limits.BURST_MIN_MATCH or fit.at_edge:
            why = ("best value at the edge of the search" if fit.at_edge else
                   f"match {fit.match:.2f} from {fit.windows} picture pairs, needed {limits.BURST_MIN_MATCH:.2f}")
            raise Stop("burst", f"the {name} burst at {picked[name].mid:.1f} s cannot be matched: {why}. "
                                "Twist in view of the camera and record again.")
        fits[name] = (float(np.mean(0.5 * (t0 + t1))), fit)
    bar.update(1)
    bar.close()

    # t_pc (us) = camera seconds * 1e6 + offset; vive seconds = camera seconds + shift
    def offset_us(shift_s):
        return vive_t0_us + 1e6 * shift_s - t0_us

    (ts, fs), (te, fe) = fits["start"], fits["end"]
    if te - ts <= 1.0:
        raise Stop("burst", "start and end burst are the same place in time. Check --bursts.")
    os_, oe = offset_us(fs.shift_s), offset_us(fe.shift_s)
    b = 1.0 + (oe - os_) / (1e6 * (te - ts))
    a_us = t0_us + os_ - (b - 1.0) * 1e6 * ts

    def pc_us(cam_s):
        return a_us + b * 1e6 * cam_s

    drift_ppm = (b - 1.0) * 1e6
    most = limits.DRIFT_PPM + limits.DRIFT_EXTRA_S / (te - ts) * 1e6
    if abs(drift_ppm) > most:
        raise Stop("drift", f"the two clocks drift by {drift_ppm:.0f} ppm between start and end burst "
                            f"(at most {most:.0f}). The camera or Vive times of this take are not usable; "
                            "record again.")
    middle_ms, passed = None, None
    if "middle" in fits:
        tm, fm = fits["middle"]
        middle_ms = float((t0_us + 1e6 * tm + offset_us(fm.shift_s) - pc_us(tm)) / 1000)
        passed = bool(abs(middle_ms) <= 1000 * limits.MIDDLE_BURST_S)

    out_bursts = []
    for name, (tc, fit) in fits.items():
        g = picked[name]
        out_bursts.append({"name": name, "t_ego_us": t0_us + 1e6 * tc,
                           "start_ego_us": t0_us + 1e6 * g.t0, "end_ego_us": t0_us + 1e6 * g.t1,
                           "start_pc_us": pc_us(g.t0), "end_pc_us": pc_us(g.t1),
                           "offset_us": offset_us(fit.shift_s), "match": fit.match, "windows": fit.windows})
    session = cube_json(take).get("inputs", {}).get("session")
    notes = list(vive.warnings)
    apart = two_takes_warning(session, vive.meta)
    if apart:
        notes.append(apart)
    files = {"cube_csv": take / "cube.csv", "cube_json": take / "cube.json", "rig": rig_path,
             "vive_csv": take / "vive" / "vive.csv", "stations_csv": take / "vive" / "stations.csv",
             "vive_json": take / "vive" / "vive.json"}
    return {"a_us": a_us, "b": b, "t0_ego_us": t0_us, "stage": stage, "hands": [hand],
            "bursts": out_bursts, "bursts_by_hand": list(bursts_s) if bursts_s else None,
            "groups_found_s": [round(g.mid, 2) for g in found], "middle_error_ms": middle_ms,
            "passed": passed, "drift_ppm": drift_ppm, "coarse_match": coarse.match,
            "coarse_distance": coarse.match - coarse.second, "warnings": notes,
            "inputs": {k: {"path": str(Path(p).resolve()), "sha256": sha256(p)}
                       for k, p in files.items() if Path(p).is_file()},
            "date": datetime.date.today().isoformat()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Match camera and Vive clock of one take. Example: "
                    "python sync.py --take takes/calib_right --stage stand")
    ap.add_argument("--take", required=True, help="take folder with cube.csv and vive/")
    ap.add_argument("--stage", required=True, choices=("stand", "head"))
    ap.add_argument("--hand", choices=HANDS, help="the hand to match with; default: the one that fits")
    ap.add_argument("--bursts", type=float, nargs="+", metavar="S",
                    help="start, middle, end burst in seconds after the first picture with a time")
    ap.add_argument("--rig", help="default: the rig.json read_cube.py used")
    ap.add_argument("--force", action="store_true", help="overwrite sync.json")

    def go() -> int:
        args = ap.parse_args(argv)
        take = Path(args.take)
        out = take / "sync.json"
        if out.exists():
            if not args.force:
                raise Stop("exists", f"{out} exists already. Add --force to make it again.")
            out.unlink()      # a stop must not leave an old result behind
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)    # the Vive warnings are printed below
            result = match_take(take, rig_of_take(take, args.rig), args.stage, args.hand, args.bursts)
        write_json(out, result)
        say(result, out)
        return 0 if result["passed"] else 1

    return run_main(go)


def say(r: dict, out: Path) -> None:
    for text in r["warnings"]:
        print(red(text), file=sys.stderr)
    print(f"hand {r['hands'][0]}, coarse match {r['coarse_match']:.2f} "
          f"({r['coarse_distance']:.2f} above the next best)")
    for b in r["bursts"]:
        print(f"{b['name']:>6} burst at {(b['t_ego_us'] - r['t0_ego_us']) / 1e6:7.1f} s: match {b['match']:.3f}")
    if len(r["groups_found_s"]) > 3:
        print(f"twist groups found at {r['groups_found_s']} s; only start, middle and end are used")
    print(f"drift {r['drift_ppm']:.0f} ppm")
    if r["passed"]:
        print(f"sync passed: middle burst {r['middle_error_ms']:+.2f} ms")
    elif r["passed"] is None:
        print(red("sync NOT tested: there is no middle burst. This take cannot be used."))
    else:
        print(red(f"sync NOT passed: the middle burst is {r['middle_error_ms']:+.2f} ms off "
                  f"(limit {1000 * limits.MIDDLE_BURST_S:.0f} ms). This take cannot be used."))
    print(f"written: {out}")


if __name__ == "__main__":
    sys.exit(main())
