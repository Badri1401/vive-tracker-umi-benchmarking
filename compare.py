"""Cube against Vive on benchmark takes (SPEC 5.9, poses.csv: SPEC 4.6).

Writes <out>/poses.csv and <out>/report.html. Example:
  python compare.py --calib calib/stand.json --take takes/slow_right_1 takes/slow_right_2 --out out
"""
import argparse
import copy
import csv
import html
import io
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

import calib_offsets as co
from vb import geom, home, limits
from vb.rig import HANDS
from vb.stop import Stop, run_main
from vb.vive_io import same_world

PROJECT = Path(__file__).resolve().parent
TIP_B = np.array([0.0, 0.0675, -0.018, 1.0])      # finger pads in base_link (SPEC 5.9)
SPEED_GROUPS = ((0, 50), (50, 250), (250, 1000), (1000, np.inf))
CUBE_POSE = ("ok", "one_marker")
POSE_COLUMNS = ("x", "y", "z", "qx", "qy", "qz", "qw")
COLUMNS = (["take", "video_frame", "t_us", "t_pc_us", "hand", "segment", "source", "source_changed",
            *POSE_COLUMNS, "cube_status", "n_markers", "rms_px", "vive_valid",
            *("cube_" + c for c in POSE_COLUMNS), *("vive_" + c for c in POSE_COLUMNS),
            "diff_base_mm", "diff_tip_mm", "diff_deg", "speed_mm_s", "turn_deg_s", "distance_m"])

FIXED = [
    "Hidden from this comparison: (a) how the cube sits on the gripper (T_Q_B is CAD); (b) constant camera "
    "errors: marker size, focal length, picture centre, which end up in T_W_C or T_H_C; (c) Vive errors that "
    "are the same in all poses. It measures how well the two agree, not the absolute accuracy.",
    "The clocks were matched by motion. A constant delay between the systems is removed by this and is "
    "unknown. These numbers do not describe real-time use.",
    "Moving: disagreement of two systems, not the error of the cube.",
    "The cube was read by read_cube.py, not by the production pipeline.",
]


# ------------------------------------------------------------------ calibration
def load_calib(path) -> dict:
    """stand.json or head.json (with its stand.json) as one dictionary."""
    path = Path(path)
    data = co.read_json(path, "mixed_inputs")
    try:
        head = data["stage"] == "head"
        inputs = data["inputs"]
        stand = data
        if head:
            stand_path = Path(data["stand_json"]["path"])
            if not stand_path.is_file():
                stand_path = path.parent / "stand.json"
            stand = co.read_json(stand_path, "mixed_inputs")
            if co.sha256(stand_path) != data["stand_json"]["sha256"]:
                raise Stop("mixed_inputs", "stand.json was changed after head.json was made. Run the head "
                                           "calibration again.")
        rig = copy.deepcopy(stand["inputs"].get("rig", {}))
        rig.pop("head_tracker_serial", None)
        rig.update(inputs.get("rig", {}))
        wanted = {"stereo": inputs["stereo"], "layout": inputs["layout"], "rig": rig}
        chain = set()
        for part in {id(data): data, id(stand): stand}.values():
            chain |= set(part["inputs"].get("chain_sha256", [])) | co.calibration_chain(part["inputs"])
            chain |= {e["sha256"] for k in ("fit", "test") for e in part["inputs"].get(k, [])}
        return {"path": path, "stage": data["stage"],
                "T_cam": np.array(data["T_H_C" if head else "T_W_C"], float),
                "T_G_Q": {h: np.array(T, float) for h, T in stand["T_G_Q"].items()},
                "board": None if head else np.array(data["board"]["T_C_Board"], float),
                "world": data.get("world"), "wanted": wanted, "chain": chain,
                "test": data.get("test", {}), "red_lines": data.get("red_lines", [])}
    except (KeyError, TypeError, ValueError) as err:
        raise Stop("mixed_inputs", f"{path} is not a result of calib_offsets.py (field {err}).")


def home_limits(calib_path: Path) -> tuple:
    """(metres, degrees): calib/home.json of the placement test if it is there."""
    path = calib_path.parent / "home.json"
    if path.is_file():
        data = co.read_json(path, "home_moved")
        try:
            return data["limit_mm"] / 1000.0, float(data["limit_deg"])
        except (KeyError, TypeError) as err:
            raise Stop("home_moved", f"{path} has no field {err}. Run check_still.py --placements again.")
    return limits.HOME_POS_M, limits.HOME_ROT_DEG


# ------------------------------------------------------------------ one take
def hands_of(take) -> list:
    """Hands whose tracker moved; if none moved, those whose cube was seen. Unlike in the
    calibration a hand is not dropped because its cube was never read: that is a miss."""
    out, seen = [], []
    for hand in HANDS:
        if hand not in take.cube or hand not in take.vive:
            continue
        tr = take.vive[hand]
        inside = tr.ok & (tr.t_us >= take.bursts[0][0]) & (tr.t_us <= take.bursts[-1][1])
        if inside.any() and np.linalg.norm(np.ptp(tr.T_W_X[inside, :3, 3], axis=0)) >= limits.HAND_MOVED_M:
            out.append(hand)
        if np.sum(take.cube[hand]["status"] == "ok") >= limits.STILL_POSE_MIN_PICTURES:
            seen.append(hand)
    return out or seen


def picture_times(take, cube) -> tuple:
    """(PC times of all pictures, which have a real time). A picture without a time gets one from
    its neighbours ONLY so that it can be counted as a miss; no pose is computed for it (SPEC?)."""
    timed = np.isfinite(cube["t_us"])
    t = np.full(len(timed), np.nan)
    t[timed] = take.t_pc(cube["t_us"][timed])
    if timed.sum() >= 2:
        frame = cube["video_frame"].astype(float)
        between = ~timed & (frame > frame[timed][0]) & (frame < frame[timed][-1])
        t[between] = np.interp(frame[between], frame[timed], t[timed])
    return t, timed


def segment_of(t: np.ndarray, bursts: list, homes: list) -> np.ndarray:
    seg = np.full(len(t), "outside", dtype="<U7")
    seg[(t > bursts[0][1]) & (t < bursts[-1][0])] = "task"
    for a, b in homes:
        seg[(t >= a) & (t <= b)] = "home"
    for a, b in bursts:
        seg[(t >= a - limits.BURST_PAD_US) & (t <= b + limits.BURST_PAD_US)] = "burst"
    return seg


def at_times(track, times: np.ndarray) -> tuple:
    finite = np.where(np.isfinite(times), times, -np.inf)
    return geom.interp_poses(track.t_us, track.T_W_X, track.ok, finite, co.GAP_US)


def base_poses(take, calib, hand, times):
    """(T_W_B of the Vive, T_W_cam, ok) at the times; cam = camera (cam0)."""
    B, ok = at_times(take.vive[hand], times)
    T_Q_B = geom.inv(take.rig.T_B_Q)
    vive = B @ calib["T_G_Q"][hand] @ T_Q_B
    if calib["stage"] == "head":
        H, ok_h = at_times(take.vive["head"], times)
        return vive, H @ calib["T_cam"], ok, ok_h
    return vive, np.broadcast_to(calib["T_cam"], (len(times), 4, 4)), ok, np.ones(len(times), bool)


def pose_text(T) -> list:
    if T is None:
        return [""] * 7
    return [f"{v:.7f}" for v in (*T[:3, 3], *geom.quat_from_R(T[:3, :3]))]


def take_rows(take, calib, hand, homes, forced) -> list:
    """The rows of poses.csv of one hand, as dictionaries of strings."""
    cube = take.cube[hand]
    t, timed = picture_times(take, cube)
    seg = segment_of(t, take.bursts, homes)
    vive, cam, ok, ok_cam = base_poses(take, calib, hand, t)
    before = base_poses(take, calib, hand, t - limits.REPORT_SPEED_HALF_US)
    after = base_poses(take, calib, hand, t + limits.REPORT_SPEED_HALF_US)
    T_Q_B = geom.inv(take.rig.T_B_Q)
    head = calib["stage"] == "head"
    out, last_source = [], None
    for i in range(len(t)):
        status = cube["status"][i]
        T_cube = None
        if np.isfinite(cube["T"][i]).all() and ok_cam[i] and timed[i]:
            T_cube = cam[i] @ cube["T"][i] @ T_Q_B
        T_vive = vive[i] if ok[i] else None
        row = dict.fromkeys(COLUMNS, "")
        row.update(take=take.name, video_frame=str(cube["video_frame"][i]), hand=hand, segment=str(seg[i]),
                   cube_status=str(status), n_markers=str(cube["n_markers"][i]), vive_valid=str(int(ok[i])))
        if timed[i]:
            row.update(t_us=f"{cube['t_us'][i]:.3f}", t_pc_us=f"{t[i]:.1f}")
        if np.isfinite(cube["rms_px"][i]):
            row["rms_px"] = f"{cube['rms_px'][i]:.4f}"
        usable = {"cube": T_cube if status == "ok" else None, "vive": T_vive}
        order = ("cube", "vive") if forced == "auto" else (forced,)
        source = next((s for s in order if usable.get(s) is not None), "none")
        if forced == "cube" and T_cube is not None and status in CUBE_POSE:
            source, usable["cube"] = "cube", T_cube
        row["source"] = source
        if source != "none":
            row["source_changed"] = str(int(last_source is not None and source != last_source))
            last_source = source
        for prefix, T in (("", usable.get(source)), ("cube_", T_cube), ("vive_", T_vive)):
            row.update(zip((prefix + c for c in POSE_COLUMNS), pose_text(T)))
        if T_cube is not None and T_vive is not None:
            d, angle = geom.pose_error(T_vive, T_cube)
            row.update(diff_base_mm=f"{1000 * d:.4f}", diff_deg=f"{np.degrees(angle):.4f}",
                       diff_tip_mm=f"{1000 * np.linalg.norm((T_vive @ TIP_B - T_cube @ TIP_B)[:3]):.4f}")
        if before[2][i] and after[2][i] and before[3][i] and after[3][i]:
            A, B = before[0][i], after[0][i]
            if head:
                A, B = geom.inv(before[1][i]) @ A, geom.inv(after[1][i]) @ B
            d, angle = geom.pose_error(A, B)
            seconds = 2 * limits.REPORT_SPEED_HALF_US / 1e6
            row.update(speed_mm_s=f"{1000 * d / seconds:.2f}", turn_deg_s=f"{np.degrees(angle) / seconds:.2f}")
        if ok[i] and ok_cam[i]:
            cube_in_cam = geom.inv(cam[i]) @ vive[i] @ geom.inv(T_Q_B)
            row["distance_m"] = f"{np.linalg.norm(cube_in_cam[:3, 3]):.4f}"
        out.append(row)
    return out


def process_take(path, calib, home_limit, forced, rig_path, seen: dict) -> dict:
    """Everything about one take; raises Stop if the take is refused."""
    take = co.load_take(path, rig_path)
    head = calib["stage"] == "head"
    hands = hands_of(take)
    if not hands:
        co.require_tracker(take)
        raise Stop("no_match", f"{take.name}: no gripper with a Vive track and a cube.")
    if any(h not in calib["T_G_Q"] for h in hands):
        raise Stop("mixed_inputs", f"{take.name} has a gripper that is not in the calibration.")
    co.check_inputs(take, hands, copy.deepcopy(calib["wanted"]), head)
    if take.recording in calib["chain"]:
        raise Stop("reused", f"{take.name} uses a recording of the calibration. Record a new one.")
    if take.recording in seen:
        raise Stop("reused", f"{take.name} is the same recording as {seen[take.recording]}.")
    if head:
        take.vive["head"]      # stops role_missing
    red = []
    if calib["world"] is not None:
        red += same_world(calib["world"], take.vive)
    else:
        red.append("the calibration has no Vive world; stations not checked")
    if not head:
        poses = co.board_poses(take)
        co.check_board(calib["board"], poses, take.name)
        co.check_board(poses[0], poses[1:], take.name)
    homes, moved = [], []
    for hand in hands:
        track = take.vive[hand]
        windows = home.find_home(track, take.bursts[0][0], take.bursts[-1][1])
        d, angle = home.home_shift(track, windows)
        if d > home_limit[0] or np.degrees(angle) > home_limit[1]:
            raise Stop("home_moved", f"{take.name} ({hand}): home at the end is {1000 * d:.1f} mm and "
                                     f"{np.degrees(angle):.2f} deg from home at the start (limit "
                                     f"{1000 * home_limit[0]:.1f} mm and {home_limit[1]:.1f} deg). Something "
                                     "slipped: record the take again.")
        homes += windows
        moved.append(f"{hand} {1000 * d:.1f} mm, {np.degrees(angle):.2f} deg")
    rows = []
    for hand in hands:
        rows += take_rows(take, calib, hand, homes, forced)
    seen[take.recording] = take.name
    note = take.folder / "note.txt"
    return {"name": take.name, "folder": take.folder, "rows": rows,
            "red": red + co.common_red_lines(take, hands),
            "middle_ms": take.sync.get("middle_error_ms"), "home": "; ".join(moved),
            "note": note.read_text(errors="replace").strip() if note.is_file() else "",
            "files": {f: co.sha256(take.folder / f) for f in
                      ("cube.csv", "cube.json", "sync.json", "vive/vive.csv", "vive/stations.csv")}}


# ------------------------------------------------------------------ statistics
def num(rows, key) -> np.ndarray:
    return np.array([float(r[key]) if r[key] not in ("", None) else np.nan for r in rows])


def text(rows, key) -> np.ndarray:
    return np.array([str(r[key]) for r in rows])


def spread(values: np.ndarray) -> dict:
    v = values[np.isfinite(values)]
    if not len(v):
        return {"n": 0}
    return {"n": len(v), "typical": float(np.median(v)), "p90": float(np.percentile(v, 90)),
            "p95": float(np.percentile(v, 95)), "worst": float(v.max())}


def columns(rows: list) -> dict:
    """The rows of poses.csv as arrays."""
    status, valid = text(rows, "cube_status"), text(rows, "vive_valid") == "1"
    diff = num(rows, "diff_base_mm")
    cube = np.isin(status, CUBE_POSE)
    return {"status": status, "vive": valid, "cube": cube, "both": cube & valid & np.isfinite(diff),
            "diff": diff, "tip": num(rows, "diff_tip_mm"), "deg": num(rows, "diff_deg"),
            "speed": num(rows, "speed_mm_s"), "distance": num(rows, "distance_m"),
            "n_markers": num(rows, "n_markers"), "segment": text(rows, "segment"),
            "take": text(rows, "take"), "hand": text(rows, "hand"), "t": num(rows, "t_pc_us") / 1e6,
            "frame": num(rows, "video_frame")}


def shares(c: dict, pick: np.ndarray) -> dict:
    """Main number: of all pictures with a valid Vive pose, how many have a cube pose that close."""
    base = pick & c["vive"]
    n = int(base.sum())
    out = {"pictures_with_vive": n, "pictures": int(pick.sum())}
    for limit in limits.SHARE_LIMITS_M:
        mm = round(1000 * limit)
        with np.errstate(invalid="ignore"):
            good = base & c["both"] & (c["diff"] < 1000 * limit)
        out[f"share_{mm}mm"] = float(good.sum()) / n if n else None
    return out


def group(c: dict, pick: np.ndarray) -> dict:
    n = int(pick.sum())
    part = lambda m: float((pick & m).sum()) / n if n else None
    statuses, counts = np.unique(c["status"][pick], return_counts=True)
    ok = pick & c["both"]
    return {"pictures": n, "share_cube": part(c["cube"]), "share_vive": part(c["vive"]),
            "share_both": part(c["both"]), "status": {str(s): int(k) for s, k in zip(statuses, counts)},
            "base": spread(c["diff"][ok]), "tip": spread(c["tip"][ok]), "angle": spread(c["deg"][ok])}


def longest_gap(c: dict, task: np.ndarray, have: np.ndarray) -> float:
    """Longest run of task pictures without a pose, in seconds (30 pictures/s)."""
    longest, start, last = 0.0, None, None
    period = limits.PICTURE_PERIOD_US / 1e6
    order = np.lexsort((c["frame"], c["hand"], c["take"]))
    previous = None
    for i in order:
        key = (c["take"][i], c["hand"][i])
        if key != previous or not task[i] or have[i]:
            start, previous = None, key
            continue
        if start is None or (np.isfinite(c["t"][i]) and c["t"][i] - last > 1.0):
            start = c["t"][i]
        last = c["t"][i]
        if np.isfinite(last) and np.isfinite(start):
            longest = max(longest, last - start + period)
    return float(longest)


def velocities(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Vive velocity at each picture from its two neighbours; NaN where one is missing."""
    v = np.full_like(p, np.nan)
    if len(t) > 2:
        step = t[2:] - t[:-2]
        with np.errstate(invalid="ignore"):
            good = step < 2.5 * limits.PICTURE_PERIOD_US / 1e6
        v[1:-1][good] = (p[2:] - p[:-2])[good] / step[good, None]
    return v


def delay_of(v: np.ndarray, d: np.ndarray) -> float:
    """Seconds by which the cube is ahead of the Vive: sum(v·d) / sum(v·v), mean of d removed."""
    d = d - d.mean(0)
    power = float(np.sum(v * v))
    return float(np.sum(v * d) / power) if power > 0 else np.nan


def remaining_delay(t: np.ndarray, v: np.ndarray, d: np.ndarray) -> dict:
    """Delay in ms with its scatter from 10 s pieces (standard error, SPEC?), and the red flag."""
    if len(t) < 3:
        return {"ms": None, "scatter_ms": None, "red": False, "n": len(t)}
    piece = np.floor((t - t[0]) / limits.DELAY_PIECE_S)
    parts = [delay_of(v[piece == k], d[piece == k]) for k in np.unique(piece)
             if (piece == k).sum() >= limits.DELAY_PIECE_MIN_PICTURES]
    value = delay_of(v, d)
    scatter = float(np.std(parts, ddof=1) / np.sqrt(len(parts))) if len(parts) > 1 else None
    red = bool(scatter is not None and abs(value) > limits.REMAINING_DELAY_S
               and abs(value) > limits.REMAINING_DELAY_SCATTER * scatter)
    return {"ms": None if np.isnan(value) else 1000 * value,
            "scatter_ms": None if scatter is None else 1000 * scatter, "red": red, "n": len(t)}


def delays(rows: list, c: dict) -> list:
    """For each take and hand: all task pictures, each speed group, each 30 s."""
    cube = np.stack([num(rows, "cube_" + k) for k in "xyz"], axis=1)
    vive = np.stack([num(rows, "vive_" + k) for k in "xyz"], axis=1)
    out = []
    for take, hand in sorted(set(zip(c["take"], c["hand"]))):
        mine = np.flatnonzero((c["take"] == take) & (c["hand"] == hand) & np.isfinite(c["t"]))
        mine = mine[np.argsort(c["t"][mine])]
        v = velocities(c["t"][mine], vive[mine])
        use = (c["segment"][mine] == "task") & c["both"][mine] & np.isfinite(v).all(1)
        idx, v = mine[use], v[use]
        if not len(idx):
            continue
        d, t = cube[idx] - vive[idx], c["t"][idx]
        sets = [("all", np.ones(len(idx), bool))]
        for lo, hi in SPEED_GROUPS:
            with np.errstate(invalid="ignore"):
                sets.append((speed_name(lo, hi), (c["speed"][idx] >= lo) & (c["speed"][idx] < hi)))
        first = c["t"][mine][c["segment"][mine] == "task"].min()
        block = np.floor((t - first) / limits.DELAY_STRETCH_S)
        length = limits.DELAY_STRETCH_S
        sets += [(f"{int(length * k)} to {int(length * (k + 1))} s", block == k) for k in np.unique(block)]
        for name, m in sets:
            if m.sum() >= limits.DELAY_PIECE_MIN_PICTURES:
                out.append({"take": str(take), "hand": str(hand), "part": name,
                            **remaining_delay(t[m], v[m], d[m])})
    return out


def switches(rows: list, c: dict, threshold_mm) -> dict:
    """Source switches in the task, and jumps: the step of the output minus the step of the Vive."""
    out_p = np.stack([num(rows, k) for k in "xyz"], axis=1)
    vive = np.stack([num(rows, "vive_" + k) for k in "xyz"], axis=1)
    count = jumps = judged = 0
    for i in range(1, len(rows)):
        same = c["take"][i] == c["take"][i - 1] and c["hand"][i] == c["hand"][i - 1]
        if not same or c["segment"][i] != "task" or str(rows[i]["source_changed"]) != "1":
            continue
        count += 1
        jump = 1000 * np.linalg.norm((out_p[i] - out_p[i - 1]) - (vive[i] - vive[i - 1]))
        if threshold_mm is not None and np.isfinite(jump):
            judged += 1
            jumps += bool(jump > threshold_mm)
    return {"switches": count, "judged": judged, "jumps": jumps, "threshold_mm": threshold_mm}


def speed_name(lo, hi) -> str:
    return f"{lo} to {int(hi)} mm/s" if np.isfinite(hi) else f"above {lo} mm/s"


def stats(rows: list, jump_mm=None, middle_ms: dict = None) -> dict:
    """All numbers of the report from the rows of poses.csv. Only the task counts (home and
    twists are easy and set the clock). middle_ms: take -> middle burst error."""
    c = columns(rows)
    task = c["segment"] == "task"
    ok = task & c["both"]
    out = {"all": {**shares(c, task), **group(c, task)},
           "high_error": {"pictures": int((task & (c["status"] == "high_error")).sum()),
                          "base": spread(c["diff"][task & (c["status"] == "high_error")])},
           "gap_cube_s": longest_gap(c, task, c["cube"]), "gap_vive_s": longest_gap(c, task, c["vive"]),
           "switches": switches(rows, c, jump_mm), "delay": delays(rows, c)}
    out["differences"] = {k: spread(c[key][ok]) for k, key in (("base", "diff"), ("tip", "tip"), ("angle", "deg"))}
    speed = []
    for lo, hi in SPEED_GROUPS:
        with np.errstate(invalid="ignore"):
            speed.append((speed_name(lo, hi), (c["speed"] >= lo) & (c["speed"] < hi)))
    speed.append(("unknown", ~np.isfinite(c["speed"])))
    steps = np.floor(c["distance"] * 10 + 1e-9)
    distance = [(f"{k / 10:.1f} to {(k + 1) / 10:.1f} m", steps == k)
                for k in np.unique(steps[task & np.isfinite(steps)])]
    distance.append(("unknown", ~np.isfinite(steps)))
    markers = [(f"{int(k)}", c["n_markers"] == k) for k in np.unique(c["n_markers"][task])]
    for key, sets in (("by_speed", speed), ("by_distance", distance), ("by_markers", markers)):
        out[key] = {name: group(c, task & m) for name, m in sets if (task & m).any()}
    takes = [str(t) for t in np.unique(c["take"])]
    out["takes"] = {t: {**shares(c, task & (c["take"] == t)), **group(c, task & (c["take"] == t))}
                    for t in takes}
    out["hands"] = {str(h): {**shares(c, task & (c["hand"] == h)), **group(c, task & (c["hand"] == h))}
                    for h in np.unique(c["hand"][task])}
    middle = []
    for take, error in (middle_ms or {}).items():
        for name, m in speed[:-1]:
            pick = task & m & (c["take"] == take)
            if pick.any() and error is not None:
                middle.append({"take": take, "speed": name,
                               "mm": float(abs(error) / 1000 * np.median(c["speed"][pick]))})
    out["middle"] = middle
    return out


# ------------------------------------------------------------------ report
def pct(v) -> str:
    return "-" if v is None else f"{100 * v:.0f} %"


def pct1(v) -> str:
    """One decimal, cut and not rounded: 99.96 % must not read as 100 %."""
    return "-" if v is None else f"{np.floor(1000 * v + 1e-6) / 10:.1f} %"


def f1(v) -> str:
    return "-" if v is None else f"{v:.1f}"


def table(head: list, body: list) -> str:
    row = lambda cells, tag: "<tr>" + "".join(f"<{tag}>{html.escape(str(x))}</{tag}>" for x in cells) + "</tr>"
    return "<table>" + row(head, "th") + "".join(row(r, "td") for r in body) + "</table>"


def spread_cells(s: dict) -> list:
    return [f1(s.get(k)) for k in ("typical", "p90", "p95", "worst")]


def group_table(first: str, groups: dict) -> str:
    head = [first, "pictures", "with cube", "with Vive", "with both", "typical mm", "90 % mm", "95 % mm",
            "worst mm", "typical deg", "worst deg", "cube status (pictures)"]
    body = [[n, g["pictures"], pct(g["share_cube"]), pct(g["share_vive"]), pct(g["share_both"]),
             *spread_cells(g["base"]), f1(g["angle"].get("typical")), f1(g["angle"].get("worst")),
             ", ".join(f"{k} {v}" for k, v in g["status"].items())] for n, g in groups.items()]
    return table(head, body)


def headline(s: dict) -> str:
    a = s["all"]
    if not a["pictures_with_vive"]:
        return "No answer: there is no task picture with a valid Vive pose."
    return (f"In {pct1(a['share_5mm'])} of the {a['pictures_with_vive']} task pictures with a Vive pose the cube "
            f"gave a position within 5 mm of the Vive ({pct1(a['share_2mm'])} within 2 mm, "
            f"{pct1(a['share_10mm'])} within 10 mm).")


def expected_shares(stage: str, stations: int) -> dict:
    """tests/expected_shares.json: {"2": share, "5": share, "10": share} of a faultless set-up. Only if
    it was simulated for this stage and this number of stations, otherwise empty."""
    path = PROJECT / "tests" / "expected_shares.json"
    try:
        known = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return known if (known.get("stage"), known.get("stations")) == (stage, stations) else {}


def report(s: dict, facts: dict) -> str:
    """One HTML page, no internet: answer, red lines, tables, fixed sentences."""
    esc = html.escape
    expected = expected_shares(facts["stage"], facts["stations"])
    out = ["<!doctype html><meta charset='utf-8'><title>Cube against Vive</title><style>"
           "body{font-family:sans-serif;margin:2em;max-width:80em}table{border-collapse:collapse;margin:.5em 0 1.5em}"
           "td,th{border:1px solid #bbb;padding:3px 8px;text-align:right}td:first-child{text-align:left}"
           ".red{color:#b00020;font-weight:bold}</style>",
           f"<p style='font-size:1.3em'><b>{esc(headline(s))}</b></p>"]
    out += [f"<p class='red'>{esc(line)}</p>" for line in facts["red"]]
    out.append(f"<p>Stage: {facts['stage']}. Stations that count: {facts['stations']}. "
               f"People: {esc(facts['people'])}. Takes used: {len(s['takes'])}.</p>")

    out.append("<h2>Main number: cube there and close to the Vive</h2>")
    out.append(table(["closer than", "share of pictures with a Vive pose", "a faultless set-up reaches (simulation)"],
                     [[f"{mm} mm", pct1(s["all"][f"share_{mm}mm"]),
                       pct(expected[str(mm)]) if str(mm) in expected else "not simulated for this set-up"]
                      for mm in (2, 5, 10)]))
    out.append(f"<p>{s['all']['pictures']} task pictures, {s['all']['pictures_with_vive']} with a valid Vive pose. "
               "A picture without a cube pose counts as a miss.</p>")
    out.append("<h2>Differences (where both have a pose)</h2>")
    out.append(table(["", "typical", "90 %", "95 %", "worst", "pictures"],
                     [[n, *spread_cells(v), v["n"]] for n, v in
                      (("gripper base, mm", s["differences"]["base"]), ("finger pads, mm", s["differences"]["tip"]),
                       ("angle, deg", s["differences"]["angle"]))]))
    h = s["high_error"]
    out.append(f"<p>Cube poses with a high corner error (counted as misses): {h['pictures']}, typical "
               f"difference {f1(h['base'].get('typical'))} mm, worst {f1(h['base'].get('worst'))} mm.</p>")
    out.append("<h2>Each hand</h2>")
    out.append(table(["hand", "task pictures", "within 2 mm", "within 5 mm", "within 10 mm", "typical mm", "90 % mm"],
                     [[h, g["pictures"], *(pct1(g[f"share_{mm}mm"]) for mm in (2, 5, 10)),
                       f1(g["base"].get("typical")), f1(g["base"].get("p90"))] for h, g in s["hands"].items()]))
    out.append("<h2>By speed</h2>" + group_table("speed", s["by_speed"]))
    out.append("<h2>By distance from the camera</h2>" + group_table("distance", s["by_distance"]))
    out.append("<h2>By markers seen</h2>" + group_table("markers", s["by_markers"]))
    sw = s["switches"]
    out.append(f"<h2>Gaps and switches</h2><p>Longest time without a cube pose: {s['gap_cube_s']:.2f} s. "
               f"Longest time without a Vive pose: {s['gap_vive_s']:.2f} s.</p><p>Switches between cube and Vive "
               f"in poses.csv: {sw['switches']}. Jumps above {f1(sw['threshold_mm'])} mm (90 % value of the "
               f"calibration test): {sw['jumps']} of {sw['judged']} switches that could be judged.</p>")

    out.append("<h2>Each take</h2>")
    keys = ("share_2mm", "share_5mm", "share_10mm")
    body = [[n, "used", g["pictures"], *(pct(g[k]) for k in keys), f1(g["base"].get("typical")),
             f1(g["base"].get("p90")), facts["home"].get(n, "")] for n, g in s["takes"].items()]
    body += [[n, why, "", "", "", "", "", "", ""] for n, why in facts["not_used"]]
    values = [[g[k] for g in s["takes"].values() if g[k] is not None] for k in keys]
    typical = [g["base"]["typical"] for g in s["takes"].values() if "typical" in g["base"]]
    if typical:
        body.append(["median of the takes", "", "", *(pct(np.median(v)) for v in values),
                     f1(np.median(typical)), "", ""])
        body.append(["range of the takes", "", "", *(f"{pct(min(v))} to {pct(max(v))}" for v in values),
                     f"{min(typical):.1f} to {max(typical):.1f}", "", ""])
    out.append(table(["take", "what happened", "task pictures", "within 2 mm", "within 5 mm", "within 10 mm",
                      "typical mm", "90 % mm", "home moved"], body))
    out.append("<p>Pictures of one take are not independent, so no error bars are made from their number.</p>")
    out += [f"<p>Note of {esc(n)}: {esc(t)}</p>" for n, t in facts["notes"].items() if t]

    out.append("<h2>Remaining delay in the task</h2><p>Positive: the cube is ahead of the Vive. Shown, never "
               "corrected.</p>")
    out.append(table(["take", "hand", "part", "delay ms", "scatter ms", "pictures", ""],
                     [[d["take"], d["hand"], d["part"], f1(d["ms"]), f1(d["scatter_ms"]), d["n"],
                       "RED" if d["red"] else ""] for d in s["delay"]]))
    out.append("<h2>Clock match error at the middle twists, times speed</h2>")
    out.append(table(["take", "speed", "mm"], [[m["take"], m["speed"], f1(m["mm"])] for m in s["middle"]]))

    out.append("<h2>What these numbers cannot tell</h2>")
    out += [f"<p>{esc(line)}</p>" for line in FIXED]
    out.append(f"<p>Stage: {facts['stage']}. Stations that count: {facts['stations']}.</p>")
    out.append("<h2>Limits used and files</h2>")
    lim = [("shares, mm", "2, 5, 10"), ("Vive neighbours, ms", 1000 * limits.VIVE_MAX_GAP_S),
           ("home, mm and deg", f"{1000 * facts['home_limit'][0]:.1f}, {facts['home_limit'][1]:.2f}"),
           ("board moved, mm and deg", f"{1000 * limits.BOARD_MOVED_M}, {limits.BOARD_MOVED_DEG}"),
           ("station moved, mm and deg", f"{1000 * limits.STATION_POS_M}, {limits.STATION_ROT_DEG}"),
           ("remaining delay, ms and times its scatter",
            f"{1000 * limits.REMAINING_DELAY_S}, {limits.REMAINING_DELAY_SCATTER}")]
    out.append(table(["limit", "value"], lim))
    out.append(table(["file", "SHA-256"], facts["files"]))
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ main
def parse(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib", required=True, help="calib/stand.json or calib/head.json")
    ap.add_argument("--take", nargs="+", required=True, help="benchmark take folders")
    ap.add_argument("--out", required=True, help="folder for report.html and poses.csv")
    ap.add_argument("--source", choices=("auto", "cube", "vive"), default="auto", help="force one source")
    ap.add_argument("--leave-out", action="append", default=[], metavar="TAKE:REASON",
                    help="leave a take out by hand; the reason goes into the report")
    ap.add_argument("--people", default="not given", help="number of people who recorded the takes")
    ap.add_argument("--stations", type=int, choices=(1, 2, 3, 4), metavar="N",
                    help="number of base stations, used only if SteamVR listed none")
    ap.add_argument("--rig", help="rig.json (default: the one each take was read with)")
    ap.add_argument("--force", action="store_true", help="overwrite the report")
    a = ap.parse_args(argv)
    a.left_out = {}
    for item in a.leave_out:
        take, sep, why = item.partition(":")
        if not sep or not why.strip():
            ap.error(f"--leave-out {item}: write <take>:<reason>")
        a.left_out[Path(take).name] = why.strip()
    return a


def compare(a: argparse.Namespace) -> int:
    out = Path(a.out)
    csv_path, html_path = out / "poses.csv", out / "report.html"
    for path in (csv_path, html_path):
        if path.exists() and not a.force:
            raise Stop("exists", f"{path} exists already. Give another --out, or add --force.")
    calib = load_calib(a.calib)
    home_limit = home_limits(calib["path"])
    done, refused, seen = [], [], {}
    not_used = [(n, f"left out by hand: {why}") for n, why in a.left_out.items()]
    for path in tqdm(a.take, desc="comparing takes", unit="take"):
        if Path(path).name in a.left_out:
            continue
        try:
            done.append(process_take(path, calib, home_limit, a.source, a.rig, seen))
        except Stop as stop:
            refused.append((Path(path).name, stop))
    if not done:
        if refused:
            for name, stop in refused[1:]:
                print(f"{name}: {stop}", file=sys.stderr)
            raise refused[0][1]
        raise Stop("no_match", "every take was left out: there is nothing to compare.")
    given = {Path(p).resolve() for p in a.take}
    for parent in sorted({p.parent for p in given}):
        for folder in sorted(parent.iterdir()):
            if folder not in given and (folder / "vive").is_dir() and folder.name not in a.left_out:
                not_used.append((folder.name, "not given to this run"))
    not_used += [(n, f"refused, STOP [{s.code}]: {s.text}") for n, s in refused]

    rows = [r for t in done for r in t["rows"]]
    test = calib["test"]
    s = stats(rows, test.get("p90_mm"), {t["name"]: t["middle_ms"] for t in done})
    stations, station_red = co.stations_of([t["folder"] for t in done], a.stations)
    red = [f"{n} was refused: STOP [{stop.code}] {stop.text}" for n, stop in refused]
    red += [f"calibration: {line}" for line in calib["red_lines"]]
    if test.get("passed") is False:
        red.append("the test poses of this calibration FAILED")
    for t in done:
        red += t["red"]
    red += station_red
    if calib["stage"] == "head" and stations < limits.STATIONS_HEAD_MIN:
        red.append(f"head stage with {stations} stations: report only, no pass or fail")
    if calib["stage"] == "stand" and stations < limits.STATIONS_STAND_MIN:
        red.append(f"only {stations} stations: report only")
    red += [f"remaining delay in {d['take']} ({d['hand']}, {d['part']}): {d['ms']:.1f} ms"
            for d in s["delay"] if d["red"]]
    facts = {"red": list(dict.fromkeys(red)), "stage": calib["stage"], "stations": stations, "people": a.people,
             "not_used": not_used, "home": {t["name"]: t["home"] for t in done}, "home_limit": home_limit,
             "notes": {t["name"]: t["note"] for t in done},
             "files": [[str(calib["path"]), co.sha256(calib["path"])]]
             + [[f"{t['folder']}/{f}", h] for t in done for f, h in t["files"].items()]}
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    co.write_text(csv_path, buffer.getvalue())
    co.write_text(html_path, report(s, facts))
    print(headline(s))
    for line in facts["red"]:
        print(f"RED: {line}", file=sys.stderr)
    print(f"written: {html_path} and {csv_path}")
    return 1 if refused else 0


def main(argv=None) -> int:
    return run_main(lambda: compare(parse(argv)))


if __name__ == "__main__":
    sys.exit(main())
