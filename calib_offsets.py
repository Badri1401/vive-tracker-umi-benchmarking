"""Where the camera stands (T_W_C / T_H_C) and where the tracker sits on the cube (T_G_Q), from still
poses (SPEC 5.8, result files SPEC 4.5). The take loading here is also used by compare.py.

Example:
  python calib_offsets.py --stage stand --fit takes/calib_right takes/calib_left \\
    --test takes/test_right takes/test_left --expected-fit 30 30 --expected-test 20 20 --out calib/stand.json
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from scipy.optimize import least_squares
from tqdm import tqdm

from vb import geom, home, limits
from vb.rig import HANDS, Rig, load_rig
from vb.stop import Stop, run_main
from vb.vive_io import COLUMNS, Vive, load_vive, reference_motion, same_world

GAP_US = limits.VIVE_MAX_GAP_S * 1e6


# ------------------------------------------------------------------ files
def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path, code: str) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as err:
        raise Stop(code, f"cannot read {path}: {err}. Run the step that writes this file again.")


def write_text(path: Path, text: str) -> None:
    """Whole file or nothing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(text)
    os.replace(part, path)


def num(text: str) -> float:
    return float(text) if text else np.nan


def read_cube_csv(path: Path) -> dict:
    """hand -> {video_frame, t_us, status, n_markers, rms_px, T (n,4,4; NaN without a pose)}."""
    try:
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        out = {}
        for hand in HANDS:
            mine = [r for r in rows if r["hand"] == hand]
            if not mine:
                continue
            T = np.full((len(mine), 4, 4), np.nan)
            for k, r in enumerate(mine):
                if r["x"]:
                    T[k] = geom.make(geom.R_from_quat([num(r[c]) for c in ("qx", "qy", "qz", "qw")]),
                                     [num(r[c]) for c in "xyz"])
            out[hand] = {"video_frame": np.array([int(r["video_frame"]) for r in mine]),
                         "t_us": np.array([num(r["t_us"]) for r in mine]),
                         "status": np.array([r["status"] for r in mine]),
                         "n_markers": np.array([int(r["n_markers"] or 0) for r in mine]),
                         "rms_px": np.array([num(r["rms_px"]) for r in mine]), "T": T}
        return out
    except (OSError, KeyError, ValueError) as err:
        raise Stop("mixed_inputs", f"{path} cannot be read as cube.csv ({err}). Run read_cube.py again.")


@dataclass
class Take:
    name: str
    folder: Path
    cube_json: dict
    cube: dict
    sync: dict
    rig: Rig
    vive: Vive
    bursts: list          # [(start, end)] in PC microseconds, sorted
    red: list = field(default_factory=list)

    def t_pc(self, t_us):
        """Camera time -> PC time (SPEC 4.4)."""
        s = self.sync
        return s["a_us"] + s["b"] * (np.asarray(t_us, float) - s["t0_ego_us"])

    @property
    def recording(self) -> str:
        return self.cube_json["inputs"]["video"]["sha256"]


def burst_windows(sync: dict, name: str) -> list:
    """The bursts of sync.json (as sync.py writes them) as (start, end) in PC microseconds."""
    try:
        out = sorted((float(b["start_pc_us"]), float(b["end_pc_us"])) for b in sync["bursts"])
    except (KeyError, TypeError, ValueError):
        raise Stop("sync", f"{name}: sync.json has no burst times. Run sync.py again.")
    if len(out) < 2:
        raise Stop("sync", f"{name}: sync.json has no start and end burst. Run sync.py again.")
    return out


def check_fresh(folder: Path, sync: dict) -> None:
    """sync.json must belong to the cube.csv and Vive log that are in the folder now."""
    for key, rel in (("cube_csv", "cube.csv"), ("vive_csv", "vive/vive.csv")):
        entry = (sync.get("inputs") or {}).get(key)
        if entry and (folder / rel).is_file() and sha256(folder / rel) != entry.get("sha256"):
            raise Stop("sync", f"{folder.name}: {rel} was changed after sync.py ran. Run sync.py --force again.")


def load_take(folder, rig_path: Optional[str] = None) -> Take:
    """One take folder. Stops sync, calibration_not_own, mixed_inputs and those of rig and Vive."""
    folder = Path(folder)
    name = folder.name
    if not (folder / "sync.json").is_file():
        raise Stop("sync", f"{name} has no sync.json. Run process_take.py for this take.")
    sync = read_json(folder / "sync.json", "sync")
    if sync.get("passed") is not True:
        raise Stop("sync", f"the clock match of {name} has not passed (passed = {sync.get('passed')}). "
                           "Do not use this take; record it again.")
    check_fresh(folder, sync)
    info = read_json(folder / "cube.json", "mixed_inputs")
    try:
        inputs = info["inputs"]
        stereo = inputs["stereo"]
        rig_entry, video = inputs["rig"], inputs["video"]["sha256"]
        inputs["layout"]
    except (KeyError, TypeError) as err:
        raise Stop("mixed_inputs", f"{name}: cube.json has no field {err}. Run read_cube.py again.")
    if not str(stereo.get("source", "")).startswith("own") or stereo.get("passed") is not True:
        raise Stop("calibration_not_own", f"{name} was read with a camera file that is not our own passed "
                                          "calibration. Run calib_camera.py, then process the take again.")
    rig = load_rig(rig_path or rig_entry["path"])
    vive = load_vive(folder / "vive", rig)
    take = Take(name, folder, info, read_cube_csv(folder / "cube.csv"), sync, rig, vive,
                burst_windows(sync, name))
    if not rig_path and Path(rig_entry["path"]).is_file() and sha256(rig_entry["path"]) != rig_entry.get("sha256"):
        take.red.append(f"{name}: rig.json was changed after this take was read; the values used then "
                        "cannot be seen. Run process_take.py --force if marker values changed.")
    return take


def hands_of(take: Take) -> list:
    """The hands that are used in this take: cube seen and tracker moved (a gripper that only lies
    there is not one)."""
    out = []
    for hand in HANDS:
        cube = take.cube.get(hand)
        if cube is None or hand not in take.vive or np.sum(cube["status"] == "ok") < limits.STILL_POSE_MIN_PICTURES:
            continue
        tr = take.vive[hand]
        inside = tr.ok & (tr.t_us >= take.bursts[0][0]) & (tr.t_us <= take.bursts[-1][1])
        if inside.any() and np.linalg.norm(np.ptp(tr.T_W_X[inside, :3, 3], axis=0)) >= limits.HAND_MOVED_M:
            out.append(hand)
    return out


def require_tracker(take: Take) -> None:
    """For a take in which no hand can be used: stop rig_field or role_missing if the reason is a
    gripper whose cube is seen but whose tracker is not known or not in the log."""
    for hand, cube in take.cube.items():
        if np.sum(cube["status"] == "ok") >= limits.STILL_POSE_MIN_PICTURES:
            take.vive[hand]


def used_rig_values(rig: Rig, hands, head: bool) -> dict:
    """The only values of rig.json that must be the same everywhere (SPEC 5.8)."""
    d = rig.data
    out = {"design": d["design"], "dictionary": d["dictionary"]}
    for h in hands:
        out[h] = {"tracker_serial": d[h]["tracker_serial"],
                  "markers": {i: {k: m[k] for k in ("face", "side_mm")} for i, m in d[h]["markers"].items()}}
    if head:
        out["head_tracker_serial"] = d["head"]["tracker_serial"]
    return out


def layout_of(take: Take, hand: str):
    """"cad" or the {path, sha256} of the layout file the cube of this hand was read with."""
    entry = take.cube_json["inputs"]["layout"].get(hand, "cad")
    return entry if isinstance(entry, dict) else "cad"


def layout_sha(entry) -> str:
    return entry["sha256"] if isinstance(entry, dict) else "cad"


def check_inputs(take: Take, hands: list, wanted: dict, head: bool) -> None:
    """Stop mixed_inputs if the take differs from `wanted` = {stereo, layout: {hand}, rig}. Fills
    `wanted` with what it does not have yet, so that the takes are compared with each other."""
    def differ(what):
        raise Stop("mixed_inputs", f"{take.name} was read with another {what} than the rest. "
                                   "Run process_take.py --force again for all takes.")

    stereo = take.cube_json["inputs"]["stereo"]
    if wanted.setdefault("stereo", stereo).get("sha256") != stereo["sha256"]:
        differ("camera file")
    values = used_rig_values(take.rig, hands, head)
    rig = wanted.setdefault("rig", {})
    for key, value in values.items():
        if rig.setdefault(key, value) != value:
            differ(f"value of rig.json ({key})")
    for hand in hands:
        entry = layout_of(take, hand)
        if layout_sha(wanted.setdefault("layout", {}).setdefault(hand, entry)) != layout_sha(entry):
            differ(f"cube file for the {hand} gripper")


def calibration_chain(inputs: dict) -> set:
    """SHA-256 of the recordings behind a cube layout and a camera file (SPEC 5.8, `reused`)."""
    out = set()
    entries = [e for e in inputs.get("layout", {}).values() if isinstance(e, dict)]
    for entry in entries + [inputs.get("stereo") or {}]:
        path = entry.get("path")
        if not path or not Path(path).is_file() or Path(path).suffix != ".json":
            continue
        data = read_json(path, "mixed_inputs")
        for e in (data.get("inputs") or {}).values():
            # factory = the stereo file of a recording, not a recording
            if isinstance(e, dict) and e.get("sha256") and not str(e.get("path", "")).endswith(".bin"):
                out.add(e["sha256"])
    return out


def common_red_lines(take: Take, hands: list) -> list:
    """Red lines that a take brings with it, for every report (SPEC 3.4, 3.5, 4.1)."""
    red, info, name = list(take.red), take.cube_json, take.name
    distance = info.get("distance") or {}
    value = distance.get("value")
    shown = "not measured" if value is None else f"{100 * value:+.2f} %"
    if not distance:
        red.append(f"{name}: distance check not in cube.json")
    elif not limits.DISTANCE_CONFIRMED:
        red.append(f"{name}: distance_unconfirmed, both eyes against marker size {shown}")
    elif distance.get("red"):
        red.append(f"{name}: distance check, both eyes against marker size {shown}")
    for key, what in (("epipolar_status", "lens check"), ("eye_order", "eye order check")):
        if info.get(key) == "not checked":
            red.append(f"{name}: {what} not done")
    for hand in hands:
        if not take.rig.size_measured(hand):
            red.append(f"{name}: {hand} gripper has markers that are not measured")
        if layout_of(take, hand) == "cad":
            red.append(f"{name}: {hand} cube places are from CAD, not from a layout recording")
    for hand, cube in take.cube.items():
        if hand not in take.vive and np.sum(cube["status"] == "ok") >= limits.STILL_POSE_MIN_PICTURES:
            red.append(f"{name}: the {hand} cube is seen but its tracker is not in rig.json or not in the log; "
                       "this hand is left out")
    motion = reference_motion(take.vive)
    if motion is None:
        red.append(f"{name}: no reference tracker")
    elif motion.red:
        red.append(f"{name}: camera stand or a station moved at {motion.first_red_s:.0f} s "
                   f"(reference tracker {1000 * motion.shift_m:.1f} mm, {np.degrees(motion.turn_rad):.2f} deg)")
    return red


def station_count(vive_folder: Path) -> tuple:
    """(stations listed in the log, stations that count: at most 2 rows not valid, or 1 %) (SPEC 5.9)."""
    total, bad = {}, {}
    with open(vive_folder / "stations.csv", newline="") as f:
        for r in csv.DictReader(f):
            if set(r) != set(COLUMNS) or None in r.values():
                continue
            dev = r["dev"]
            total[dev] = total.get(dev, 0) + 1
            ok = float(r["connected"]) == 1 and float(r["valid"]) == 1 and float(r["result"]) == 200
            bad[dev] = bad.get(dev, 0) + (not ok)
    good = sum(1 for d in total if bad[d] <= max(limits.STATION_BAD_ROWS, limits.STATION_BAD_SHARE * total[d]))
    return len(total), good


def stations_of(folders: list, typed: Optional[int]) -> tuple:
    """(stations that count over all takes, red lines). The number typed with --stations is used only
    for a log in which SteamVR lists no station at all; listed stations always win."""
    numbers, none_listed = [], False
    for folder in folders:
        listed, good = station_count(folder / "vive")
        if not listed:
            none_listed = True
            good = typed or 0
        numbers.append(good)
    red = []
    if none_listed and typed:
        red.append(f"number of stations typed by hand: {typed}, SteamVR listed none")
    elif none_listed:
        red.append("SteamVR listed no station, so the result is a report only. If you know how many "
                   "stations ran, give --stations N")
    return min(numbers), red


def board_poses(take: Take) -> list:
    board = take.cube_json.get("board")
    try:
        return [np.array(board[end]["T_C_Board"], float).reshape(4, 4) for end in ("start", "end")]
    except (TypeError, KeyError, ValueError):
        raise Stop("board_missing", f"{take.name} has no board pose at its start and end. Keep the board on "
                                    "the table in the picture and run process_take.py for a stand take.")


def check_board(reference: np.ndarray, poses: list, name: str) -> None:
    for T in poses:
        d, a = geom.pose_error(reference, T)
        if d > limits.BOARD_MOVED_M or np.degrees(a) > limits.BOARD_MOVED_DEG:
            raise Stop("camera_moved", f"{name}: the board is {1000 * d:.1f} mm and {np.degrees(a):.2f} deg "
                                       "from where it was. The camera stand or the board moved: repeat step 12.")


# ------------------------------------------------------------------ still poses
def relative_track(take: Take, hand: str, stage: str):
    """(t_us, T, ok) of the gripper tracker relative to the camera side: W on the stand, the head
    tracker on the head."""
    tr = take.vive[hand]
    if stage == "stand":
        return tr.t_us, tr.T_W_X, tr.ok
    head = take.vive["head"]
    H, ok = geom.interp_poses(head.t_us, head.T_W_X, head.ok, tr.t_us, GAP_US)
    ok = ok & tr.ok
    T = np.full((len(ok), 4, 4), np.nan)
    T[ok] = np.reshape([geom.inv(h) @ g for h, g in zip(H[ok], tr.T_W_X[ok])], (-1, 4, 4))
    return tr.t_us, T, ok


def still_poses(t, T, ok, window, stage: str, bursts: list = ()) -> list:
    """The still poses inside `window`: each a list of (t0, t1) stretches in PC microseconds. Two
    neighbouring stretches less than 10 mm and 5 degrees apart are one pose.

    The bursts are left out: two means 0.5 s apart are the same in a twist of 2 per second, so the
    speed of SPEC 5.8 takes the middle burst for a hold (SPEC?)."""
    max_v, max_w = ((limits.STILL_POSE_HEAD_M_S, limits.STILL_POSE_HEAD_DEG_S) if stage == "head" else
                    (limits.STILL_POSE_STAND_M_S, limits.STILL_POSE_STAND_DEG_S))
    keep = (t >= window[0]) & (t <= window[1])
    t, T, ok = t[keep], T[keep], ok[keep].copy()
    for a, b in bursts:
        ok[(t >= a - limits.BURST_PAD_US) & (t <= b + limits.BURST_PAD_US)] = False
    poses, last = [], None
    for a, b in home.still_runs(t, T, ok, max_v, np.radians(max_w)):
        mean = geom.mean_pose(T[a:b + 1][ok[a:b + 1]])
        if last is not None:
            d, angle = geom.pose_error(last, mean)
            if d < limits.SAME_HOLD_M and np.degrees(angle) < limits.SAME_HOLD_DEG:
                poses[-1].append((float(t[a]), float(t[b])))
                last = mean
                continue
        poses.append([(float(t[a]), float(t[b]))])
        last = mean
    return [p for p in poses if sum(b - a for a, b in p) >= limits.STILL_POSE_MIN_S * 1e6]


def averaged_pose(take: Take, hand: str, stage: str, stretches: list):
    """(A = mean T_C_Q, B = mean T_W_G or T_H_G, pictures) over the same pictures, or (None, None, n)."""
    cube = take.cube[hand]
    t_pc = take.t_pc(cube["t_us"])
    pick = np.zeros(len(t_pc), bool)
    for a, b in stretches:
        pick |= (t_pc >= a) & (t_pc <= b)
    pick &= cube["status"] == "ok"
    times = t_pc[pick]
    tr = take.vive[hand]
    B, ok = geom.interp_poses(tr.t_us, tr.T_W_X, tr.ok, times, GAP_US)
    if stage == "head":
        head = take.vive["head"]
        H, ok_h = geom.interp_poses(head.t_us, head.T_W_X, head.ok, times, GAP_US)
        ok = ok & ok_h
        B[ok] = np.reshape([geom.inv(h) @ g for h, g in zip(H[ok], B[ok])], (-1, 4, 4))
    n = int(ok.sum())
    if n < limits.STILL_POSE_MIN_PICTURES:
        return None, None, n
    return geom.mean_pose(cube["T"][pick][ok]), geom.mean_pose(B[ok]), n


def take_poses(take: Take, hand: str, stage: str, expected: int, skips: list, is_test: bool) -> tuple:
    """(usable [(A, B, time_s)], lost times_s, skipped times_s) of one hand in one take."""
    cube_t = take.cube[hand]["t_us"]
    zero = take.t_pc(np.nanmin(cube_t))
    stretches = still_poses(*relative_track(take, hand, stage),
                            (take.bursts[0][1], take.bursts[-1][0]), stage, take.bursts)
    seconds = lambda p: (p[0][0] - zero) / 1e6
    skipped = []
    for when in skips:
        hit = [p for p in stretches if seconds(p) - limits.SKIP_REACH_S <= when <= (p[-1][1] - zero) / 1e6 + limits.SKIP_REACH_S]
        # in a test take a stretch may only go while there are more than were announced
        if hit and not (is_test and len(stretches) <= expected):
            stretches.remove(hit[0])
            skipped.append(seconds(hit[0]))
    if len(stretches) > expected:
        times = ", ".join(f"{seconds(p):.1f}" for p in stretches)
        raise Stop("pose_count", f"{take.name} ({hand}): {len(stretches)} still poses, you gave {expected}. "
                                 f"They start at {times} s (after the first picture with a "
                                 f"time). Correct the number or use --skip {take.name}:<time>.")
    usable, lost = [], []
    for p in stretches:
        A, B, _ = averaged_pose(take, hand, stage, p)
        if A is None:
            lost.append(seconds(p))
        else:
            usable.append((A, B, seconds(p)))
    return usable, lost, skipped


# ------------------------------------------------------------------ solving
def shah(A: list, B: list) -> tuple:
    """First answer for B_i · T_G_Q = T_cam · A_i: (T_G_Q, T_cam) with T_cam = T_W_C or T_H_C.
    Mapping of the OpenCV names as in PLAN.md step 4."""
    R_qg, t_qg, R_cw, t_cw = cv2.calibrateRobotWorldHandEye(
        [a[:3, :3] for a in A], [a[:3, 3] for a in A], [b[:3, :3] for b in B], [b[:3, 3] for b in B],
        method=cv2.CALIB_ROBOT_WORLD_HAND_EYE_SHAH)
    return geom.inv(geom.make(R_qg, t_qg)), geom.inv(geom.make(R_cw, t_cw))


def moved(T: np.ndarray, x: np.ndarray) -> np.ndarray:
    """T with a small change: rotation vector x[:3] and shift x[3:]."""
    return geom.make(geom.exp_so3(x[:3]) @ T[:3, :3], T[:3, 3] + x[3:])


def joint_fit(data: dict, T_cam: np.ndarray, T_G_Q: dict, fixed_G: bool = False) -> tuple:
    """All poses together. data: hand -> (A (n,4,4), B (n,4,4)). Returns (T_cam, T_G_Q per hand).
    fixed_G (head stage): only T_cam is solved."""
    hands = list(data)

    def unpack(x):
        G = {h: (T_G_Q[h] if fixed_G else moved(T_G_Q[h], x[6 * (k + 1):6 * (k + 2)]))
             for k, h in enumerate(hands)}
        return moved(T_cam, x[:6]), G

    def residuals(x):
        C, G = unpack(x)
        out = []
        for h in hands:
            A, B = data[h]
            L, M = B @ G[h], C @ A
            turn = np.swapaxes(L[:, :3, :3], 1, 2) @ M[:, :3, :3]
            out.append((M[:, :3, 3] - L[:, :3, 3]).ravel() / limits.SOLVE_SCALE_POS_M)
            out.append(np.array([geom.log_so3(R) for R in turn]).ravel() / np.radians(limits.SOLVE_SCALE_ROT_DEG))
        return np.concatenate(out)

    size = 6 if fixed_G else 6 * (len(hands) + 1)
    fit = least_squares(residuals, np.zeros(size), loss="soft_l1", x_scale=0.01)
    return unpack(fit.x)


def check_agreement(first: np.ndarray, final: np.ndarray, what: str) -> None:
    """Gross check: the closed-form and the final answer must be close (SPEC 5.8)."""
    d, a = geom.pose_error(first, final)
    if d > limits.AGREE_POS_M or np.degrees(a) > limits.AGREE_ROT_DEG:
        raise Stop("no_agreement", f"{what}: the two ways of calculating differ by {1000 * d:.0f} mm and "
                                   f"{np.degrees(a):.1f} deg. Check that the takes and their files belong together.")


def turn_spread(B: np.ndarray) -> tuple:
    """(singular values in degrees, their axes as rows, in the tracker frame) of the turns about the mean."""
    mean = geom.mean_pose(B)[:3, :3]
    rv = np.array([geom.log_so3(mean.T @ R) for R in B[:, :3, :3]])
    _, s, axes = np.linalg.svd(rv - rv.mean(0), full_matrices=False)
    return np.degrees(s) / np.sqrt(len(rv)), axes


def check_turning(B: np.ndarray, R_B_G: np.ndarray, hand: str) -> list:
    """Stop turning if the gripper was turned about only one axis. Returns the three values in degrees."""
    spread, axes = turn_spread(B)
    if spread[1] < limits.MIN_SECOND_TURN_DEG:
        names = ["left-right axis (x)", "axis to the fingertips (y)", "up axis (z)"]
        missing = []
        for k in (1, 2):
            n = names[int(np.argmax(np.abs(R_B_G @ axes[k])))]
            if spread[k] < limits.MIN_SECOND_TURN_DEG and n not in missing:
                missing.append(n)
        raise Stop("turning", f"the {hand} gripper was not turned enough (second value {spread[1]:.1f} deg, "
                              f"needed {limits.MIN_SECOND_TURN_DEG:.0f}). Also turn it about its "
                              f"{' and its '.join(missing)}, about 30 degrees each way.")
    return [float(v) for v in spread]


def jackknife(values: list, full: np.ndarray) -> tuple:
    """Standard error (metres, radians) of a pose from the poses solved without one input each."""
    n = len(values)
    p = np.array([v[:3, 3] for v in values])
    r = np.array([geom.log_so3(full[:3, :3].T @ v[:3, :3]) for v in values])
    scale = (n - 1) / n
    return (float(np.sqrt(scale * np.sum((p - p.mean(0)) ** 2))),
            float(np.sqrt(scale * np.sum((r - r.mean(0)) ** 2))))


def leave_one_out(data: dict, T_cam: np.ndarray, T_G_Q: dict, head: bool) -> dict:
    """name -> (metres, radians): T_G_Q of each hand on the stand, T_H_C on the head."""
    cases = [(h, i) for h in data for i in range(len(data[h][0]))]
    got = {name: [] for name in (["T_H_C"] if head else list(data))}
    for hand, i in tqdm(cases, desc="leaving out one pose", unit="pose"):
        less = dict(data)
        less[hand] = tuple(np.delete(v, i, axis=0) for v in data[hand])
        C, G = joint_fit(less, T_cam, T_G_Q, fixed_G=head)
        if head:
            got["T_H_C"].append(C)
        else:
            got[hand].append(G[hand])
    if head:
        return {"T_H_C": jackknife(got["T_H_C"], T_cam)}
    return {h: jackknife(got[h], T_G_Q[h]) for h in data}


def check_cad(T: np.ndarray, T_cad: np.ndarray, hand: str) -> dict:
    """Stop cad if the tracker does not sit where the drawing says (SPEC 5.8)."""
    d = T[:3, 3] - T_cad[:3, 3]
    angle = np.degrees(np.linalg.norm(geom.log_so3(T_cad[:3, :3].T @ T[:3, :3])))
    out = {"position_mm": [float(v) for v in 1000 * d], "angle_deg": float(angle)}
    if np.any(np.abs(d) > limits.CAD_AXIS_M) or angle > limits.CAD_ROT_DEG:
        turned = min(abs(angle - 90), abs(angle - 180)) <= limits.CAD_TURNED_DEG
        raise Stop("cad", f"the {hand} tracker is {np.abs(d).max() * 1000:.1f} mm and {angle:.1f} deg from the "
                          "drawing. " + ("The tracker axes are turned. " if turned else "")
                   + "Check that the pin is in its hole and the bracket is on the outer side.")
    return out


# ------------------------------------------------------------------ test poses
def pose_differences(data: dict, T_cam: np.ndarray, T_G_Q: dict, T_Q_B: np.ndarray) -> tuple:
    """(mm, deg) of each pose at base_link, cube against Vive."""
    mm, deg = [], []
    for h, (A, B) in data.items():
        for a, b in zip(A, B):
            d, angle = geom.pose_error(b @ T_G_Q[h] @ T_Q_B, T_cam @ a @ T_Q_B)
            mm.append(1000 * d)
            deg.append(float(np.degrees(angle)))
    return np.array(mm), np.array(deg)


def judge(mm: np.ndarray, deg: np.ndarray, stage: str, stations: int, usable: list) -> dict:
    """The verdict on the test poses. usable: (name, got, expected) per take and hand."""
    out = {"poses": len(mm), "lost": [f"{n}: {g} of {e}" for n, g, e in usable if g < e]}
    if len(mm) == 0:
        return {**out, "passed": False, "why": ["no usable test pose"]}
    values = {"median_mm": np.median(mm), "p90_mm": np.percentile(mm, 90), "max_mm": mm.max(),
              "median_deg": np.median(deg), "p90_deg": np.percentile(deg, 90), "max_deg": deg.max()}
    out.update({k: float(v) for k, v in values.items()})
    why = [f"{n}: only {g} of {e} poses usable" for n, g, e in usable
           if g < limits.TEST_USABLE_SHARE * e - 1e-9]
    least = limits.STATIONS_HEAD_MIN if stage == "head" else limits.STATIONS_STAND_MIN
    if stations < least:
        return {**out, "passed": None, "why": why + [f"{stage} with fewer than {least} stations: report only"]}
    head = stage == "head"
    wanted = {"median_mm": 1000 * (limits.HEAD_MEDIAN_M if head else limits.STAND_MEDIAN_M),
              "median_deg": limits.HEAD_MEDIAN_DEG if head else limits.STAND_MEDIAN_DEG,
              "p90_mm": 1000 * (limits.HEAD_P90_M if head else limits.STAND_P90_M),
              "p90_deg": limits.HEAD_P90_DEG if head else limits.STAND_P90_DEG,
              "max_mm": 1000 * limits.TEST_MAX_M}
    out["limits"] = wanted
    why += [f"{k} is {out[k]:.2f}, limit {v:g}" for k, v in wanted.items() if out[k] > v + 1e-9]
    return {**out, "passed": not why, "why": why}


def judge_hands(test: dict, hands: list, T_cam, T_G_Q, T_Q_B, stage: str, stations: int, usable: list) -> dict:
    """The verdict over all test poses, plus one for each hand in "hands" with the same limits. It is
    passed only if every hand passes: a bad hand must not hide behind a good one. A fitted hand
    without test poses has not passed. usable: (name, got, expected, hand)."""
    mm, deg = pose_differences(test, T_cam, T_G_Q, T_Q_B)
    out = judge(mm, deg, stage, stations, [u[:3] for u in usable])
    out["hands"] = {}
    for hand in hands:
        mine = {hand: test[hand]} if hand in test else {}
        m, d = pose_differences(mine, T_cam, T_G_Q, T_Q_B)
        out["hands"][hand] = judge(m, d, stage, stations, [u[:3] for u in usable if u[3] == hand])
    words = [v["passed"] for v in out["hands"].values()] + [out["passed"]]
    out["passed"] = False if False in words else None if None in words else True
    out["why"] = out.get("why", []) + [f"{h} hand: {w}" for h, v in out["hands"].items()
                                       if v["passed"] is False for w in v["why"]]
    return out


# ------------------------------------------------------------------ main
def parse(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("stand", "head"), required=True)
    ap.add_argument("--fit", nargs="+", required=True, help="take folders to solve from")
    ap.add_argument("--test", nargs="+", required=True, help="other recordings, to test the result")
    ap.add_argument("--expected-fit", nargs="+", type=int, required=True, help="poses in each fit take")
    ap.add_argument("--expected-test", nargs="+", type=int, required=True, help="poses in each test take")
    ap.add_argument("--skip", action="append", default=[], metavar="TAKE:SECONDS",
                    help="leave out the still stretch at this time (it was not a pose)")
    ap.add_argument("--out", required=True, help="calib/stand.json or calib/head.json")
    ap.add_argument("--stations", type=int, choices=(1, 2, 3, 4), metavar="N",
                    help="number of base stations, used only if SteamVR listed none")
    ap.add_argument("--stand", help="head stage: stand.json (default: stand.json next to --out)")
    ap.add_argument("--rig", help="rig.json (default: the one each take was read with)")
    ap.add_argument("--force", action="store_true", help="overwrite the result file")
    a = ap.parse_args(argv)
    if len(a.fit) != len(a.expected_fit) or len(a.test) != len(a.expected_test):
        ap.error("give one number of poses for each take, in the same order")
    a.skips = {}
    for text in a.skip:
        take, _, when = text.rpartition(":")
        try:
            a.skips.setdefault(Path(take).name, []).append(float(when))
        except ValueError:
            ap.error(f"--skip {text}: write <take>:<seconds>")
    return a


def calibrate(a: argparse.Namespace) -> dict:
    out = Path(a.out)
    if out.exists() and not a.force:
        raise Stop("exists", f"{out} exists already. Give another --out, or add --force.")
    head = a.stage == "head"
    red, wanted, stand, stand_path, chain = [], {}, None, None, set()
    if head:
        stand_path = Path(a.stand) if a.stand else out.parent / "stand.json"
        stand = read_json(stand_path, "mixed_inputs")
        chain |= set(stand["inputs"].get("chain_sha256", [])) | calibration_chain(stand["inputs"])
        chain |= {e["sha256"] for part in ("fit", "test") for e in stand["inputs"].get(part, [])}

    paths = [(p, "fit", n) for p, n in zip(a.fit, a.expected_fit)]
    paths += [(p, "test", n) for p, n in zip(a.test, a.expected_test)]
    takes, seen = [], {}
    for path, part, expected in tqdm(paths, desc="loading takes", unit="take"):
        take = load_take(path, a.rig)
        hands = hands_of(take)
        if not hands:
            require_tracker(take)
            raise Stop("pose_count", f"{take.name}: no gripper with a cube and a moving tracker between the "
                                     "twists. Check the take.")
        check_inputs(take, hands, wanted, head)
        if take.recording in seen or take.recording in chain:
            raise Stop("reused", f"{take.name} uses the same recording as {seen.get(take.recording, 'an earlier step')}. "
                                 "Use a new recording.")
        seen[take.recording] = take.name
        takes.append((take, part, expected, hands))
    used_chain = calibration_chain(wanted)
    for sha, name in seen.items():
        if sha in used_chain:
            raise Stop("reused", f"{name} was also used for the cube layout or the camera calibration. "
                                 "Use a new recording.")
    chain |= used_chain
    if head:
        if stand["inputs"].get("stereo", {}).get("sha256") != wanted["stereo"]["sha256"]:
            raise Stop("mixed_inputs", "the head takes use another camera file than stand.json.")
        for h, entry in wanted["layout"].items():
            if h not in stand["T_G_Q"] or layout_sha(stand["inputs"]["layout"].get(h)) != layout_sha(entry):
                raise Stop("mixed_inputs", f"stand.json has no {h} gripper with the same cube file.")
            if stand["inputs"]["rig"].get(h) != wanted["rig"].get(h):
                raise Stop("mixed_inputs", f"stand.json was made with other rig.json values for the {h} gripper.")

    # one world; the board (stand) has not moved
    first = takes[0][0]
    for take, _, _, hands in takes:
        red += same_world(first.vive, take.vive)
        red += common_red_lines(take, hands)
        if not head:
            board_poses(take)     # stops board_missing before any comparison
    if not head:     # every pair, not only against the first
        every = [(t.name, T) for t, _, _, _ in takes for T in board_poses(t)]
        for _, T in every:
            check_board(T, [U for _, U in every], "between the takes")

    data = {"fit": {}, "test": {}}
    usable, skipped, matched = [], [], {}
    for take, part, expected, hands in takes:
        if head:
            take.vive["head"]     # stops role_missing
        for hand in hands:
            got, lost, gone = take_poses(take, hand, a.stage, expected, a.skips.get(take.name, []),
                                         part == "test")
            data[part].setdefault(hand, []).extend((A, B) for A, B, _ in got)
            skipped += [f"{take.name} ({hand}): stretch at {s:.1f} s left out by --skip" for s in gone]
            matched[take.name] = matched.get(take.name, 0) + len(gone)
            usable.append((f"{take.name} ({hand})", len(got), expected, part, hand))
    for name, times in a.skips.items():
        if not matched.get(name):
            red.append(f"--skip {name}:{times} left out nothing")
    stacked = {part: {h: (np.array([p[0] for p in v]), np.array([p[1] for p in v]))
                      for h, v in d.items() if v} for part, d in data.items()}
    fit = stacked["fit"]
    rig = first.rig
    count = {h: len(v[0]) for h, v in fit.items()}
    total = sum(count.values())
    if not fit or (total if head else min(count.values())) < limits.POSES_MIN_FIT:
        # SPEC? section 6 has no code of its own for too few poses
        raise Stop("uncertain", f"only {count} poses to fit, at least {limits.POSES_MIN_FIT} are needed. "
                                "Record 30 poses.")

    result = {"stage": a.stage, "date": datetime.date.today().isoformat()}
    values, differences = {}, {}
    if head:
        T_G_Q = {h: np.array(stand["T_G_Q"][h], float) for h in fit}
        starts = [b @ T_G_Q[h] @ geom.inv(a_) for h, (A, B) in fit.items() for a_, b in zip(A, B)]
        T_first = geom.mean_pose(starts)
        T_cam, _ = joint_fit(fit, T_first, T_G_Q, fixed_G=True)
        check_agreement(T_first, T_cam, "T_H_C")
        for h, (A, B) in fit.items():    # free solve: did the tracker move on its bracket?
            G0, C0 = shah(list(A), list(B))
            _, free = joint_fit({h: (A, B)}, C0, {h: G0})
            d, angle = geom.pose_error(T_G_Q[h], free[h])
            differences[f"T_G_Q_free_{h}"] = {"mm": 1000 * d, "deg": float(np.degrees(angle))}
            if d > limits.HEAD_FREE_POS_M or np.degrees(angle) > limits.HEAD_FREE_ROT_DEG:
                red.append(f"{h}: tracker to cube solved on the head differs by {1000 * d:.1f} mm and "
                           f"{np.degrees(angle):.1f} deg from the stand: the tracker may have moved on its bracket")
    else:
        spread = {h: check_turning(B, rig.T_B_G_cad(h)[:3, :3], h) for h, (_, B) in fit.items()}
        start = {h: shah(list(A), list(B)) for h, (A, B) in fit.items()}
        T_first = geom.mean_pose([c for _, c in start.values()])
        T_cam, T_G_Q = joint_fit(fit, T_first, {h: g for h, (g, _) in start.items()})
        for h in fit:
            check_agreement(start[h][0], T_G_Q[h], f"T_G_Q {h}")
            check_agreement(start[h][1], T_cam, f"T_W_C ({h})")
        if len(fit) == 2:
            alone = {h: joint_fit({h: fit[h]}, start[h][1], {h: start[h][0]})[0] for h in fit}
            p = np.array([0, 0, limits.HANDS_APART_AT_M, 1.0])
            apart = float(np.linalg.norm((alone["right"] @ p - alone["left"] @ p)[:3]))
            differences["T_W_C_right_against_left_mm"] = 1000 * apart
            if apart > limits.HANDS_APART_M:
                red.append(f"right and left hand alone put the camera {1000 * apart:.1f} mm apart at "
                           f"{limits.HANDS_APART_AT_M} m")

    unsure = leave_one_out(fit, T_cam, T_G_Q, head)
    pos_limit, rot_limit = ((limits.UNCERT_HEAD_POS_M, limits.UNCERT_HEAD_ROT_DEG) if head else
                            (limits.UNCERT_STAND_POS_M, limits.UNCERT_STAND_ROT_DEG))
    for name, (m, rad) in unsure.items():
        values[name] = {"uncertainty_mm": 1000 * m, "uncertainty_deg": float(np.degrees(rad))}
        if m > pos_limit or np.degrees(rad) > rot_limit:
            raise Stop("uncertain", f"{name} is uncertain by {1000 * m:.1f} mm and {np.degrees(rad):.2f} deg. "
                                    "Record 30 poses, more spread and better held.")
    if not head:
        for h in fit:
            values[h].update(cad=check_cad(T_G_Q[h], rig.T_G_Q_cad(h), h), poses=count[h],
                             turn_spread_deg=spread[h])
    else:
        values["T_H_C"]["poses"] = total

    stations, station_red = stations_of([t.folder for t, *_ in takes], a.stations)
    red += station_red
    if not head and stations < limits.STATIONS_STAND_MIN:
        red.append(f"only {stations} stations: report only")
    test = stacked["test"]
    for h in test:
        if h not in fit:
            raise Stop("uncertain", f"the test takes use the {h} gripper but no fit take does. Add its fit take.")
    tested = [(n, g, e, h) for n, g, e, part, h in usable if part == "test"]
    verdict = judge_hands(test, list(fit), T_cam, T_G_Q, geom.inv(rig.T_B_Q), a.stage, stations, tested)
    if verdict["passed"] is False:
        red.append("test poses FAILED: " + "; ".join(verdict["why"]))

    recording = lambda part: [{"take": str(t.folder), "sha256": t.recording} for t, p, _, _ in takes if p == part]
    inputs = {"rig": wanted["rig"], "stereo": wanted["stereo"], "layout": wanted["layout"],
              "fit": recording("fit"), "test": recording("test"), "chain_sha256": sorted(chain),
              "files": {t.name: {f: sha256(t.folder / f) for f in
                                 ("cube.csv", "cube.json", "sync.json", "vive/vive.csv")}
                        for t, *_ in takes}}
    world = first.vive.world()
    if head:
        result.update(T_H_C=T_cam.tolist(),
                      stand_json={"path": str(stand_path.resolve()), "sha256": sha256(stand_path)})
    else:
        result.update(T_W_C=T_cam.tolist(), T_G_Q={h: T.tolist() for h, T in T_G_Q.items()},
                      board={"T_C_Board": geom.mean_pose([T for t, *_ in takes for T in board_poses(t)]).tolist()})
    result.update(world=world, stations=stations, values=values, differences=differences, test=verdict,
                  skipped=skipped, red_lines=list(dict.fromkeys(red)), inputs=inputs)
    write_text(out, json.dumps(result, indent=1) + "\n")
    return result


def show(result: dict) -> None:
    verdict = result["test"]
    words = {True: "passed", False: "FAILED", None: "report only"}
    for name, v in [("test poses", verdict), *((f"  {h} hand", v) for h, v in verdict["hands"].items())]:
        numbers = ""
        if "median_mm" in v:
            numbers = (f": typical {v['median_mm']:.2f} mm {v['median_deg']:.2f} deg, 9 of 10 below "
                       f"{v['p90_mm']:.2f} mm {v['p90_deg']:.2f} deg, worst {v['max_mm']:.2f} mm")
        print(f"{name} ({v['poses']}) {words[v['passed']]}{numbers}")
    for line in result["skipped"]:
        print(line)
    for line in result["red_lines"]:
        print(f"RED: {line}", file=sys.stderr)


def main(argv=None) -> int:
    def run():
        a = parse(argv)
        result = calibrate(a)
        show(result)
        print(f"written: {a.out}")
        return 1 if result["test"]["passed"] is False else 0
    return run_main(run)


if __name__ == "__main__":
    sys.exit(main())
