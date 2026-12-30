#!/usr/bin/env python
"""Pose of the two marker cubes in every picture of a head recording (SPEC 5.3).

Writes cube.csv and cube.json into --out. It never opens a Vive file, and it never writes into
the session folder.

Example:
  python read_cube.py --session REC-decrypted --rig rig.json \\
      --stereo calib/head_camera_SERIAL.json --layout cad --out takes/calib_right
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import multiprocessing
import os
import signal
import sys
import threading
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing, contextmanager
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from vb import board as vb_board
from vb import cube_pose, ego, geom, limits
from vb.rig import HANDS, load_rig, load_stereo
from vb.stop import Stop, run_main

CSV_COLUMNS = ("video_frame,t_us,hand,status,ids,n_markers,n_eyes,rms_px,x,y,z,qx,qy,qz,qw,"
               "sigma_mm,sigma_deg,alt_ratio")
WITH_POSE = ("ok", "one_marker", "high_error")

# Pictures given to check_stereo. A count for speed, not a limit: SPEC asks for 5 or more.
STEREO_PICTURES = 2 * limits.FEATURE_MIN_PICTURES - 1

# --board. SPEC 5.3 (the 30 pictures).
# SPEC? vb/limits.py has no names for these three; move them there.
BOARD_END_PICTURES = 30    # SPEC 5.3: mean over the first and the last 30 good pictures
BOARD_MIN_CORNERS = 6      # proposal: fewer corners of the board do not give a pose to average
BOARD_TAIL_PICTURES = 300  # speed only: where the last good pictures are looked for first


# ------------------------------------------------------------------ worker processes
# Numbers of this computer, not limits of the benchmark. Memory measured on the real
# recording of the old cubes (1920 x 1200 per eye).
MAX_WORKERS = 3          # measured on 1468 pictures, 12 threads: 1 worker 180 s, 3 workers 119 s, 5 workers 191 s
WORKER_MB = 200          # one worker, resident
MAIN_MB = 450            # this process with ffmpeg and the pictures that wait in the queue
KEEP_FREE_MB = 1024
BATCH = 2                # pictures sent to a worker at once
MATH_THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
_context = None          # in a worker: rig, stereo and so on, sent once


def available_mb():
    """Memory that can still be used, or None where the system does not say."""
    try:
        with open("/proc/meminfo") as f:
            return next(int(line.split()[1]) // 1024 for line in f if line.startswith("MemAvailable"))
    except (OSError, StopIteration):
        return None


def default_workers() -> int:
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    free = available_mb()
    if free is None:
        return 1
    return max(1, min(MAX_WORKERS, cores - 1, (free - KEEP_FREE_MB - MAIN_MB) // WORKER_MB))


def workers_argument(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return n


def add_workers_option(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--workers", type=workers_argument, metavar="N",
                    help=f"processes that read the pictures (default: up to {MAX_WORKERS}, as cores and free "
                         "memory allow; 1 = no extra process)")


def _start_worker(context) -> None:
    global _context
    _context = context
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C is for the main process, which ends us
    cv2.setNumThreads(1)
    parent = os.getppid()

    def watch():  # a killed main process must not leave workers waiting for ever
        while os.getppid() == parent:
            time.sleep(1.0)
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def _run_batch(func, batch: list) -> tuple:
    """(None, results) or ((code, text), None): a Stop cannot be sent back as it is."""
    try:
        return None, [None if pictures is None else func(_context, *pictures) for pictures in batch]
    except Stop as stop:
        return (stop.code, stop.text), None


@contextmanager
def _pool(context, workers: int):
    old = {name: os.environ.get(name) for name in MATH_THREADS}
    os.environ.update({name: "1" for name in MATH_THREADS})  # read by a worker when it starts
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                               initializer=_start_worker, initargs=(context,))
    try:
        yield pool
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        for name, value in old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def in_order(func, context, items, workers: int):
    """items: (key, pictures or None). Yields (key, func(context, *pictures) or None) in the same
    order. With more than one worker func runs in other processes; only a short queue of pictures
    is ever held. func must be a function at the top level of a module."""
    with closing(items):
        if workers <= 1:
            for key, pictures in items:
                yield key, None if pictures is None else func(context, *pictures)
            return
        with _pool(context, workers) as pool:
            waiting, keys, batch = deque(), [], []

            def send():
                waiting.append((list(keys), pool.submit(_run_batch, func, list(batch))))
                keys.clear()
                batch.clear()

            def receive():
                done, future = waiting.popleft()
                stop, results = future.result()
                if stop:
                    raise Stop(*stop)
                return zip(done, results)

            try:
                for key, pictures in items:
                    keys.append(key)
                    batch.append(pictures)
                    if len(batch) == BATCH:
                        send()
                    while len(waiting) > workers + 1:  # one batch each and two ready
                        yield from receive()
                if batch:
                    send()
                while waiting:
                    yield from receive()
            except BrokenProcessPool:
                sys.exit("a worker process died (out of memory?). Run again with --workers 1.")


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def entry(path, **more) -> dict:
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256(path), **more}


def write_json(path: Path, data: dict) -> None:
    """Whole file or nothing."""
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(part, path)


def red(text: str) -> str:
    return f"\033[31m{text}\033[0m" if sys.stderr.isatty() else f"RED: {text}"


def inside(path: Path, folder: Path) -> bool:
    path, folder = path.resolve(), folder.resolve()
    return path == folder or folder in path.parents


def open_session(session: str, stereo_path: str):
    """(EgoSession, Stereo). Refuses a calibration without a picture size (version 1)."""
    stereo = load_stereo(stereo_path)
    if stereo.size is None:
        raise Stop("size", f"{stereo_path} is version 1 and has no picture size. Calibrate this camera "
                           "with calib_camera.py and give head_camera_<serial>.json.")
    return ego.EgoSession(session, stereo), stereo


def timed_pictures(session) -> np.ndarray:
    """video_frame numbers of the main stretch that have a time."""
    return np.flatnonzero(np.isfinite(session.t_us))


def stereo_check(session, stereo) -> ego.StereoCheck:
    """check_stereo on pictures spread over the main stretch. Stops with calibration_misfit."""
    have = timed_pictures(session)
    if len(have) < limits.FEATURE_MIN_PICTURES:
        return ego.StereoCheck("not checked", None, 0, len(have))
    wanted = {int(v) for v in have[np.linspace(0, len(have) - 1, min(STEREO_PICTURES, len(have))).round().astype(int)]}
    left, right = [], []
    last = max(wanted)
    bar = tqdm(total=last + 1, desc="pictures for the lens check", unit="pic", mininterval=1.0)
    for v, _, a, b in session.frames(0, last + 1):
        bar.update(1)
        if v in wanted:
            left.append(a)
            right.append(b)
    bar.close()
    print("comparing the two eyes ...", file=sys.stderr, flush=True)
    try:
        return ego.check_stereo(stereo, left, right)
    finally:
        give_back_memory()


def give_back_memory() -> None:
    """The feature search of the lens check needs some 400 MB. glibc keeps them for the process
    after they are freed, and with ffmpeg beside it the run then goes above 700 MB."""
    try:
        ctypes.CDLL(None).malloc_trim(0)
    except (OSError, AttributeError):
        pass  # another C library (Windows, macOS): nothing to give back this way


# ------------------------------------------------------------------ the board on the table
class Board:
    """The ChArUco board taped to the table. Its frame is that of OpenCV's CharucoBoard."""

    def __init__(self, square_mm: float, marker_mm: float):
        board = vb_board.make_board(square_mm, marker_mm)  # the defaults are the A3 and A4 prints
        self.corners = board.getChessboardCorners().astype(float)
        self.detector = cv2.aruco.CharucoDetector(board)

    def detect(self, left, right) -> list:
        """For each eye {corner id: pixel}."""
        out = []
        for gray in (left, right):
            if gray is None:
                out.append({})
                continue
            got = vb_board.find_board_corners(self.detector, gray)  # never detectBoard alone
            out.append({} if got is None else {int(i): c for i, c in zip(*got)})
        return out

    def good(self, seen: list) -> bool:
        return max(len(seen[0]), len(seen[1])) >= BOARD_MIN_CORNERS

    def pose(self, stereo, seen: list, use: set):
        """T_C0_Board from the corners in `use`, or None."""
        views, starts = [], []
        eyes = ((seen[0], stereo.K0, stereo.D0, None), (seen[1], stereo.K1, stereo.D1, stereo.T_C1_C0))
        for found, K, D, T in eyes:
            ids = sorted(set(found) & use)
            if len(ids) < BOARD_MIN_CORNERS:
                continue
            obj, img = self.corners[ids], np.array([found[i] for i in ids])
            if np.linalg.matrix_rank(obj - obj.mean(0), tol=1e-6) < 2:
                continue  # all on one line
            views.append(cube_pose._View(K, D, T, obj, img))
            for T0 in cube_pose._sqpnp(obj, img, K, D):
                starts.append(T0 if T is None else geom.inv(T) @ T0)
        fits = [f for f in (cube_pose._refine(views, T0) for T0 in starts) if f]
        return min(fits, key=lambda f: f[0])[1] if fits else None


def board_result(board: Board, stereo, first: list, last: list):
    """first, last: detections of the good pictures at each end. None if no pose at an end."""
    if not first or not last:
        return None

    def seen_at(end):
        # SPEC? "seen at both ends": a corner counts for an end if half of its pictures show it
        ids = [set(a) | set(b) for a, b in end]
        return {i for i in set().union(*ids) if 2 * sum(i in s for s in ids) >= len(ids)}

    use = seen_at(first) & seen_at(last)
    out = {}
    for name, end in (("start", first), ("end", last)):
        poses = [T for T in (board.pose(stereo, seen, use) for seen in end) if T is not None]
        if not poses:
            return None
        out[name] = {"T_C_Board": geom.mean_pose(poses).tolist(), "corners": len(use),
                     "pictures": len(poses)}
    return out


def board_tail_again(session, board: Board, both: bool, a: int, b: int) -> list:
    """The last good pictures, searched in the whole main stretch (the board was covered at the end)."""
    last = deque(maxlen=BOARD_END_PICTURES)
    for v, t, left, right in tqdm(session.frames(a, b + 1), total=b - a + 1, desc="board at the end",
                                  unit="pic", mininterval=1.0):
        if t is None:
            continue
        seen = board.detect(left, right if both else None)
        if board.good(seen):
            last.append(seen)
    return list(last)


# ------------------------------------------------------------------ one run over the video
def read_picture(context, left, right) -> tuple:
    """The work on one picture, in this process or in a worker."""
    rig, stereo, eyes = context
    ids = set(rig.ids())
    found_l = cube_pose.find_markers(left, rig.dictionary, ids)
    found_r = cube_pose.find_markers(right, rig.dictionary, ids) if eyes == "both" else None
    solved = {hand: cube_pose.solve_cube(rig, stereo, hand, found_l, found_r) for hand in HANDS}
    return found_l, found_r, solved


def run(session, stereo, rig, eyes: str, board, workers: int = 1) -> dict:
    """Poses of both cubes in every picture, and what the checks after the run need."""
    rows, counts = [], {h: {} for h in HANDS}
    duplicates, depth, pairs, board_first = {}, {h: [] for h in HANDS}, [], []
    edges = {}  # ID -> how its edge correction went, over both eyes and all pictures
    depth_pictures, board_last = [], deque(maxlen=BOARD_END_PICTURES)
    posed = []  # (video_frame, {hand: T_C_Q}) for the overlay
    a, b = session.main_stretch or (0, -1)

    def pictures():  # decoding and the board stay in this process
        for v, t, left, right in session.frames():
            if t is None:
                yield (v, None), None
                continue
            if board is not None and a <= v <= b:
                need_first = len(board_first) < BOARD_END_PICTURES
                if need_first or v > b - BOARD_TAIL_PICTURES:
                    seen = board.detect(left, right if eyes == "both" else None)
                    if board.good(seen):
                        if need_first:
                            board_first.append(seen)
                        if v > b - BOARD_TAIL_PICTURES:
                            board_last.append(seen)
            yield (v, t), (left, right)

    bar = tqdm(total=session.pictures, desc="reading the cubes", unit="pic", mininterval=1.0)
    for (v, t), result in in_order(read_picture, (rig, stereo, eyes), pictures(), workers):
        bar.update(1)
        if t is None:
            for hand in HANDS:
                rows.append(csv_row(v, None, hand, None))
                counts[hand]["no_time"] = counts[hand].get("no_time", 0) + 1
            continue
        found_l, found_r, solved = result
        for i in found_l.duplicates | (found_r.duplicates if found_r else set()):
            duplicates[i] = duplicates.get(i, 0) + 1
        count_edges(edges, found_l)
        if found_r:
            count_edges(edges, found_r)
        ratios, pair, poses = [], None, {}
        for hand in HANDS:
            res = solved[hand]
            rows.append(csv_row(v, t, hand, res))
            counts[hand][res.status] = counts[hand].get(res.status, 0) + 1
            if res.depth_ratio is not None:
                depth[hand].append(res)
                ratios.append(res.depth_ratio)
            if pair is None and res.T_left is not None and res.T_right is not None:
                pair = (res.T_left, res.T_right)
            if res.T_C_Q is not None:
                poses[hand] = res.T_C_Q
        if ratios:  # one value for each picture
            depth_pictures.append(cube_pose.CubePose(hand="both", depth_ratio=float(np.mean(ratios))))
        if pair:
            pairs.append(pair)
        if poses:
            posed.append((v, poses))
    bar.close()
    board_pose = None
    if board is not None:
        last = list(board_last)
        if len(last) < BOARD_END_PICTURES and session.main_stretch:
            last = board_tail_again(session, board, eyes == "both", a, b)
        board_pose = board_result(board, stereo, board_first, last)
    return {"rows": rows, "counts": counts, "duplicates": duplicates, "depth": depth,
            "depth_pictures": depth_pictures, "pairs": pairs, "edges": edges, "board": board_pose, "posed": posed}


def count_edges(edges: dict, found) -> None:
    for i, how in found.how.items():
        e = edges.setdefault(i, {"own": 0, "median": 0, "none": 0, "px": [], "percent": []})
        e[how] += 1
        if how == "own":  # the other two are not measurements
            e["px"].append(found.shift_px[i])
            e["percent"].append(found.shift_percent[i])


def edge_report(edges: dict) -> dict:
    """SPEC 3.6: for each ID the median measured shift, and how often it was not measured."""
    return {str(i): {"own": e["own"], "median": e["median"], "none": e["none"],
                     "shift_px": float(np.median(e["px"])) if e["px"] else None,
                     "shift_percent": float(np.median(e["percent"])) if e["percent"] else None}
            for i, e in sorted(edges.items())}


def csv_row(v: int, t, hand: str, res) -> str:
    """One line of cube.csv. res None = no time."""
    if res is None:
        return ",".join([str(v), "", hand, "no_time", "", "0", "0"] + [""] * 11)
    out = [str(v), f"{t:.3f}", hand, res.status, ";".join(map(str, res.ids)),
           str(res.n_markers), str(int(res.n_eyes))]
    if res.status in WITH_POSE:
        out.append(f"{res.rms_px:.4f}")
        out += [f"{x:.10f}" for x in (*res.T_C_Q[:3, 3], *geom.quat_from_R(res.T_C_Q[:3, :3]))]
        out += [f"{res.sigma_mm:.4f}", f"{res.sigma_deg:.4f}"]
    else:
        out += [""] * 10
    out.append(f"{res.alt_ratio:.3f}" if np.isfinite(res.alt_ratio) else "")
    return ",".join(out)


# ------------------------------------------------------------------ checks after the run
def checks_after(result: dict, eyes: str) -> tuple:
    """(dict for the json, first Stop or None). All checks run, so that all numbers are known."""
    stops = []
    many = {i: n for i, n in sorted(result["duplicates"].items()) if n > limits.DUPLICATE_MAX_PICTURES}
    if many:
        text = ", ".join(f"ID {i} in {n} pictures" for i, n in many.items())
        stops.append(Stop("duplicate_id", f"the same marker is seen twice in one picture ({text}). Take the "
                                          "second sticker with this ID out of the view and record again."))
    report = {"duplicates": {str(i): n for i, n in sorted(result["duplicates"].items())}}

    order = ego.EyeOrder("not checked", None, 0)
    if eyes == "both":
        try:
            order = ego.check_eye_order([p[0] for p in result["pairs"]], [p[1] for p in result["pairs"]])
        except Stop as stop:
            stops.append(stop)
            order = ego.EyeOrder(stop.code, None, len(result["pairs"]))
    report.update(eye_order=order.status, eye_order_x_mm=order.x_mm, eye_order_pictures=order.pictures)

    # SPEC? 3.4 says "all pictures". All together (one value for each picture) and also each hand
    # alone, because a wrong marker size sits on one gripper only and half would hide in the median
    distance = {}
    for name, poses in [("all", result["depth_pictures"])] + [(h, result["depth"][h]) for h in HANDS]:
        try:
            distance[name] = vars(ego.check_distance(poses)).copy()
        except Stop as stop:
            stops.append(stop)
            values = [p.depth_ratio for p in poses]
            distance[name] = {"status": stop.code, "value": float(np.median(values)),
                              "pictures": len(values), "red": True, "line": stop.text}
    main = dict(distance["all"])
    worse = [distance[h] for h in HANDS if distance[h]["status"] in ("red", "distance_mismatch")]
    if main["status"] in ("ok", "not checked") and worse:
        main = dict(worse[0])
    main["by_hand"] = {h: distance[h] for h in HANDS}
    report["distance"] = main
    return report, (stops[0] if stops else None)


# ------------------------------------------------------------------ overlay
def _outline(points: np.ndarray, n: int = 12) -> np.ndarray:
    """Closed polygon with more points on each edge, so that the lens bend shows."""
    out = []
    for i in range(len(points)):
        a, b = points[i], points[(i + 1) % len(points)]
        out += [a + (b - a) * k / n for k in range(n + 1)]
    return np.array(out)


def cube_lines(rig, hand: str) -> list:
    """Polygons in the cube frame: the 44 mm pad of each marker and the cube they sit on."""
    lines = []
    faces = [rig.T_Q_M(hand, i) for i in rig.ids(hand)]
    half = float(np.median([abs(T[:3, 2] @ T[:3, 3]) for T in faces]))
    for i, T in zip(rig.ids(hand), faces):
        lines.append(_outline(cube_pose.marker_corners(rig.side_m(i) * 44 / 38) @ T[:3, :3].T + T[:3, 3]))
    for axis in range(3):
        for sign in (-1, 1):
            square = np.zeros((4, 3))
            square[:, axis] = sign * half
            square[:, [k for k in range(3) if k != axis]] = half * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
            lines.append(_outline(square))
    return lines


def write_overlay(folder: Path, session, stereo, rig, posed: list, n: int) -> list:
    """n pictures with the cube edges drawn from the pose, left and right eye side by side."""
    if not posed or n <= 0:
        return []
    pick = np.linspace(0, len(posed) - 1, min(n, len(posed))).round().astype(int)
    wanted = {posed[i][0]: posed[i][1] for i in pick}
    folder.mkdir(exist_ok=True)
    lines = {h: cube_lines(rig, h) for h in HANDS}
    eyes = ((stereo.K0, stereo.D0, np.eye(4)), (stereo.K1, stereo.D1, stereo.T_C1_C0))
    colour = {"right": (0, 255, 0), "left": (0, 200, 255)}
    out = []
    last = max(wanted)
    for v, _, left, right in tqdm(session.frames(0, last + 1), total=last + 1, desc="overlay", unit="pic",
                                  mininterval=1.0):
        if v not in wanted:
            continue
        halves = []
        for gray, (K, D, T) in zip((left, right), eyes):
            img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            for hand, T_C_Q in wanted[v].items():
                pose = T @ T_C_Q
                for line in lines[hand]:
                    p = line @ pose[:3, :3].T + pose[:3, 3]
                    # behind the lens or far outside its view, the lens model is meaningless
                    if (p[:, 2] <= 0.05).any() or (np.abs(p[:, :2] / p[:, 2:]) > 2.0).any():
                        continue
                    px = cv2.projectPoints(p, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
                    cv2.polylines(img, [px.round().astype(np.int32)], False, colour[hand], 2, cv2.LINE_AA)
            halves.append(img)
        path = folder / f"picture_{v:06d}.jpg"
        cv2.imwrite(str(path), np.hstack(halves))
        out.append(path)
    return out


# ------------------------------------------------------------------ --find-only
def find_picture(context, left, right) -> tuple:
    """(IDs in the left eye, in the right eye, seen twice in one eye)"""
    dictionary, both = context
    eyes = [cube_pose.find_markers(left, dictionary),
            cube_pose.find_markers(right, dictionary) if both else cube_pose.Found()]
    l, r = [set(f.raw) | f.duplicates for f in eyes]
    return l, r, eyes[0].duplicates | eyes[1].duplicates


def find_only(args, rig) -> None:
    """Which IDs are seen, how often, in which eye. No poses, no calibration needed."""
    session_dir, out = Path(args.session), Path(args.out)
    result = out / "find.json"
    if result.exists() and not args.force:
        raise Stop("exists", f"{result} exists already. Give another --out, or add --force.")
    # any calibration with a picture size will do here: the pictures are only cut into two halves
    stereo_path = args.stereo or session_dir / "stereo_calibration.bin"
    if not args.stereo and not Path(stereo_path).is_file():
        if list(session_dir.glob("*.srx")):
            raise Stop("encrypted", f"{session_dir} has only encrypted .srx files. "
                                    "Decrypt it with the kit and give the -decrypted folder.")
    session, _ = open_session(args.session, str(stereo_path))
    seen = {}
    bar = tqdm(total=session.pictures, desc="finding markers", unit="pic", mininterval=1.0)
    workers = args.workers or default_workers()
    pictures = ((v, (left, right)) for v, _, left, right in session.frames())
    for _, (l, r, twice) in in_order(find_picture, (rig.dictionary, args.eyes == "both"), pictures, workers):
        bar.update(1)
        for i in l | r:
            c = seen.setdefault(i, {"pictures": 0, "left": 0, "right": 0, "both": 0, "double": 0})
            c["pictures"] += 1
            c["left"] += i in l
            c["right"] += i in r
            c["both"] += i in l and i in r
            c["double"] += i in twice
    bar.close()
    for i, c in seen.items():
        c["what"] = rig.hand_of(i) or ("ignored" if i in rig.ignore_ids else "unknown")
    print(f"{session.pictures} pictures. Pictures in which each ID was seen:")
    print(f"{'ID':>4} {'what':8} {'pictures':>8} {'left':>6} {'right':>6} {'both':>6} {'double':>6}")
    for i, c in sorted(seen.items()):
        print(f"{i:4d} {c['what']:8} {c['pictures']:8d} {c['left']:6d} {c['right']:6d} "
              f"{c['both']:6d} {c['double']:6d}")
    unknown = sorted(i for i, c in seen.items() if c["what"] == "unknown")
    double = sorted(i for i, c in seen.items() if c["double"])
    print(f"unknown IDs: {unknown or 'none'}; IDs seen twice in one eye: {double or 'none'}")
    out.mkdir(parents=True, exist_ok=True)
    write_json(result, {"session": str(session_dir.resolve()), "pictures": session.pictures,
                        "eyes": args.eyes, "ids": {str(i): c for i, c in sorted(seen.items())}})


# ------------------------------------------------------------------ main
def parse(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Pose of the marker cubes in every picture of a head recording. Example: "
                    "python read_cube.py --session REC-decrypted --rig rig.json "
                    "--stereo calib/head_camera_SERIAL.json --layout cad --out takes/calib_right")
    ap.add_argument("--session", required=True, help="decrypted session folder")
    ap.add_argument("--rig", required=True)
    ap.add_argument("--out", required=True, help="the take folder")
    ap.add_argument("--stereo", help="head_camera_<serial>.json or stereo_calibration.bin")
    ap.add_argument("--layout", nargs="+", help="calib/cube_*.json files, or cad")
    ap.add_argument("--eyes", choices=("both", "left"), default="both")
    ap.add_argument("--board", choices=("A3", "A4"), help="also the pose of the board on the table")
    ap.add_argument("--square-mm", type=float)
    ap.add_argument("--marker-mm", type=float)
    ap.add_argument("--overlay", type=int, default=0, metavar="N", help="N pictures with the cube drawn")
    ap.add_argument("--find-only", action="store_true", help="only markers and IDs, no poses")
    add_workers_option(ap)
    ap.add_argument("--force", action="store_true", help="overwrite earlier results")
    args = ap.parse_args(argv)
    if not args.find_only and not (args.stereo and args.layout):
        ap.error("--stereo and --layout are needed (only --find-only works without them)")
    if args.layout and "cad" in args.layout and len(args.layout) > 1:
        ap.error("--layout takes either cad or files")
    if args.board and not (args.square_mm and args.marker_mm
                           and 0 < args.marker_mm < args.square_mm):
        ap.error("--board needs the measured --square-mm and --marker-mm (marker smaller than square)")
    if inside(Path(args.out), Path(args.session)):
        ap.error("--out must not be inside the session folder: the recording is never written to")
    return args


def main(argv=None) -> None:
    args = parse(argv)
    cv2.setNumThreads(4)  # SPEC 0.8
    rig = load_rig(args.rig)
    if args.find_only:
        return find_only(args, rig)
    out = Path(args.out)
    csv_path, json_path, failed = out / "cube.csv", out / "cube.json", out / "cube_failed.json"
    overlay = out / "overlay"
    old = [p for p in (csv_path, json_path, failed) if p.exists()]
    if args.overlay and overlay.is_dir() and any(overlay.iterdir()):
        old.append(overlay)
    if old and not args.force:
        raise Stop("exists", f"{old[0]} exists already. Give another --out, or add --force.")

    layout = {h: "cad" for h in HANDS}
    for path in args.layout:
        if path == "cad":
            continue
        rig.use_layout(path)  # checks the file
        hand = json.loads(Path(path).read_text())["hand"]
        if layout[hand] != "cad":
            raise Stop("rig_field", f"--layout has two files for the {hand} gripper. Give one.")
        layout[hand] = entry(path)

    session, stereo = open_session(args.session, args.stereo)
    passed = None
    if Path(args.stereo).suffix == ".json":
        passed = json.loads(Path(args.stereo).read_text()).get("passed")
    print("checking the lens calibration against the pictures", file=sys.stderr, flush=True)
    miss = stereo_check(session, stereo)
    board = Board(args.square_mm, args.marker_mm) if args.board else None
    workers = args.workers or default_workers()  # after the lens check has given its memory back
    print(f"reading with {workers} worker(s)", file=sys.stderr, flush=True)
    result = run(session, stereo, rig, args.eyes, board, workers)
    report, stop = checks_after(result, args.eyes)

    out.mkdir(parents=True, exist_ok=True)
    folder = Path(args.session).resolve()
    info = {
        "inputs": {"session": str(folder),
                   "video": entry(folder / "video.h265"),
                   "timing": entry(folder / ego.TIMING),
                   "rig": entry(args.rig),
                   "stereo": entry(args.stereo, source=stereo.source, serial=stereo.serial, passed=passed),
                   "layout": layout},
        "ego": session.summary(),
        "eyes": args.eyes,
        "epipolar_miss_px": miss.median_px,
        "epipolar_status": miss.status,
        "epipolar_matches": miss.matches,
        "layout_source": ("cad" if all(v == "cad" for v in layout.values()) else
                          "layout" if all(v != "cad" for v in layout.values()) else "mixed"),
        "size_measured": {h: rig.size_measured(h) for h in HANDS},
        "counts": result["counts"],
        "edge_shift": edge_report(result["edges"]),
        **report,
        "board": result["board"],
    }
    if stop is not None:
        for path in (csv_path, json_path):  # also the results of an earlier run (--force)
            path.unlink(missing_ok=True)
        write_json(failed, {"code": stop.code, "text": stop.text, **info})
        print(f"numbers of the failed run: {failed}", file=sys.stderr)
        raise stop

    if args.overlay:
        for p in overlay.glob("picture_*.jpg") if overlay.is_dir() else []:
            p.unlink()
        write_overlay(overlay, session, stereo, rig, result["posed"], args.overlay)
    part = csv_path.with_name("cube.csv.part")
    part.write_text("\n".join([CSV_COLUMNS] + result["rows"]) + "\n")
    os.replace(part, csv_path)
    write_json(json_path, info)
    failed.unlink(missing_ok=True)
    say(info, args)
    print(f"written: {csv_path} and {json_path}")


def say(info: dict, args) -> None:
    """The short summary for the person at the rig."""
    for hand, counts in info["counts"].items():
        print(f"{hand}: " + ", ".join(f"{k} {n}" for k, n in sorted(counts.items())))
    miss = info["epipolar_miss_px"]
    print(f"lens check: {info['epipolar_status']}" + (f", {miss:.2f} px" if miss is not None else ""))
    print(f"eye order: {info['eye_order']}")
    distance = info["distance"]
    print(red(distance["line"]) if distance["red"] else distance["line"], file=sys.stderr)
    for hand, kind in info["size_measured"].items():
        if not kind:
            print(red(f"{hand}: marker size not measured"), file=sys.stderr)
    if args.board and info["board"] is None:
        print(red("board not found at the start and the end: this take has no board pose"), file=sys.stderr)


if __name__ == "__main__":
    sys.exit(run_main(main))
