"""Our own calibration of the head camera from two recordings of the ChArUco board. SPEC 5.2.

The first recording (--fit) makes the calibration, the second (--test) only judges it: its first
half chooses between 5 and 8 lens numbers, its second half gives the reported numbers, and a
second calibration from the whole of it must give the same lens.

Example:
  python calib_camera.py --board A4 --square-mm 30.0 --marker-mm 22.0 --check-mm 180.0 \\
    --fit <first session>-decrypted --test <second session>-decrypted --out calib

Writes <out>/head_camera_<serial>.json and <out>/board.json. Exit code: 0 passed, 1 the board
error is above the limit (then only <out>/head_camera_<serial>_FAILED.json is written, to look
at), 2 stopped.
"""
import argparse
import datetime
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, NamedTuple, Optional

import cv2
import numpy as np
from scipy.optimize import least_squares
from tqdm import tqdm

from vb import ego, geom, limits
from vb.board import find_board_corners, make_board
from vb.rig import Stereo, load_stereo
from vb.stop import Stop, run_main

# Not limits of a result but of the picture search; not in vb/limits.py yet.
SAMPLE_EVERY = 3      # every 3rd picture is looked at: a stop of 1 s still gives 10 looks
MIN_CORNERS = 8       # an eye with fewer board corners in a picture is not used
TRACKED_SHARE = 0.9   # stillness: share of the corners that must be found in the picture before
MODEL_TEST_MIN = 5    # pictures the first half needs before it may choose the model
ITERATIONS = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-10)   # undoing the distortion

CELLS_X, CELLS_Y = 4, 3          # SPEC 5.2: 4 x 3 cells
EYE_NAMES = ("left", "right")


class Board(NamedTuple):
    name: str
    squares_x: int
    squares_y: int
    square_mm: float
    marker_mm: float
    dictionary: str
    legacy: bool


@dataclass
class View:
    """The board in one still picture. eyes[0] left, eyes[1] right: (ids, pixels (n, 2)) or None."""
    picture: int
    eyes: list
    sharp: float = 0.0
    R: Optional[np.ndarray] = None        # board rotation seen from cam0, only to tell places apart


# ------------------------------------------------------------------ board and pictures
def board_of(spec: Board) -> "cv2.aruco.CharucoBoard":
    return make_board(spec.square_mm, spec.marker_mm, spec.squares_x, spec.squares_y, spec.dictionary,
                      spec.legacy)


def corner_points(board) -> np.ndarray:
    return np.array(board.getChessboardCorners(), np.float64).reshape(-1, 3)


def usable(ids: np.ndarray, squares_x: int) -> bool:
    """Enough corners, not all in one row or column: else no board pose."""
    cols, rows = ids % (squares_x - 1), ids // (squares_x - 1)
    return len(ids) >= MIN_CORNERS and len(set(cols)) > 1 and len(set(rows)) > 1


def find_corners(detector, gray: np.ndarray, squares_x: int) -> Optional[tuple]:
    found = find_board_corners(detector, gray)
    return found if found is not None and usable(found[0], squares_x) else None


def motion_px(now: np.ndarray, before: np.ndarray, points: np.ndarray) -> float:
    """Mean move of the corners since the picture before, by optical flow; inf if lost."""
    p = points.astype(np.float32).reshape(-1, 1, 2)
    q, status, _ = cv2.calcOpticalFlowPyrLK(now, before, p, None, winSize=(21, 21), maxLevel=3)
    ok = status.ravel() == 1
    if ok.mean() < TRACKED_SHARE:
        return float("inf")
    return float(np.linalg.norm((q - p).reshape(-1, 2)[ok], axis=1).mean())


def sharpness(gray: np.ndarray, points: np.ndarray) -> float:
    x0, y0 = np.maximum(points.min(0).astype(int), 0)
    x1, y1 = points.max(0).astype(int) + 1
    return float(cv2.Laplacian(gray[y0:y1, x0:x1], cv2.CV_64F).var())


def board_rotation(view: View, objp: np.ndarray, stereo: Stereo) -> Optional[np.ndarray]:
    """Rough rotation of the board in cam0, with the factory lens; only to tell places apart."""
    for eye, (K, D) in enumerate(((stereo.K0, stereo.D0), (stereo.K1, stereo.D1))):
        if view.eyes[eye] is None:
            continue
        ids, px = view.eyes[eye]
        ok, rvec, _ = cv2.solvePnP(objp[ids], px, K, D)
        if ok:
            R = cv2.Rodrigues(rvec)[0]
            return R if eye == 0 else stereo.T_C1_C0[:3, :3].T @ R
    return None


def read_clip(session: ego.EgoSession, board, spec: Board, label: str) -> List[View]:
    """All still pictures of the main stretch that show the board. Reads the whole video, so the
    picture count is checked too."""
    detector = cv2.aruco.CharucoDetector(board)
    objp = corner_points(board)
    views, before = [], None
    bar = tqdm(session.frames(), total=session.pictures, desc=label, unit="pic", file=sys.stderr)
    for v, t_us, left, right in bar:
        pair = (left, right)
        # SPEC? 3.4 "only pictures of the main stretch are used": kept here too, though stillness needs no time
        if v % SAMPLE_EVERY == SAMPLE_EVERY - 1 and before is not None and t_us is not None:
            view = View(int(v), [None, None])
            moved, sharp = False, []
            for eye in (0, 1):
                found = find_corners(detector, pair[eye], spec.squares_x)
                if found is None:
                    continue
                if motion_px(pair[eye], before[eye], found[1]) >= limits.CALIB_STILL_PX:
                    moved = True
                    break
                view.eyes[eye] = found
                sharp.append(sharpness(pair[eye], found[1]))
            if not moved and sharp:
                view.sharp = float(np.mean(sharp))
                view.R = board_rotation(view, objp, session.stereo)
                views.append(view)
        before = pair
    return views


# ------------------------------------------------------------------ places, choice, coverage
def same_place(a: View, b: View) -> bool:
    """SPEC 5.2: a new place = corners moved 30 px on average or board turned 5 degrees."""
    for eye in (0, 1):
        if a.eyes[eye] is None or b.eyes[eye] is None:
            continue
        _, ia, ib = np.intersect1d(a.eyes[eye][0], b.eyes[eye][0], return_indices=True)
        if not len(ia):
            return False
        move = np.linalg.norm(a.eyes[eye][1][ia] - b.eyes[eye][1][ib], axis=1).mean()
        if move >= limits.CALIB_PLACE_MOVE_PX:
            return False
        if a.R is not None and b.R is not None:
            turn = np.degrees(np.linalg.norm(geom.log_so3(a.R.T @ b.R)))
            return bool(turn < limits.CALIB_PLACE_TURN_DEG)
        return True
    return False    # no eye in common: seen in different parts of the picture


def places(views: List[View]) -> List[View]:
    """One picture for each board place: the sharpest one."""
    kept: List[View] = []
    for view in sorted(views, key=lambda v: (-v.sharp, v.picture)):
        if not any(same_place(view, other) for other in kept):
            kept.append(view)
    return sorted(kept, key=lambda v: v.picture)


def cell_of(px: np.ndarray, size: tuple) -> np.ndarray:
    """Cell number 0..11 (row by row) of each pixel."""
    cx = np.clip((px[:, 0] * CELLS_X / size[0]).astype(int), 0, CELLS_X - 1)
    cy = np.clip((px[:, 1] * CELLS_Y / size[1]).astype(int), 0, CELLS_Y - 1)
    return cy * CELLS_X + cx


def cell_counts(views: List[View], size: tuple) -> tuple:
    """(corners, pictures) per eye and cell, both (2, 12)."""
    corners, pictures = np.zeros((2, 12), int), np.zeros((2, 12), int)
    for view in views:
        for eye in (0, 1):
            if view.eyes[eye] is None:
                continue
            n = np.bincount(cell_of(view.eyes[eye][1], size), minlength=12)
            corners[eye] += n
            pictures[eye] += n > 0
    return corners, pictures


def choose(views: List[View], size: tuple, most: int) -> List[View]:
    """At most `most` pictures, spread over the image: first fill the cells that lack corners,
    then take pictures with both eyes, the one farthest from all chosen ones first."""
    if len(views) <= most:
        return list(views)
    counts = [[None if v.eyes[e] is None else np.bincount(cell_of(v.eyes[e][1], size), minlength=12)
               for e in (0, 1)] for v in views]
    centre = [np.mean(np.vstack([x[1] for x in v.eyes if x is not None]), axis=0) for v in views]
    have_c, have_p = np.zeros((2, 12)), np.zeros((2, 12))
    centre = np.array(centre)
    nearest = np.full(len(views), np.inf)          # distance to the closest chosen picture
    left, chosen = list(range(len(views))), []
    while len(chosen) < most:
        short_c = np.maximum(limits.CALIB_CELL_CORNERS - have_c, 0)
        short_p = have_p < limits.CALIB_CELL_PICTURES

        def score(i):
            gain = 0.0
            for e in (0, 1):
                if counts[i][e] is not None:
                    gain += np.minimum(counts[i][e], short_c[e]).sum()
                    gain += limits.CALIB_CELL_CORNERS * np.count_nonzero((counts[i][e] > 0) & short_p[e])
            # both eyes first: each eye's fit needs its own 50 places
            return gain, sum(x is not None for x in views[i].eyes), nearest[i] if chosen else 0.0
        best = max(left, key=score)
        left.remove(best)
        chosen.append(best)
        nearest = np.minimum(nearest, np.hypot(*(centre - centre[best]).T))
        for e in (0, 1):
            if counts[best][e] is not None:
                have_c[e] += counts[best][e]
                have_p[e] += counts[best][e] > 0
    return [views[i] for i in sorted(chosen)]


def coverage_map(corners: np.ndarray, pictures: np.ndarray) -> str:
    """Small map, one block per eye: corners/pictures in each cell, ! = not filled."""
    out = []
    for eye in (0, 1):
        out.append(f"  {EYE_NAMES[eye]} eye (corners/pictures, ! = empty):")
        for row in range(CELLS_Y):
            cells = []
            for col in range(CELLS_X):
                k = row * CELLS_X + col
                full = (corners[eye, k] >= limits.CALIB_CELL_CORNERS
                        and pictures[eye, k] >= limits.CALIB_CELL_PICTURES)
                cells.append(f"{corners[eye, k]:4d}/{pictures[eye, k]:<3d}{' ' if full else '!'}")
            out.append("    " + " | ".join(cells))
    return "\n".join(out)


def check_coverage(views: List[View], size: tuple, what: str) -> None:
    corners, pictures = cell_counts(views, size)
    full = (corners >= limits.CALIB_CELL_CORNERS) & (pictures >= limits.CALIB_CELL_PICTURES)
    four = [0, CELLS_X - 1, (CELLS_Y - 1) * CELLS_X, CELLS_Y * CELLS_X - 1]
    if all(full[e, four].all() and full[e].sum() >= limits.CALIB_CELLS_FILLED for e in (0, 1)):
        return
    raise Stop("coverage", f"{what}: the board did not reach all parts of the picture. Record again and "
                           "go to the cells marked ! (top row of the map = top of the picture).\n"
                           + coverage_map(corners, pictures))


def check_places(views: List[View], what: str) -> None:
    for eye in (0, 1):
        n = sum(v.eyes[eye] is not None for v in views)
        if n < limits.CALIB_MIN_PLACES:
            raise Stop("coverage", f"{what}: the {EYE_NAMES[eye]} eye saw the board still at only {n} "
                                   f"different places, {limits.CALIB_MIN_PLACES} needed. Record again with "
                                   "more stops of 1 s, each at a new place or angle.")


# ------------------------------------------------------------------ fit and judge
class Lens(NamedTuple):
    K: np.ndarray
    D: np.ndarray
    std: np.ndarray      # standard deviations: fx, fy, cx, cy, then the distortion numbers
    rms_px: float


class Calib(NamedTuple):
    lens: tuple          # (Lens left, Lens right)
    T_C1_C0: np.ndarray


def fit_lens(views: List[View], eye: int, objp: np.ndarray, size: tuple, numbers: int,
             start_K: np.ndarray) -> Lens:
    """The search starts at the factory focal length and centre with no distortion. Without a
    start OpenCV ended at a wrong lens on wide-angle test data (focal length 1145 instead of 652)."""
    # SPEC? 5.2 names no start values
    obj, img = [], []
    for view in views:
        if view.eyes[eye] is not None:
            ids, px = view.eyes[eye]
            obj.append(objp[ids].astype(np.float32))
            img.append(px.astype(np.float32))
    flags = cv2.CALIB_USE_INTRINSIC_GUESS | (cv2.CALIB_RATIONAL_MODEL if numbers == 8 else 0)
    out = cv2.calibrateCameraExtended(obj, img, size, start_K.copy(), np.zeros(numbers), flags=flags)
    rms, K, D, std = out[0], out[1], out[2], out[5]
    return Lens(K, D.ravel()[:numbers].copy(), std.ravel()[:4 + numbers].copy(), float(rms))


def fit_stereo(views: List[View], objp: np.ndarray, size: tuple, numbers: int, factory: Stereo) -> Calib:
    """Each eye alone, then the pose between them with the lenses held fixed."""
    lens = tuple(fit_lens(views, eye, objp, size, numbers, K) for eye, K in enumerate((factory.K0, factory.K1)))
    obj, a, b = [], [], []
    for view in views:
        if view.eyes[0] is None or view.eyes[1] is None:
            continue
        common, i0, i1 = np.intersect1d(view.eyes[0][0], view.eyes[1][0], return_indices=True)
        if len(common) < MIN_CORNERS:
            continue
        obj.append(objp[common].astype(np.float32))
        a.append(view.eyes[0][1][i0].astype(np.float32))
        b.append(view.eyes[1][1][i1].astype(np.float32))
    if len(obj) < MODEL_TEST_MIN:
        raise Stop("coverage", f"only {len(obj)} pictures show the board in both eyes. Record again and "
                               "keep the whole board in both halves of the picture.")
    # without the rational flag stereoCalibrate silently leaves out k4 to k6
    flags = cv2.CALIB_FIX_INTRINSIC | (cv2.CALIB_RATIONAL_MODEL if numbers == 8 else 0)
    out = cv2.stereoCalibrate(obj, a, b, lens[0].K, lens[0].D, lens[1].K, lens[1].D, size, flags=flags,
                              criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-7))
    return Calib(lens, geom.make(out[5], np.asarray(out[6]).ravel()))


def pose_errors(view: View, objp: np.ndarray, stereo: Stereo) -> list:
    """Solve only the board pose, both eyes together. Per eye the error vectors (n, 2) in pixels
    (projected - found), or None. The lenses and the pose between the eyes stay fixed."""
    cams = ((stereo.K0, stereo.D0, np.eye(4)), (stereo.K1, stereo.D1, stereo.T_C1_C0))
    seen = [e for e in (0, 1) if view.eyes[e] is not None]
    first = max(seen, key=lambda e: len(view.eyes[e][0]))
    K, D, T = cams[first]
    ids, px = view.eyes[first]
    _, rvec, tvec = cv2.solvePnP(objp[ids], px, K, D)
    start = geom.inv(T) @ geom.make(cv2.Rodrigues(rvec)[0], tvec.ravel())

    def errors(x):
        R, t = cv2.Rodrigues(x[:3])[0], x[3:]
        out = []
        for e in seen:
            K, D, T = cams[e]
            X = (objp[view.eyes[e][0]] @ R.T + t) @ T[:3, :3].T + T[:3, 3]
            p = cv2.projectPoints(X, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
            out.append(p - view.eyes[e][1])
        return out

    x0 = np.r_[cv2.Rodrigues(start[:3, :3])[0].ravel(), start[:3, 3]]
    x = least_squares(lambda x: np.concatenate(errors(x)).ravel(), x0, method="lm").x
    result = [None, None]
    for e, err in zip(seen, errors(x)):
        result[e] = err
    return result


def judge(views: List[View], objp: np.ndarray, stereo: Stereo, size: tuple) -> dict:
    """RMS over all corners (distance per corner, as OpenCV counts it) and the mean error vector
    of each eye in each of the 12 cells. Only cells with CALIB_CELL_CORNERS corners or more are
    judged (worst_cell_px): with a few corners the noise alone can pass the limit."""
    squares, total = 0.0, 0      # SPEC? "RMS over all corners": distance per corner, not per coordinate (stricter)
    sums, counts = np.zeros((2, 12, 2)), np.zeros((2, 12), int)
    for view in views:
        for eye, err in enumerate(pose_errors(view, objp, stereo)):
            if err is None:
                continue
            squares += float((err ** 2).sum())
            total += len(err)
            cells = cell_of(view.eyes[eye][1], size)
            np.add.at(sums[eye], cells, err)
            np.add.at(counts[eye], cells, 1)
    # SPEC? "each of the 12 cells": each eye on its own (stricter than both eyes together)
    mean = np.linalg.norm(sums, axis=2) / np.maximum(counts, 1)
    judged = counts >= limits.CALIB_CELL_CORNERS
    return {"rms_px": float(np.sqrt(squares / total)), "corners": total, "pictures": len(views),
            "cell_mean_px": [[float(m) if n else None for m, n in zip(mean[e], counts[e])] for e in (0, 1)],
            "cell_corners": counts.tolist(),
            "worst_cell_px": float(mean[judged].max()) if judged.any() else None}


def passes(numbers: dict) -> bool:
    worst = numbers["worst_cell_px"]
    return numbers["rms_px"] < limits.BOARD_RMS_PX and worst is not None and worst < limits.BOARD_CELL_PX


def lengths(views: List[View], stereo: Stereo, squares_x: int) -> np.ndarray:
    """Triangulated distance, metres, between the outermost corners along x, every row of
    corners and every picture where both eyes see both ends."""
    out = []
    per_row = squares_x - 1
    P0 = np.eye(4)[:3]
    P1 = stereo.T_C1_C0[:3]
    for view in views:
        if view.eyes[0] is None or view.eyes[1] is None:
            continue
        maps = [dict(zip(ids.tolist(), px)) for ids, px in view.eyes]
        for first in sorted(maps[0]):
            ends = (first, first + per_row - 1)
            if first % per_row or not all(i in m for i in ends for m in maps):
                continue
            rays = []
            for eye, (K, D) in enumerate(((stereo.K0, stereo.D0), (stereo.K1, stereo.D1))):
                p = np.array([maps[eye][i] for i in ends], float).reshape(-1, 1, 2)
                # the default 5 steps are wrong by some pixels far from the centre
                rays.append(cv2.undistortPointsIter(p, K, D, None, None, ITERATIONS).reshape(-1, 2).T)
            X = cv2.triangulatePoints(P0, P1, rays[0], rays[1])
            X = (X[:3] / X[3]).T
            out.append(float(np.linalg.norm(X[0] - X[1])))
    return np.array(out)


def eye_poses(views: List[View], objp: np.ndarray, stereo: Stereo) -> tuple:
    """Board pose seen by each eye alone, for ego.check_eye_order."""
    out = ([], [])
    for view in views:
        for eye, (K, D) in enumerate(((stereo.K0, stereo.D0), (stereo.K1, stereo.D1))):
            pose = None
            if view.eyes[eye] is not None:
                ids, px = view.eyes[eye]
                ok, rvec, tvec = cv2.solvePnP(objp[ids], px, K, D)
                if ok:
                    rvec, tvec = cv2.solvePnPRefineLM(objp[ids], px, K, D, rvec, tvec)
                    pose = geom.make(cv2.Rodrigues(rvec)[0], tvec.ravel())
            out[eye].append(pose)
    return out


def compare_lenses(fit: Calib, again: list) -> dict:
    """Second calibration (test recording alone) against the first one, per eye."""
    out = {}
    for eye in (0, 1):
        a, b = fit.lens[eye].K, again[eye].K
        out[EYE_NAMES[eye]] = {
            "focal_share": float(max(abs(b[0, 0] / a[0, 0] - 1), abs(b[1, 1] / a[1, 1] - 1))),
            "centre_px": float(np.hypot(b[0, 2] - a[0, 2], b[1, 2] - a[1, 2]))}
    return out


def calibrate(spec: Board, factory: Stereo, size: tuple, fit_views: List[View], test_views: List[View],
              middle: float, check_mm: float) -> dict:
    """The whole of SPEC 5.2 on the still pictures of both recordings. `middle` = picture number
    where the second half of the test recording begins. Stops coverage, scale, lens_unstable,
    eyes_swapped, calibration_misfit. Returns the content of head_camera_<serial>.json."""
    objp = corner_points(board_of(spec))
    most = limits.CALIB_MAX_PICTURES
    fit_set = choose(places(fit_views), size, most)
    test_set = choose(places(test_views), size, most)          # only for the second calibration
    first = choose(places([v for v in test_views if v.picture < middle]), size, most)
    second = choose(places([v for v in test_views if v.picture >= middle]), size, most)

    # coverage first: a bad recording must not reach the fit
    check_coverage(fit_set, size, "--fit recording")
    check_places(fit_set, "--fit recording")
    check_coverage(second, size, "second half of the --test recording")
    check_places(test_set, "--test recording")
    if len(first) < MODEL_TEST_MIN:
        raise Stop("coverage", f"the first half of the --test recording has only {len(first)} board places. "
                               "Record it again and keep making stops from the start.")

    calibs, choice = {}, {}
    for numbers in (5, 8):
        calibs[numbers] = fit_stereo(fit_set, objp, size, numbers, factory)

    def as_stereo(c: Calib, source: str) -> Stereo:
        return Stereo(c.lens[0].K, c.lens[0].D, c.lens[1].K, c.lens[1].D, c.T_C1_C0, size,
                      factory.serial, source, factory.T_C0_IMU)

    for numbers in (5, 8):      # the first half chooses, and is used for nothing else
        choice[numbers] = judge(first, objp, as_stereo(calibs[numbers], f"own{numbers}"), size)["rms_px"]
    numbers = 8 if choice[8] < choice[5] * (1 - limits.BOARD_MODEL_GAIN_SHARE) else 5
    chosen = calibs[numbers]
    stereo = as_stereo(chosen, f"own{numbers}")

    own = judge(second, objp, stereo, size)                    # the reported numbers
    old = judge(second, objp, factory, size)

    ego.check_eye_order(*eye_poses(second, objp, stereo))
    seen = lengths(second, stereo, spec.squares_x)
    if not len(seen):
        raise Stop("coverage", "no picture in the second half of the --test recording shows both ends of "
                               "the board in both eyes, so the length cannot be checked. Record it again.")
    length_mm = float(np.median(seen)) * 1000
    length_share = length_mm / check_mm - 1
    if abs(length_share) > limits.BOARD_LENGTH_SHARE:
        raise Stop("scale", f"the board measures {length_mm:.2f} mm between the outer corners but --check-mm "
                            f"says {check_mm:.2f} mm ({100 * length_share:+.2f} %). Measure the squares and "
                            "the whole length again with a steel ruler.")
    baseline = float(np.linalg.norm(stereo.T_C1_C0[:3, 3]))
    baseline_old = float(np.linalg.norm(factory.T_C1_C0[:3, 3]))
    off = abs(baseline - baseline_old)
    if off > limits.BOARD_BASELINE_STOP_M:
        raise Stop("scale", f"the lenses are {1000 * baseline:.2f} mm apart, the factory file says "
                            f"{1000 * baseline_old:.2f} mm. Measure the board again (--square-mm).")

    again = [fit_lens(test_set, eye, objp, size, numbers, K) for eye, K in enumerate((factory.K0, factory.K1))]
    repeat = compare_lenses(chosen, again)
    for eye, d in repeat.items():
        if (d["focal_share"] > limits.CALIB_REPEAT_FOCAL_SHARE
                or d["centre_px"] > limits.CALIB_REPEAT_CENTRE_PX):
            raise Stop("lens_unstable", f"the two recordings give different {eye} lenses: focal length "
                                        f"{100 * d['focal_share']:.2f} %, centre {d['centre_px']:.1f} px. "
                                        "Check that the camera is not loose; record --test again (once), "
                                        "then both.")

    red = []
    if off > limits.BOARD_BASELINE_RED_M:
        red.append(f"baseline differs from the factory file by {1000 * off:.2f} mm")
    return {
        "serial": factory.serial, "source": f"own{numbers}", "passed": passes(own), "size": list(size),
        "K0": stereo.K0.tolist(), "D0": stereo.D0.tolist(),
        "K1": stereo.K1.tolist(), "D1": stereo.D1.tolist(),
        "T_C1_C0": stereo.T_C1_C0.tolist(),
        "T_C0_IMU": None if stereo.T_C0_IMU is None else stereo.T_C0_IMU.tolist(),
        "numbers": {
            "test_second_half": own, "factory_second_half": old,
            "choice_first_half_rms_px": {"5": choice[5], "8": choice[8]},
            "length_mm": length_mm, "check_mm": check_mm, "length_share": length_share,
            "length_values": int(len(seen)),
            "baseline_mm": 1000 * baseline, "factory_baseline_mm": 1000 * baseline_old,
            "second_calibration": repeat,
            "std": {EYE_NAMES[e]: chosen.lens[e].std.tolist() for e in (0, 1)},
            "fit_rms_px": {EYE_NAMES[e]: chosen.lens[e].rms_px for e in (0, 1)},
            "pictures": {"fit": len(fit_set), "test_first_half": len(first),
                         "test_second_half": len(second), "test_second_calibration": len(test_set)}},
        "red_lines": red,
        "limits": {k: getattr(limits, k) for k in
                   ("BOARD_RMS_PX", "BOARD_CELL_PX", "BOARD_LENGTH_SHARE", "BOARD_BASELINE_RED_M",
                    "BOARD_BASELINE_STOP_M", "BOARD_MODEL_GAIN_SHARE", "CALIB_REPEAT_FOCAL_SHARE",
                    "CALIB_REPEAT_CENTRE_PX", "CALIB_MIN_PLACES", "CALIB_CELLS_FILLED")},
    }


# ------------------------------------------------------------------ files and command line
def file_sha256(path: Path, label: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f, tqdm(total=path.stat().st_size, unit="B", unit_scale=True,
                                     desc=label, file=sys.stderr) as bar:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
            bar.update(len(block))
    return h.hexdigest()


def write_json(path: Path, data: dict) -> None:
    """Whole file or nothing."""
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(tmp, path)


def parse(argv=None) -> tuple:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--board", required=True, choices=("A3", "A4", "lab"))
    p.add_argument("--square-mm", required=True, type=float, help="measured side of one square")
    p.add_argument("--marker-mm", required=True, type=float, help="measured side of one marker")
    p.add_argument("--check-mm", required=True, type=float,
                   help="outermost corners along x, measured with a steel ruler (6 squares on A3/A4)")
    p.add_argument("--fit", required=True, type=Path, help="decrypted session that makes the calibration")
    p.add_argument("--test", required=True, type=Path, help="decrypted session that judges it")
    p.add_argument("--out", required=True, type=Path, help="folder for the results, normally calib")
    p.add_argument("--force", action="store_true", help="overwrite existing results")
    p.add_argument("--squares-x", type=int, help="only --board lab")
    p.add_argument("--squares-y", type=int, help="only --board lab")
    p.add_argument("--dictionary", help="only --board lab, for example DICT_4X4_50")
    p.add_argument("--legacy", choices=("yes", "no"), help="only --board lab")
    a = p.parse_args(argv)
    lab = (a.squares_x, a.squares_y, a.dictionary, a.legacy)
    if a.board == "lab":
        if any(x is None for x in lab):
            p.error("--board lab also needs --squares-x --squares-y --dictionary --legacy")
        if a.squares_x < 3 or a.squares_y < 3:
            p.error("a board needs at least 3 squares in x and in y")
        spec = Board("lab", a.squares_x, a.squares_y, a.square_mm, a.marker_mm, a.dictionary, a.legacy == "yes")
    else:
        if any(x is not None for x in lab):
            p.error("--squares-x, --squares-y, --dictionary and --legacy belong to --board lab only")
        spec = Board(a.board, 8, 6, a.square_mm, a.marker_mm, "DICT_5X5_100", False)
    if not spec.dictionary.startswith("DICT_") or not hasattr(cv2.aruco, spec.dictionary):
        p.error(f"--dictionary {spec.dictionary} is not an OpenCV dictionary name")
    if not (0 < a.marker_mm < a.square_mm) or not a.check_mm > 0:
        p.error("sizes must be positive and the marker smaller than the square")
    return a, spec


def shown(px: Optional[float]) -> str:
    return "none" if px is None else f"{px:.3f} px"


def report(r: dict) -> None:
    n = r["numbers"]
    own, old = n["test_second_half"], n["factory_second_half"]
    print(f"camera {r['serial']}, {r['source']}")
    print(f"test (second half, {own['pictures']} pictures): rms {own['rms_px']:.3f} px (limit "
          f"{limits.BOARD_RMS_PX}), worst cell {shown(own['worst_cell_px'])} (limit {limits.BOARD_CELL_PX})")
    print(f"factory file on the same pictures: rms {old['rms_px']:.3f} px, worst cell {shown(old['worst_cell_px'])}")
    print(f"length {n['length_mm']:.2f} mm against {n['check_mm']:.2f} mm ({100 * n['length_share']:+.2f} %), "
          f"baseline {n['baseline_mm']:.2f} mm (factory {n['factory_baseline_mm']:.2f} mm)")
    for eye, d in n["second_calibration"].items():
        print(f"second calibration, {eye} eye: focal {100 * d['focal_share']:.2f} %, centre {d['centre_px']:.2f} px")
    for line in r["red_lines"]:
        print(f"\033[31mRED: {line}\033[0m")
    if r["passed"]:
        print("passed")


def main(argv=None) -> int:
    a, spec = parse(argv)
    cv2.setNumThreads(4)
    board = board_of(spec)

    factory = load_stereo(a.fit / "stereo_calibration.bin") if (a.fit / "stereo_calibration.bin").is_file() else None
    if factory is None:
        # EgoSession gives the right stop (encrypted, or not a session) with the folder in it
        ego.EgoSession(a.fit, Stereo(np.eye(3), np.zeros(5), np.eye(3), np.zeros(5), np.eye(4), None,
                                     "", "factory", None))
        raise Stop("serial", f"{a.fit / 'stereo_calibration.bin'} is missing. Decrypt the whole session.")
    out_file = a.out / f"head_camera_{factory.serial}.json"
    failed_file = a.out / f"head_camera_{factory.serial}_FAILED.json"
    board_file = a.out / "board.json"
    board_data = {"board": spec.name, "square_mm": spec.square_mm, "marker_mm": spec.marker_mm,
                  "squares_x": spec.squares_x, "squares_y": spec.squares_y,
                  "dictionary": spec.dictionary, "legacy": spec.legacy}
    board_same = False
    if board_file.exists():
        try:
            board_same = json.loads(board_file.read_text()) == board_data
        except ValueError:
            pass
    old = [f for f in (out_file, failed_file) if f.exists()]
    if board_file.exists() and not board_same:
        old.append(board_file)
    if old and not a.force:
        which = old[0]
        raise Stop("exists", f"{which} exists already. Choose another --out, or add --force to overwrite.")

    sessions = [ego.EgoSession(a.fit, factory), ego.EgoSession(a.test, factory)]
    size = sessions[0].picture_size
    for s in sessions:
        if s.video is None:
            raise Stop("count", f"{s.folder} has no video.h265. Give the whole decrypted session.")
        if s.picture_size != size:
            raise Stop("size", "the two recordings have different picture sizes. Record both the same way.")
        if s.main_stretch is None:
            raise Stop("count", f"{s.folder} has no picture with a valid time. Record again.")
    inputs = {}
    for key, s in zip(("fit", "test"), sessions):
        inputs[key] = {"path": str(s.folder.resolve()), "sha256": file_sha256(s.video, f"sha256 {key}"),
                       "timing_sha256": file_sha256(s.folder / ego.TIMING, f"timing {key}")}
    if inputs["fit"]["sha256"] == inputs["test"]["sha256"]:
        raise Stop("reused", "--fit and --test are the same recording. Record a second one for the test.")
    inputs["factory"] = {"path": str((a.fit / "stereo_calibration.bin").resolve()),
                         "sha256": file_sha256(a.fit / "stereo_calibration.bin", "factory file")}

    fit_views = read_clip(sessions[0], board, spec, "fit pictures")
    test_views = read_clip(sessions[1], board, spec, "test pictures")
    first, last = sessions[1].main_stretch
    result = calibrate(spec, factory, size, fit_views, test_views, (first + last + 1) / 2, a.check_mm)
    result["inputs"] = inputs
    result["board"] = board_data
    result["date"] = datetime.date.today().isoformat()

    a.out.mkdir(parents=True, exist_ok=True)
    report(result)
    if not result["passed"]:      # SPEC? no stop code and no name for this in 5.2; another name, so that no later command picks it up
        write_json(failed_file, result)
        print(f"written, only to look at: {failed_file}")
        if out_file.exists():
            print(f"{out_file} is from an earlier run and was not changed.")
        print("\033[31mNOT PASSED: record both clips again with the board flat on a stiff plate, stops of 1 s "
              "and all four corners of the picture, then run this command with --force.\033[0m")
        return 1
    write_json(out_file, result)
    if not board_same:
        write_json(board_file, board_data)
    print(f"written: {out_file}\n         {board_file}")
    return 0


if __name__ == "__main__":
    sys.exit(run_main(main))
