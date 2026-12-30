"""The head recording: a decrypted session folder, the time of each picture, and the checks of
the head camera. SPEC 3.4. Times are in microseconds on the camera clock."""
import csv
import glob
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, NamedTuple, Optional

import cv2
import numpy as np

from . import geom, limits
from .rig import Stereo, load_stereo
from .stop import Stop

TIMING = "h265_frame_meta.csv"


class Timing(NamedTuple):
    pictures: int             # highest video_frame + 1
    t_us: np.ndarray          # NaN = no time (bad rows, or the first pictures after a gap)
    stretches: list           # clean stretches: (first, last) video_frame, both with a time
    main_stretch: Optional[tuple]
    gaps: list                # video_frame of the first picture after each gap
    double_rows: list         # pictures with a double or a single row
    seconds_before_first: Optional[float]
    median_exposure_us: Optional[float]


def _read_rows(path: Path) -> dict:
    """video_frame -> list of (sensor_idx, flags, exposure_us, frame_pts_us, start_pts_us)."""
    rows = {}
    try:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                rows.setdefault(int(r["video_frame"]), []).append(
                    (int(r["sensor_idx"]), int(r["valid_flags"]), int(r["exposure_us"]),
                     int(r["frame_pts_us"]), int(r["exposure_start_pts_us"])))
    except (KeyError, ValueError, TypeError) as err:
        raise Stop("count", f"{path} is damaged or has other columns ({err}). Decrypt the session again.")
    if not rows:
        raise Stop("count", f"{path} has no rows. Record or decrypt the session again.")
    return rows


def _picture_time(rows: list) -> Optional[float]:
    """Middle of the exposure, mean of both eyes; None if anything is not as it must be."""
    if sorted(r[0] for r in rows) != [0, 1]:
        return None
    for _, flags, exposure, pts, start in rows:
        if flags != 31 or exposure <= 0 or start != pts:
            return None
    if not abs(rows[0][3] - rows[1][3]) < limits.EYES_MAX_DIFF_US:
        return None
    return float(np.mean([r[3] + r[2] / 2 for r in rows]))


def _period(t: np.ndarray) -> float:
    have = np.flatnonzero(np.isfinite(t))
    step = np.diff(t[have])[np.diff(have) == 1]
    step = step[step > 0]
    return float(np.median(step)) if len(step) else limits.PICTURE_PERIOD_US


def read_timing(path) -> Timing:
    """The timing rules of SPEC 3.4 on one h265_frame_meta.csv. Nothing is filled in."""
    rows = _read_rows(Path(path))
    n = max(rows) + 1
    t = np.full(n, np.nan)
    for v, r in rows.items():
        value = _picture_time(r)
        if value is not None:
            t[v] = value
    doubles = sorted(v for v, r in rows.items() if sorted(x[0] for x in r) != [0, 1])
    have = np.flatnonzero(np.isfinite(t))
    first_s = None
    if len(have):
        first_s = (min(r[3] for r in rows[have[0]]) - min(r[3] for rr in rows.values() for r in rr)) / 1e6

    period = _period(t)
    groups, gaps = [], []
    for k, v in enumerate(have):
        if k == 0:
            groups.append([v])
            continue
        u = have[k - 1]
        dt = t[v] - t[u]
        jump = dt <= 0 or abs(dt - (v - u) * period) > limits.PICTURE_STEP_TOL * period
        if jump:
            gaps.append(int(v))
        if jump or any(u < d < v for d in doubles):
            groups.append([v])
        else:
            groups[-1].append(v)
    for g in gaps:  # the times just after a gap can be wrong by whole pictures
        t[g:g + limits.AFTER_GAP_PICTURES] = np.nan
    stretches = []
    for group in groups:
        kept = [int(v) for v in group if np.isfinite(t[v])]
        if kept:
            stretches.append((kept[0], kept[-1]))
    main = max(stretches, key=lambda s: s[1] - s[0]) if stretches else None
    exposures = [r[2] for rr in rows.values() for r in rr if r[1] == 31 and r[2] > 0]
    return Timing(n, t, stretches, main, gaps, doubles, first_s,
                  float(np.median(exposures)) if exposures else None)


def _probe(video: Path) -> tuple:
    """(width, height, number of packets)."""
    cmd = ["ffprobe", "-v", "error", "-threads", "2", "-select_streams", "v:0", "-count_packets",
           "-show_entries", "stream=width,height,nb_read_packets", "-of", "json", str(video)]
    out = subprocess.run(cmd, capture_output=True, text=True)
    try:
        s = json.loads(out.stdout)["streams"][0]
        return int(s["width"]), int(s["height"]), int(s["nb_read_packets"])
    except (ValueError, KeyError, IndexError):
        raise Stop("count", f"ffprobe cannot read {video}. Decrypt or copy the video again.")


class EgoSession:
    """A decrypted session folder. Never written to.

    A folder with a timing file but without video.h265 (and without .srx files) gives the times
    and the summary only; frames() then stops with `count`.
    t_us: time of each picture, NaN outside the main stretch. all_t_us: also the other stretches.
    """

    def __init__(self, folder, stereo: Stereo):
        self.folder = Path(folder)
        self.stereo = stereo
        video, timing = self.folder / "video.h265", self.folder / TIMING
        if (not video.is_file() or not timing.is_file()) and glob.glob(glob.escape(str(self.folder)) + "/*.srx"):
            raise Stop("encrypted", f"{self.folder} has only encrypted .srx files. "
                                    "Decrypt it with the kit and give the -decrypted folder.")
        if not timing.is_file():
            raise Stop("count", f"{timing} is missing. Give a decrypted session folder.")
        self.timing = read_timing(timing)
        self.pictures = self.timing.pictures
        self.video = video if video.is_file() else None
        self.picture_size = None  # one eye (width, height)
        if self.video is not None:
            w, h, packets = _probe(self.video)
            if packets != self.pictures:
                raise Stop("count", f"video has {packets} packets but the timing file ends at picture "
                                    f"{self.pictures - 1}. Copy or decrypt the session again.")
            self.picture_size = (w // 2, h)
            if stereo.size is not None and tuple(stereo.size) != self.picture_size:
                raise Stop("size", f"pictures are {self.picture_size} per eye but the calibration is for "
                                   f"{tuple(stereo.size)}. Use a calibration made at this size.")
        self._check_serial()
        self.all_t_us = self.timing.t_us
        self.main_stretch = self.timing.main_stretch
        self.t_us = np.full(self.pictures, np.nan)
        if self.main_stretch:
            a, b = self.main_stretch
            self.t_us[a:b + 1] = self.all_t_us[a:b + 1]

    def _check_serial(self) -> None:
        own = self.folder / "stereo_calibration.bin"
        if not own.is_file():
            raise Stop("serial", f"{own} is missing, so the camera of this recording is not known. "
                                 "Decrypt the whole session.")
        serial = load_stereo(own).serial
        if serial != self.stereo.serial:
            raise Stop("serial", f"the calibration is for camera {self.stereo.serial} but this recording "
                                 f"was made with {serial}. Give the calibration of {serial}.")

    def summary(self) -> dict:
        """Numbers for reports and cube.json. Start and end are video_frame numbers."""
        tm = self.timing
        stretches = []
        for a, b in tm.stretches:
            n = b - a + 1
            stretches.append({"start": a, "end": b, "pictures": n,
                              "seconds": float(tm.t_us[b] - tm.t_us[a]) / 1e6,
                              "share_without_time": float(np.mean(~np.isfinite(tm.t_us[a:b + 1])))})
        return {"pictures": self.pictures, "serial": self.stereo.serial,
                "seconds_before_first_time": tm.seconds_before_first,
                "pictures_without_time": int(np.sum(~np.isfinite(tm.t_us))),
                "share_without_time": float(np.mean(~np.isfinite(tm.t_us))),
                "stretches": stretches,
                "main_stretch": None if self.main_stretch is None else list(self.main_stretch),
                "gaps": list(tm.gaps), "double_or_single_rows": list(tm.double_rows),
                "median_exposure_us": tm.median_exposure_us}

    def frames(self, start: int = 0, stop: Optional[int] = None, step: int = 1) -> Iterator[tuple]:
        """(video_frame, t_us or None, left_eye, right_eye) for range(start, stop, step), grey.

        t_us is None without a valid time and outside the main stretch. Reaching the end of the
        video checks the decoded count against the timing file (stop `count`).
        """
        if self.video is None:
            raise Stop("count", f"{self.folder} has no video.h265. Give the whole decrypted session.")
        if start < 0 or step < 1:
            raise ValueError("start must be 0 or more and step 1 or more")
        end = self.pictures if stop is None else min(stop, self.pictures)
        full = end >= self.pictures
        w, h = self.picture_size
        size = 2 * w * h
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "2", "-i", str(self.video),
               "-map", "0:v:0", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            buf = bytearray(size)
            for v in range(end):
                if proc.stdout.readinto(buf) != size:
                    raise Stop("count", f"the video ends after {v} pictures, the timing file has "
                                        f"{self.pictures}. Copy or decrypt the session again.")
                if v >= start and (v - start) % step == 0:
                    img = np.frombuffer(buf, np.uint8).reshape(h, 2 * w)
                    t = self.t_us[v]
                    yield v, (float(t) if np.isfinite(t) else None), img[:, :w].copy(), img[:, w:].copy()
            if full and proc.stdout.read(1):
                raise Stop("count", f"the video has more than the {self.pictures} pictures of the timing "
                                    "file. Copy or decrypt the session again.")
        finally:  # also when the caller stops early
            proc.stdout.close()
            proc.kill()
            proc.wait()


def _features(picture: np.ndarray) -> tuple:
    """SIFT points (n, 2) and descriptors. In two overlapping bands: the whole 1920 x 1200
    picture at once needs over 600 MB, with ffmpeg more than a process may use."""
    sift = cv2.SIFT_create(1000)
    cut, margin = picture.shape[0] // 2, 32
    points, descriptors = [], []
    for first, last in ((0, cut), (cut, picture.shape[0])):
        top = max(first - margin, 0)
        keys, desc = sift.detectAndCompute(picture[top:last + margin].copy(), None)
        for i, key in enumerate(keys):
            x, y = key.pt[0], key.pt[1] + top
            if first <= y < last:                  # the margin belongs to the other band
                points.append((x, y))
                descriptors.append(desc[i])
    return np.array(points, float).reshape(-1, 2), np.array(descriptors, np.float32).reshape(-1, 128)


def _matches(left: np.ndarray, right: np.ndarray) -> tuple:
    """Feature matches between two grey pictures: two (n, 2) arrays in pixels."""
    p1, d1 = _features(left)
    p2, d2 = _features(right)
    P, Q = [], []
    if len(d1) and len(d2) >= 2:
        for m in cv2.BFMatcher().knnMatch(d1, d2, k=2):
            if len(m) == 2 and m[0].distance < 0.65 * m[1].distance:
                P.append(p1[m[0].queryIdx])
                Q.append(p2[m[0].trainIdx])
    return np.array(P, float).reshape(-1, 2), np.array(Q, float).reshape(-1, 2)


def first_half_is_left(pictures) -> Optional[bool]:
    """Raw shift (first half minus second) of near points (lowest quarter of the picture) minus
    that of far points (highest quarter); positive = the first half is the left eye.

    Each picture is a side-by-side grey array or a pair (first_half, second_half).
    None if either quarter has fewer than 5 matches.
    """
    near, far = [], []
    for pic in pictures:
        if isinstance(pic, (tuple, list)):
            first, second = pic
        else:
            w = pic.shape[1] // 2
            first, second = pic[:, :w].copy(), pic[:, w:].copy()
        P, Q = _matches(first, second)
        if not len(P):
            continue
        dx, dy = P[:, 0] - Q[:, 0], P[:, 1] - Q[:, 1]
        keep = (np.abs(dy - np.median(dy)) < 10) & (np.abs(dx) < first.shape[1] / 16)
        y, dx, h = P[keep, 1], dx[keep], first.shape[0]
        near.extend(dx[y >= 0.75 * h])
        far.extend(dx[y < 0.25 * h])
    if len(near) < 5 or len(far) < 5:
        return None
    return bool(np.median(near) - np.median(far) > 0)


@dataclass
class StereoCheck:
    status: str                   # "ok" or "not checked"
    median_px: Optional[float]
    matches: int
    pictures: int


def _epipolar_px(stereo: Stereo, P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Distance of each match from its epipolar line, pixels (mean of both eyes)."""
    a = cv2.undistortPoints(P[:, None], stereo.K0, stereo.D0, P=stereo.K0)[:, 0]
    b = cv2.undistortPoints(Q[:, None], stereo.K1, stereo.D1, P=stereo.K1)[:, 0]
    t = stereo.T_C1_C0[:3, 3]
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    F = np.linalg.inv(stereo.K1).T @ tx @ stereo.T_C1_C0[:3, :3] @ np.linalg.inv(stereo.K0)
    x, y = np.c_[a, np.ones(len(a))], np.c_[b, np.ones(len(b))]
    lines1, lines0 = x @ F.T, y @ F
    value = np.abs((y * lines1).sum(1))
    return 0.5 * (value / np.linalg.norm(lines1[:, :2], axis=1) + value / np.linalg.norm(lines0[:, :2], axis=1))


def check_stereo(stereo: Stereo, left, right) -> StereoCheck:
    """left, right: lists of 5 or more grey pictures (first half = cam0) of the main stretch.
    Median epipolar miss above 1.0 px: stop calibration_misfit."""
    miss = []
    for a, b in zip(left, right):
        P, Q = _matches(a, b)
        if len(P):
            miss.extend(_epipolar_px(stereo, P, Q))
    n = min(len(left), len(right))
    if n < limits.FEATURE_MIN_PICTURES or len(miss) < limits.FEATURE_MIN_MATCHES:
        return StereoCheck("not checked", None, len(miss), n)
    median = float(np.median(miss))
    if median > limits.EPIPOLAR_STOP_PX:
        raise Stop("calibration_misfit", f"the stereo calibration misses the pictures by {median:.2f} px "
                                         f"(limit {limits.EPIPOLAR_STOP_PX} px); run calib_camera.py for this camera.")
    return StereoCheck("ok", median, len(miss), n)


@dataclass
class DistanceCheck:
    status: str               # "ok", "red", "distance_unconfirmed" or "not checked"
    value: Optional[float]    # share: stereo depth / one-eye depth - 1
    pictures: int
    red: bool                 # True: the report must show `line` in red
    line: str


def check_distance(cube_poses) -> DistanceCheck:
    """cube_poses: results of cube_pose.solve_cube; those with a depth_ratio are used.
    Stops (distance_mismatch) only when limits.DISTANCE_CONFIRMED is True."""
    values = [p.depth_ratio for p in cube_poses if p is not None and p.depth_ratio is not None]
    n = len(values)
    if n < limits.DISTANCE_MIN_PICTURES:
        return DistanceCheck("not checked", None, n, True,
                             f"distance check not checked: {n} pictures with two markers in both eyes, "
                             f"{limits.DISTANCE_MIN_PICTURES} needed")
    value = float(np.median(values))
    text = f"both eyes against marker size: {100 * value:+.2f} % ({n} pictures)"
    if not limits.DISTANCE_CONFIRMED:
        return DistanceCheck("distance_unconfirmed", value, n, True, "distance_unconfirmed: " + text)
    if abs(value) > limits.DISTANCE_STOP_SHARE:
        raise Stop("distance_mismatch", f"lens pair moved or marker size wrong ({100 * value:+.2f} %): "
                                        "measure the markers, then run calib_camera.py.")
    red = abs(value) > limits.DISTANCE_RED_SHARE
    return DistanceCheck("red" if red else "ok", value, n, red, text)


@dataclass
class EyeOrder:
    status: str                   # "ok" or "not checked"
    x_mm: Optional[float]         # median x of T_C1_C0 seen by the two eyes on their own
    pictures: int


def check_eye_order(poses_left_only, poses_right_only) -> EyeOrder:
    """Two lists, same pictures: T_C0_X from the first half alone and T_C1_X from the second half
    alone (None where not measured). Stops eyes_swapped or calibration_misfit."""
    x = [(B @ geom.inv(A))[0, 3] for A, B in zip(poses_left_only, poses_right_only)
         if A is not None and B is not None]
    if len(x) < limits.EYE_ORDER_MIN_PICTURES:
        return EyeOrder("not checked", None, len(x))
    m = float(np.median(x))
    base, tol = limits.EYE_BASELINE_M, limits.EYE_BASELINE_TOL_M
    if abs(m + base) <= tol:
        return EyeOrder("ok", 1000 * m, len(x))
    if abs(m - base) <= tol:
        raise Stop("eyes_swapped", f"the second eye is {1000 * m:+.1f} mm from the first: the halves are "
                                   "exchanged. Check the video and which half is cam0.")
    raise Stop("calibration_misfit", f"the two eyes are {1000 * m:+.1f} mm apart, expected "
                                     f"{-1000 * base:.0f} mm; run calib_camera.py for this camera.")
