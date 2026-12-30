"""Finding the markers and the pose of a cube from their corners (SPEC 3.6). Shared by
read_cube.py and cube_layout.py. Never opens a Vive file.

Marker corners: top-left, top-right, bottom-right, bottom-left, as OpenCV gives them.
"""
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

import cv2
import numpy as np
from scipy.optimize import least_squares

from . import geom, limits
from .rig import Rig, Stereo

# the marker is warped to 361 x 361 pixels with its corners at 60 and 300 (40 pixels per cell)
_LO, _HI, _CELL, _SIZE = 60, 300, 40, 361


@lru_cache(maxsize=None)
def _dictionary(name: str):
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


@lru_cache(maxsize=None)
def _bits(name: str, marker_id: int) -> np.ndarray:
    return cv2.aruco.generateImageMarker(_dictionary(name), marker_id, 6) > 127


@lru_cache(maxsize=None)
def make_detector(dictionary: str = "DICT_4X4_50"):
    """OpenCV's ArUco detector with the settings of SPEC 3.6."""
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    p.cornerRefinementWinSize = limits.CORNER_WIN
    p.relativeCornerRefinmentWinSize = limits.CORNER_WIN_RELATIVE  # OpenCV's spelling
    return cv2.aruco.ArucoDetector(_dictionary(dictionary), p)


def marker_corners(side_m: float) -> np.ndarray:
    """The four corners in the marker frame (x right, y up in the print, z out), metres."""
    s = side_m / 2
    return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], float)


@dataclass
class Found:
    """Markers of one eye. corners = after the edge correction, raw = as OpenCV found them.
    how[id]: "own" (measured), "median" (shift of the others), "none" (as found)."""
    corners: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)
    how: dict = field(default_factory=dict)
    shift_px: dict = field(default_factory=dict)       # outward shift of each side
    shift_percent: dict = field(default_factory=dict)  # growth of the side length
    duplicates: set = field(default_factory=set)       # same ID twice, far apart


def _side_px(c: np.ndarray) -> float:
    return float(np.mean(np.linalg.norm(c - np.roll(c, 1, axis=0), axis=1)))


def _meet(lines: list) -> np.ndarray:
    """Corners from four lines (top, right, bottom, left), each given by two points."""
    hom = [np.cross(np.r_[a, 1.0], np.r_[b, 1.0]) for a, b in lines]
    out = []
    for i, j in ((3, 0), (0, 1), (1, 2), (2, 3)):
        p = np.cross(hom[i], hom[j])
        out.append(p[:2] / p[2])
    return np.array(out)


def _cross_at(p: np.ndarray, level: float, a: int, b: int) -> Optional[float]:
    """First place between a and b where the profile passes the level."""
    for y in range(a, b):
        if (p[y] - level) * (p[y + 1] - level) <= 0 and p[y] != p[y + 1]:
            return y + (level - p[y]) / (p[y + 1] - p[y])
    return None


def _last_fall(p: np.ndarray, level: float, a: int, b: int) -> Optional[float]:
    """Last white-to-black pass of the level between a and b. Searching from inside the border
    outwards cannot catch the far side of a white pad that is only a pixel wide."""
    for y in range(b - 1, a - 1, -1):
        if p[y] >= level > p[y + 1]:
            return y + (p[y] - level) / (p[y] - p[y + 1])
    return None


def _unrotate(u: float, v: float, side: int) -> tuple:
    """Point of np.rot90(w, side) back to the picture w."""
    n = _SIZE - 1
    return ((u, v), (n - v, u), (n - u, n - v), (v, n - u))[side]


def _px_per_unit(back: np.ndarray, side: int) -> float:
    """Picture pixels per warped pixel, measured across this side (in its middle). Small on the
    foreshortened sides of a tilted marker."""
    mid = (_LO + _HI) / 2
    p = np.array([[_unrotate(u, v, side) for u, v in ((mid, _LO), (mid + 1, _LO), (mid, _LO + 1))]], float)
    q = cv2.perspectiveTransform(p, back)[0]
    along, across = q[1] - q[0], q[2] - q[0]
    return float(abs(along[0] * across[1] - along[1] * across[0]) / np.linalg.norm(along))


def _profiles(warped: np.ndarray, bits: np.ndarray) -> list:
    """(side, cell, inner cell is white, profile from outside to inside) for the 16 border cells."""
    out = []
    for side in range(4):  # rot90 brings each side to the top
        w, b = np.rot90(warped, side), np.rot90(bits, side)
        for k in range(1, 5):
            x = _LO + k * _CELL
            out.append((side, k, bool(b[1, k]), w[:, x + 10:x + 30].mean(1)))
    return out


def _edge_points(profiles: list) -> tuple:
    """(outer 50 % points per side as (u, offset), borders as (side, width)), warped pixels."""
    # one black and one white level for the whole marker: in the short direction of a tilted
    # marker the white pad and cells are about a pixel wide and never look fully white
    black = np.percentile([p[70:92].min() for _, _, _, p in profiles], 10)
    white = np.percentile([p[112:128].max() for _, _, inner, p in profiles if inner],
                          limits.EDGE_WHITE_PERCENTILE)
    outer, borders = [[], [], [], []], []
    if white - black < limits.EDGE_MIN_CONTRAST:
        return outer, borders
    level = (white + black) / 2
    for side, k, white_inside, p in profiles:
        e0 = _last_fall(p, level, 40, 92)
        if e0 is None:
            continue
        outer[side].append((_LO + k * _CELL + _CELL / 2, e0 - _LO))
        if white_inside:
            e1 = _cross_at(p, level, 80, 130)
            if e1 is not None:
                borders.append((side, e1 - e0))
    return outer, borders


def _side_line(points: list, mid: float) -> tuple:
    """(offset at the middle, slope) of one side. A line, not a mean: the found corners can be
    skewed, and one offset for the whole side cannot undo that."""
    u, e = np.array(points).T
    if len(points) < 3:
        return float(e.mean()), 0.0
    slope, start = np.polyfit(u, e, 1)
    return float(start + slope * mid), float(slope)


# SPEC? one white level per marker, a fitted line per side, the search windows and
# EDGE_REST_PERCENT = 0 are not in SPEC 3.6 yet; measured with checks/corner_error_by_tilt.py
def _measure_edges(gray, corners, bits) -> Optional[tuple]:
    """(corrected corners, mean outward shift in px from the found corners, mean growth in %), or
    None if the marker cannot be measured.

    Blur is the same in all directions of the picture, so the edge shift is one length in picture
    pixels. In the warped marker it is larger in the direction in which the marker is short."""
    dst = np.array([[_LO, _LO], [_HI, _LO], [_HI, _HI], [_LO, _HI]], np.float32)
    H = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
    warped = cv2.warpPerspective(gray, H, (_SIZE, _SIZE), flags=cv2.INTER_CUBIC).astype(float)
    outer, borders = _edge_points(_profiles(warped, bits))
    if min(len(o) for o in outer) < 1 or len(borders) < 2:
        return None
    back = np.linalg.inv(H)
    scale = [_px_per_unit(back, side) for side in range(4)]
    mid = (_LO + _HI) / 2
    fits = [_side_line(o, mid) for o in outer]
    # side length between the 50 % points, per direction (0 = top and bottom, 1 = left and right)
    length = [(_HI - _LO) - fits[0][0] - fits[2][0], (_HI - _LO) - fits[1][0] - fits[3][0]]
    # s = 0.6 (S/6 - b) in warped units of that side, then as picture pixels
    shift_px = np.mean([0.6 * scale[s] * (length[s % 2] / 6 - b) for s, b in borders])
    lines, out_px, out_units = [], [], []
    for side, (off, slope) in enumerate(fits):
        shift = shift_px / scale[side]
        # the small rest that drawn markers still show (limits.EDGE_REST_PERCENT)
        shift += (length[side % 2] + 2 * shift) / 2 * (1 / (1 + limits.EDGE_REST_PERCENT / 100) - 1)
        ends = np.array([[_unrotate(u, _LO + off + slope * (u - mid) - shift, side)
                          for u in (_LO, _HI)]], float)
        a, b = cv2.perspectiveTransform(ends, back)[0]
        lines.append((a, b))
        out_units.append(shift - off)
        out_px.append((shift - off) * scale[side])
    growth = 200 * np.mean(out_units) / (_HI - _LO)
    return _meet(lines), float(np.mean(out_px)), float(growth)


def _shift_sides(c: np.ndarray, d: float) -> np.ndarray:
    """Move every side of a marker outwards by d pixels."""
    centre = c.mean(0)
    lines = []
    for i in range(4):
        a, b = c[i], c[(i + 1) % 4]
        normal = np.array([b[1] - a[1], a[0] - b[0]]) / np.linalg.norm(b - a)
        if normal @ (a - centre) < 0:
            normal = -normal
        lines.append((a + d * normal, b + d * normal))
    return _meet(lines)


def find_markers(gray: np.ndarray, dictionary: str = "DICT_4X4_50", ids=None) -> Found:
    """Markers in one grey picture of one eye, edge-corrected. ids: keep only these (None = all)."""
    corners, found_ids, _ = make_detector(dictionary).detectMarkers(gray)
    out = Found()
    if found_ids is None:
        return out
    by_id = {}
    for c, i in zip(corners, found_ids.ravel()):
        if ids is None or int(i) in ids:
            by_id.setdefault(int(i), []).append(c.reshape(4, 2).astype(float))
    for i, cs in sorted(by_id.items()):
        cs.sort(key=_side_px, reverse=True)
        apart = limits.SAME_ID_APART_SIDES * _side_px(cs[0])
        if any(np.linalg.norm(c.mean(0) - cs[0].mean(0)) >= apart for c in cs[1:]):
            out.duplicates.add(i)
            continue
        out.raw[i] = cs[0]
        result = _measure_edges(gray, cs[0], _bits(dictionary, i))
        if result is not None:
            out.corners[i], out.shift_px[i], out.shift_percent[i] = result
            out.how[i] = "own"
    own = list(out.shift_px.values())
    for i, c in out.raw.items():
        if i not in out.corners:
            d = float(np.median(own)) if own else 0.0
            out.corners[i] = _shift_sides(c, d) if own else c.copy()
            out.how[i] = "median" if own else "none"
            out.shift_px[i] = d
            out.shift_percent[i] = 200 * d / _side_px(c)
    return out


@dataclass
class CubePose:
    """One hand in one picture. T_C_Q: cube in cam0, metres, None if there is no pose.
    status: ok, one_marker, ambiguous, high_error, duplicate_id, none (the caller adds no_time).
    T_left = T_C0_Q from the left eye alone, T_right = T_C1_Q from the right eye alone (both need
    two markers in that eye). depth_ratio: see check_distance.
    ids, n_markers, n_eyes: what the pose USED. left_out: IDs seen but used in neither eye, because
    two or more other markers of this cube could be measured."""
    hand: str
    status: str = "none"
    ids: list = field(default_factory=list)
    n_markers: int = 0
    n_eyes: int = 0
    T_C_Q: Optional[np.ndarray] = None
    rms_px: float = float("nan")
    sigma_mm: float = float("nan")
    sigma_deg: float = float("nan")
    alt_ratio: float = float("nan")
    T_left: Optional[np.ndarray] = None
    T_right: Optional[np.ndarray] = None
    depth_ratio: Optional[float] = None
    left_out: list = field(default_factory=list)


class _View:
    """Corners of one eye: cube points (n, 3), picture points (n, 2), the lens, and T_Ci_C0."""

    def __init__(self, K, D, T, obj, img):
        self.K, self.D, self.obj, self.img = K, D, obj, img
        self.ext = None if T is None else (cv2.Rodrigues(T[:3, :3])[0], T[:3, 3].reshape(3, 1))

    def residual(self, x: np.ndarray, obj: np.ndarray) -> tuple:
        """(pixel errors, their derivative by the pose x = rvec, tvec of the cube in cam0)."""
        rvec, tvec, chain = x[:3].reshape(3, 1), x[3:].reshape(3, 1), None
        if self.ext is not None:
            c = cv2.composeRT(rvec, tvec, self.ext[0], self.ext[1])
            rvec, tvec = c[0], c[1]
            chain = np.block([[c[2], c[3]], [c[6], c[7]]])
        p, J = cv2.projectPoints(obj, rvec, tvec, self.K, self.D)
        J = J[:, :6] if chain is None else J[:, :6] @ chain
        return (p.reshape(-1, 2) - self.img).ravel(), J


def _stack(views: list, x: np.ndarray, turn: Optional[np.ndarray] = None) -> tuple:
    parts = [v.residual(x, v.obj if turn is None else v.obj @ turn.T) for v in views]
    return np.concatenate([p[0] for p in parts]), np.vstack([p[1] for p in parts])


def _refine(views: list, T0: np.ndarray) -> Optional[tuple]:
    """Robust fit from one start. Returns (cost, T_C0_Q) or None if the cube ends behind the lens."""
    x0 = np.r_[cv2.Rodrigues(T0[:3, :3])[0].ravel(), T0[:3, 3]]
    fit = least_squares(lambda x: _stack(views, x)[0], x0, jac=lambda x: _stack(views, x)[1],
                        loss="soft_l1", f_scale=limits.ROBUST_SCALE_PX, max_nfev=60,
                        x_scale=[0.1, 0.1, 0.1, 0.05, 0.05, 0.05])
    T = geom.make(cv2.Rodrigues(fit.x[:3])[0], fit.x[3:])
    for v in views:
        p = v.obj @ T[:3, :3].T + T[:3, 3]
        if v.ext is not None:
            R = cv2.Rodrigues(v.ext[0])[0]
            p = p @ R.T + v.ext[1].ravel()
        if not (p[:, 2] > 0).all():
            return None
    return float(fit.cost), T


def _sqpnp(obj, img, K, D) -> list:
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_SQPNP)
    return [geom.make(cv2.Rodrigues(rvec)[0], tvec)] if ok else []


def _ippe(corners, side_m, T_Q_M, K, D) -> list:
    """Both poses of one square marker, as T_Cam_Q."""
    n, rvecs, tvecs, _ = cv2.solvePnPGeneric(marker_corners(side_m), corners, K, D,
                                             flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return [geom.make(cv2.Rodrigues(rvecs[i])[0], tvecs[i]) @ geom.inv(T_Q_M) for i in range(n)]


def _points(rig: Rig, hand: str, corners: dict) -> tuple:
    obj, img = [], []
    for i, c in sorted(corners.items()):
        T = rig.T_Q_M(hand, i)
        obj.append(marker_corners(rig.side_m(i)) @ T[:3, :3].T + T[:3, 3])
        img.append(c)
    return np.vstack(obj), np.vstack(img)


def _starts(rig, hand, corners, K, D) -> list:
    """Start poses T_Cam_Q for one eye."""
    if len(corners) >= 2:
        return _sqpnp(*_points(rig, hand, corners), K, D)
    out = []
    for i, c in corners.items():
        out += _ippe(c, rig.side_m(i), rig.T_Q_M(hand, i), K, D)
    return out


def _single_eye(rig, hand, corners, K, D) -> Optional[np.ndarray]:
    if len(corners) < 2:
        return None
    view = _View(K, D, None, *_points(rig, hand, corners))
    fits = [f for f in (_refine([view], T) for T in _starts(rig, hand, corners, K, D)) if f]
    return min(fits, key=lambda f: f[0])[1] if fits else None


def _depth_ratio(rig, stereo, hand, left, right, T_left) -> Optional[float]:
    """Mean depth of the triangulated corners / mean depth of the same corners from the left-eye
    pose, minus 1. Only with two or more markers seen by both eyes."""
    both = sorted(set(left) & set(right))
    if len(both) < 2 or T_left is None:
        return None
    a = np.vstack([left[i] for i in both])
    b = np.vstack([right[i] for i in both])
    ua = cv2.undistortPoints(a[:, None], stereo.K0, stereo.D0)[:, 0]
    ub = cv2.undistortPoints(b[:, None], stereo.K1, stereo.D1)[:, 0]
    X = cv2.triangulatePoints(np.eye(3, 4), stereo.T_C1_C0[:3], ua.T, ub.T)
    obj = _points(rig, hand, {i: left[i] for i in both})[0]
    pose_z = obj @ T_left[2, :3] + T_left[2, 3]
    return float(np.mean(X[2] / X[3]) / np.mean(pose_z) - 1)


def _own(corners: dict, found: Optional[Found]) -> dict:
    """The markers of one eye whose edges were measured on their own. Corners that did not come
    from find_markers have no `how` and count as measured."""
    return {i: c for i, c in corners.items() if found.how.get(i, "own") == "own"}


def solve_cube(rig: Rig, stereo: Stereo, hand: str, left: Optional[Found],
               right: Optional[Found] = None) -> CubePose:
    """Pose of one hand's cube from both eyes (right=None: left eye only)."""
    mine = set(rig.ids(hand))
    L = {i: c for i, c in (left.corners.items() if left else ()) if i in mine}
    R = {i: c for i, c in (right.corners.items() if right else ()) if i in mine}
    seen = sorted(set(L) | set(R))
    res = CubePose(hand=hand, ids=seen, n_markers=len(seen), n_eyes=bool(L) + bool(R))
    if mine & ((left.duplicates if left else set()) | (right.duplicates if right else set())):
        res.status = "duplicate_id"
        return res
    if not seen:
        return res

    # markers that got the shift of others only help out (SPEC 3.6)
    own_L, own_R = _own(L, left), _own(R, right)
    # one eye on its own (T_left, T_right, depth_ratio): the same rule inside that eye
    eye_L = own_L if len(own_L) >= 2 else L
    eye_R = own_R if len(own_R) >= 2 else R
    if len(set(own_L) | set(own_R)) >= 2:
        # SPEC? an ID measured in one eye only is used in that eye only
        L, R = own_L, own_R
    res.ids = sorted(set(L) | set(R))
    res.left_out = sorted(set(seen) - set(res.ids))
    res.n_markers, res.n_eyes = len(res.ids), bool(L) + bool(R)

    views, starts = [], []
    eyes = ((L, stereo.K0, stereo.D0, None), (R, stereo.K1, stereo.D1, stereo.T_C1_C0))
    many = max(len(L), len(R)) >= 2
    for corners, K, D, T in eyes:
        if not corners:
            continue
        views.append(_View(K, D, T, *_points(rig, hand, corners)))
        if many and len(corners) < 2:
            continue  # the other eye gives a better start
        for T0 in _starts(rig, hand, corners, K, D):
            starts.append(T0 if T is None else geom.inv(T) @ T0)
    res.T_left = _single_eye(rig, hand, eye_L, stereo.K0, stereo.D0)
    res.T_right = _single_eye(rig, hand, eye_R, stereo.K1, stereo.D1)
    res.depth_ratio = _depth_ratio(rig, stereo, hand, eye_L, eye_R, res.T_left)

    fits = sorted((f for f in (_refine(views, T0) for T0 in starts) if f), key=lambda f: f[0])
    if not fits:
        return res
    T = fits[0][1]
    r = _stack(views, np.r_[cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3]])[0]
    res.rms_px = float(np.sqrt(np.mean(r ** 2)))
    ambiguous = False
    if res.n_markers == 1:
        # the second answer: the best other minimum (clearly away from the best one)
        for _, other in fits[1:]:
            d, a = geom.pose_error(T, other)
            if d > limits.OTHER_SOLUTION_M or a > np.radians(limits.OTHER_SOLUTION_DEG):
                r2 = _stack(views, np.r_[cv2.Rodrigues(other[:3, :3])[0].ravel(), other[:3, 3]])[0]
                res.alt_ratio = float(np.sqrt(np.mean(r2 ** 2)) / max(res.rms_px, 1e-9))
                ambiguous = res.alt_ratio < limits.AMBIGUOUS_RATIO
                break
        # SPEC? if every start ends in the same minimum there is no second answer: not ambiguous
        ambiguous = ambiguous or res.n_eyes == 1
    if ambiguous:
        res.status = "ambiguous"
        return res
    res.T_C_Q = T

    # sigma: derivative by a small turn about the cube origin and a shift of that origin
    r, J = _stack(views, np.r_[0.0, 0, 0, T[:3, 3]], turn=T[:3, :3])
    noise = max(limits.SIGMA_MIN_PX, float(np.sqrt(np.sum(r ** 2) / (len(r) - 6))))
    cov = noise ** 2 * np.linalg.pinv(J.T @ J)
    res.sigma_deg = float(np.degrees(np.sqrt(np.trace(cov[:3, :3]))))
    res.sigma_mm = float(1000 * np.sqrt(np.trace(cov[3:, 3:])))
    if res.rms_px > limits.HIGH_ERROR_PX:
        res.status = "high_error"
    else:
        res.status = "one_marker" if res.n_markers == 1 else "ok"
    return res
