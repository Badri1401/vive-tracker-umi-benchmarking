"""Poses. T_A_B is the pose of B seen from A: p_A = T_A_B @ p_B. Quaternions are x, y, z, w.
Lengths in metres, angles in radians."""
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

# the Vive world has y up, ours has z up: (x, y, z) -> (x, -z, y)
YUP_TO_ZUP = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])


def make(R: np.ndarray, t) -> np.ndarray:
    """4x4 pose from a 3x3 rotation and a translation (3 numbers, or 0)."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.zeros(3) + np.ravel(t)
    return T


def inv(T: np.ndarray) -> np.ndarray:
    """Inverse of a pose: T_A_B -> T_B_A."""
    R = T[:3, :3]
    return make(R.T, -R.T @ T[:3, 3])


def exp_so3(w) -> np.ndarray:
    """Rotation vector (rad) -> 3x3 rotation."""
    return Rotation.from_rotvec(np.asarray(w, float)).as_matrix()


def log_so3(R: np.ndarray) -> np.ndarray:
    """3x3 rotation -> rotation vector (rad), length 0 to pi."""
    return Rotation.from_matrix(R).as_rotvec()


def quat_from_R(R: np.ndarray) -> np.ndarray:
    """3x3 rotation -> quaternion x, y, z, w with w >= 0."""
    q = Rotation.from_matrix(R).as_quat()
    return -q if q[3] < 0 else q


def R_from_quat(q) -> np.ndarray:
    """Quaternion x, y, z, w (any length above 0) -> 3x3 rotation."""
    return Rotation.from_quat(np.asarray(q, float)).as_matrix()


def pose_error(A: np.ndarray, B: np.ndarray) -> Tuple[float, float]:
    """(metres, radians) of inv(A) @ B."""
    D = inv(A) @ B
    return float(np.linalg.norm(D[:3, 3])), float(np.linalg.norm(log_so3(D[:3, :3])))


def mean_pose(poses: Sequence[np.ndarray], weights: Optional[Sequence[float]] = None) -> np.ndarray:
    """Mean pose: mean position; rotation = nearest rotation (SVD) to the mean matrix."""
    T = np.asarray(poses, float)
    if len(T) == 0:
        raise ValueError("mean_pose needs at least one pose")
    M = np.average(T, axis=0, weights=weights)
    U, _, Vt = np.linalg.svd(M[:3, :3])
    U[:, 2] *= np.sign(np.linalg.det(U @ Vt))
    return make(U @ Vt, M[:3, 3])


def interp_poses(t, T, ok, t_new, max_gap: float) -> Tuple[np.ndarray, np.ndarray]:
    """Poses at the times t_new: position linear, rotation slerp.

    t must increase; t, t_new and max_gap share one unit. Not ok (pose = NaN) when a neighbour
    is not ok, the neighbours are further apart than max_gap, or t_new is outside the range.
    A t_new that hits a sample exactly needs only that sample.
    """
    t = np.asarray(t, float)
    T = np.asarray(T, float)
    ok = np.asarray(ok, bool)
    t_new = np.atleast_1d(np.asarray(t_new, float))
    out = np.full((len(t_new), 4, 4), np.nan)
    if len(t) == 0:
        return out, np.zeros(len(t_new), bool)
    hi = np.searchsorted(t, t_new, side="left").clip(0, len(t) - 1)
    exact = t[hi] == t_new
    lo = np.where(exact, hi, hi - 1)
    inside = (t_new >= t[0]) & (t_new <= t[-1])
    lo = lo.clip(0, len(t) - 1)
    span = t[hi] - t[lo]
    good = inside & ok[lo] & ok[hi] & (span <= max_gap)
    i, j = lo[good], hi[good]
    if len(i) == 0:
        return out, good
    f = np.divide(t_new[good] - t[i], span[good], out=np.zeros(len(i)), where=span[good] > 0)
    Ri = Rotation.from_matrix(T[i, :3, :3])
    step = (Ri.inv() * Rotation.from_matrix(T[j, :3, :3])).as_rotvec()
    M = np.tile(np.eye(4), (len(i), 1, 1))
    M[:, :3, :3] = (Ri * Rotation.from_rotvec(step * f[:, None])).as_matrix()
    M[:, :3, 3] = T[i, :3, 3] * (1 - f[:, None]) + T[j, :3, 3] * f[:, None]
    out[good] = M
    return out, good


def turn_between(t, T, t0, t1) -> np.ndarray:
    """Turning speed (rad/s) = angle between the poses at t0 and t1, divided by t1 - t0.

    All times in seconds. Put NaN in the poses that are not measured: a window that needs one
    gives NaN. No gap limit: the caller must not leave such poses out of the list.
    """
    T = np.asarray(T, float)
    ok = np.isfinite(T).all(axis=(1, 2))
    t0 = np.atleast_1d(np.asarray(t0, float))
    t1 = np.atleast_1d(np.asarray(t1, float))
    A, a = interp_poses(t, T, ok, t0, np.inf)
    B, b = interp_poses(t, T, ok, t1, np.inf)
    out = np.full(len(t0), np.nan)
    good = a & b & (t1 > t0)
    if good.any():
        turn = Rotation.from_matrix(A[good, :3, :3]).inv() * Rotation.from_matrix(B[good, :3, :3])
        out[good] = turn.magnitude() / (t1[good] - t0[good])
    return out
