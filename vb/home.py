"""Still stretches of a tracker and the "home" rule of SPEC 5.6, one place for check_still.py,
calib_offsets.py and compare.py.

Speed (SPEC 5.8) = difference of two 0.25 s means, 0.5 s apart, divided by 0.5 s. All times are
in the unit of the track: PC clock microseconds.
"""
from typing import List, Tuple

import numpy as np

from . import geom, limits
from .stop import Stop


def still_runs(t_us, T, ok, max_m_s: float, max_rad_s: float) -> List[Tuple[int, int]]:
    """(first, last) sample index of every run in which the speed stays below both limits.

    t_us must increase; T is (n, 4, 4); samples with ok False are left out of the means. A sample
    counts as still only if both 0.25 s windows are at least half filled, so a drop-out ends the run.
    Because of the windows a run is about 0.75 s shorter than the real hold.
    """
    t = np.asarray(t_us, float) / 1e6
    T = np.asarray(T, float)
    ok = np.asarray(ok, bool) & np.isfinite(T).all(axis=(1, 2))
    if len(t) < 3 or ok.sum() < 3:
        return []
    half_apart = limits.STILL_POSE_APART_S / 2
    half_mean = limits.STILL_POSE_MEAN_S / 2
    values = np.where(ok[:, None], np.nan_to_num(T[:, :3, :]).reshape(len(t), 12), 0.0)
    total = np.vstack([np.zeros(12), np.cumsum(values, axis=0)])
    count = np.r_[0, np.cumsum(ok)]
    typical = np.median(np.diff(t[ok]))
    need = max(1, int(0.5 * limits.STILL_POSE_MEAN_S / typical))

    def window(centre):
        a = np.searchsorted(t, centre - half_mean, side="left")
        b = np.searchsorted(t, centre + half_mean, side="right")
        n = count[b] - count[a]
        return (total[b] - total[a]) / np.maximum(n, 1)[:, None], n >= need

    early, has_early = window(t - half_apart)
    late, has_late = window(t + half_apart)
    inside = (t - half_apart - half_mean >= t[0]) & (t + half_apart + half_mean <= t[-1])
    good = inside & has_early & has_late
    still = np.zeros(len(t), bool)
    i = np.flatnonzero(good)
    if len(i):
        A, B = early[i].reshape(-1, 3, 4), late[i].reshape(-1, 3, 4)
        shift = np.linalg.norm(B[:, :, 3] - A[:, :, 3], axis=1)
        # nearest rotations of the two mean matrices, then the angle between them
        Ua, _, Va = np.linalg.svd(A[:, :, :3])
        Ub, _, Vb = np.linalg.svd(B[:, :, :3])
        Ra, Rb = Ua @ Va, Ub @ Vb
        cos = (np.einsum("nij,nij->n", Ra, Rb) - 1) / 2
        turn = np.arccos(np.clip(cos, -1, 1))
        still[i] = ((shift / limits.STILL_POSE_APART_S < max_m_s)
                    & (turn / limits.STILL_POSE_APART_S < max_rad_s))
    edges = np.flatnonzero(np.diff(np.r_[0, still.astype(int), 0]))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


def find_home(vive_track, first_burst_us: float, last_burst_us: float):
    """((t0, t1), (t0, t1)) in PC microseconds: home before the start burst and after the end burst.

    first_burst_us = start of the start burst, last_burst_us = end of the end burst (the "start"
    of the first and the "end" of the last entry of the bursts). Home is a still stretch of 3 s or
    more inside the 8 s before / after; if there are several, the one nearest to the burst. The
    windows are cut to those 8 s. Stop home_missing. Uses the stand's still limits: the gripper
    lies or is held in home in both stages.
    """
    # SPEC? 5.6 gives no still limit of its own for home; the stand limits of 5.8 are used
    runs = still_runs(vive_track.t_us, vive_track.T_W_X, vive_track.ok,
                      limits.STILL_POSE_STAND_M_S, np.radians(limits.STILL_POSE_STAND_DEG_S))
    t = vive_track.t_us
    reach = limits.HOME_WINDOW_S * 1e6
    found = []
    for lo, hi, nearest, side in ((first_burst_us - reach, first_burst_us, -1, "before the first twists"),
                                  (last_burst_us, last_burst_us + reach, 0, "after the last twists")):
        stretches = [(max(t[a], lo), min(t[b], hi)) for a, b in runs]
        stretches = [(float(a), float(b)) for a, b in stretches if b - a >= limits.HOME_STILL_S * 1e6]
        if not stretches:
            raise Stop("home_missing", f"the gripper was not still for {limits.HOME_STILL_S:.0f} s within "
                                       f"{limits.HOME_WINDOW_S:.0f} s {side}. Hold it in home for 5 s, "
                                       "before and after, and record the take again.")
        found.append(stretches[nearest])
    return found[0], found[1]


def mean_in_window(vive_track, window) -> np.ndarray:
    """Mean tracker pose T_W_G over the ok samples of a window (t0, t1) in PC microseconds."""
    pick = vive_track.ok & (vive_track.t_us >= window[0]) & (vive_track.t_us <= window[1])
    return geom.mean_pose(vive_track.T_W_X[pick])


def home_shift(vive_track, windows) -> Tuple[float, float]:
    """(metres, radians) from home at the start to home at the end, of the tracker frame."""
    # SPEC? measured at the tracker origin, as the placement test (check_still.py) has to
    A, B = (mean_in_window(vive_track, w) for w in windows)
    d = float(np.linalg.norm(B[:3, 3] - A[:3, 3]))
    return d, geom.pose_error(A, B)[1]
