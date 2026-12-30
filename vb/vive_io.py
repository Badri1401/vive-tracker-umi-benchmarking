"""Reading a Vive log folder (SPEC 3.5 and 4.2). Times in microseconds on the PC clock, poses in
the Vive world turned to z up (metres). Never imported by the cube side."""
import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
from tqdm import tqdm

from . import geom, limits
from .rig import Rig
from .stop import Stop

ROLES = ("right", "left", "head", "reference")
COLUMNS = (["poll", "t_pc_ns", "call_us", "dev", "connected", "valid", "result", "activity"]
           + [f"m{r}{c}" for r in range(3) for c in range(4)] + ["vx", "vy", "vz", "wx", "wy", "wz"])


@dataclass
class Track:
    """One tracker: t_us (n), T_W_X (n, 4, 4; NaN where not ok), ok (n)."""
    serial: str
    t_us: np.ndarray
    T_W_X: np.ndarray
    ok: np.ndarray
    dropped_slow: int = 0     # rows dropped because the call took too long
    frozen_runs: int = 0      # times the pose stood still bit for bit
    frozen_not_ok: int = 0    # samples set not ok for that
    pauses: int = 0           # gaps longer than the interpolation allows
    longest_gap_s: float = 0.0


class Vive:
    """vive["right"] gives a Track; stop role_missing / rig_field if there is none."""

    def __init__(self):
        self.folder: Optional[Path] = None
        self.meta: dict = {}
        self.roles: dict = {}
        self.rig_serials: dict = {}
        self.stations: dict = {}       # serial -> T_W_S, median of the first 5 s
        self.universe_id = None
        self.zero_pose = None
        self.clock_name = None
        self.clock_step_ns = None
        self.warnings: list = []
        self.bad_lines = 0

    def __contains__(self, role: str) -> bool:
        return role in self.roles

    def __getitem__(self, role: str) -> Track:
        if role in self.roles:
            return self.roles[role]
        if self.rig_serials.get(role) is None:
            raise Stop("rig_field", f"{role}.tracker_serial in rig.json is null. "
                                    "Run log_vive.py --list and fill it in.")
        raise Stop("role_missing", f"the {role} tracker {self.rig_serials[role]} is not in the log "
                                   f"{self.folder}. Switch it on and record again.")

    def world(self) -> dict:
        """What same_world compares, ready for JSON."""
        return {"universe_id": self.universe_id,
                "stations": {s: T.tolist() for s, T in self.stations.items()}}


def _read_csv(path: Path, code: str) -> tuple:
    """(rows x 26 array, number of broken lines). The last line can be cut when a logger dies."""
    if not path.is_file():
        raise Stop(code, f"{path} is missing. Give the whole log folder of log_vive.py.")
    good, bad = [], 0
    with open(path) as f:
        header = f.readline().strip().split(",")
        if [h.strip() for h in header] != COLUMNS:
            raise Stop(code, f"{path} has other columns than SPEC 4.2. Record with this log_vive.py.")
        big = os.path.getsize(path) > 5_000_000
        for line in tqdm(f, desc=path.name, unit=" rows", disable=not big):
            parts = line.split(",")
            try:
                if len(parts) != len(COLUMNS) or not line.endswith("\n"):
                    raise ValueError
                good.append(np.array(parts, float))
            except ValueError:
                bad += 1
    return np.array(good).reshape(-1, len(COLUMNS)), bad


def _poses(rows: np.ndarray) -> np.ndarray:
    """T_W_X = make(YUP_TO_ZUP, 0) @ M for every row."""
    M = np.tile(np.eye(4), (len(rows), 1, 1))
    M[:, :3, :] = rows[:, 8:20].reshape(-1, 3, 4)
    return geom.make(geom.YUP_TO_ZUP, 0) @ M


def _valid(rows: np.ndarray) -> np.ndarray:
    return (rows[:, 4] == 1) & (rows[:, 5] == 1) & (rows[:, 6] == 200) & np.isfinite(rows[:, 8:20]).all(1)


def _mark_frozen(track: Track, raw: np.ndarray) -> None:
    """A valid pose repeated bit for bit for too long. Not ok only if the tracker was moving."""
    t = track.t_us / 1e6
    same = np.all(raw[1:] == raw[:-1], axis=1) & track.ok[1:] & track.ok[:-1]
    edges = np.flatnonzero(np.diff(np.r_[0, same.astype(int), 0]))
    pos = track.T_W_X[:, :3, 3]
    for a, b in zip(edges[::2], edges[1::2]):   # samples a..b show the same pose
        if t[b] - t[a] <= limits.VIVE_FROZEN_S:
            continue
        track.frozen_runs += 1
        k = np.searchsorted(t, t[a] - limits.VIVE_SPEED_BEFORE_S)
        while k < a and not track.ok[k]:
            k += 1
        if k < a and np.linalg.norm(pos[a] - pos[k]) / (t[a] - t[k]) > limits.VIVE_FROZEN_SPEED_M_S:
            track.ok[a + 1:b + 1] = False
            track.frozen_not_ok += int(b - a)


def _track(serial: str, rows: np.ndarray) -> Track:
    slow = rows[:, 2] > limits.VIVE_MAX_CALL_US
    rows = rows[~slow]
    t_ns = rows[:, 1]
    rows = rows[np.r_[True, t_ns[1:] > np.maximum.accumulate(t_ns)[:-1]][:len(rows)]]
    track = Track(serial, rows[:, 1] / 1000.0, _poses(rows), _valid(rows), int(slow.sum()))
    gaps = np.diff(track.t_us) / 1e6
    track.pauses = int(np.sum(gaps > limits.VIVE_MAX_GAP_S))
    track.longest_gap_s = float(gaps.max()) if len(gaps) else 0.0
    if len(rows):
        _mark_frozen(track, rows[:, 8:20])
    track.T_W_X[~track.ok] = np.nan
    return track


def _median_pose(T: np.ndarray) -> np.ndarray:
    M = geom.mean_pose(T)
    M[:3, 3] = np.median(T[:, :3, 3], axis=0)
    return M


def _far(A: np.ndarray, B: np.ndarray, pos_m: float, rot_deg: float) -> Optional[str]:
    d, a = geom.pose_error(A, B)
    if d > pos_m or np.degrees(a) > rot_deg:
        return f"{1000 * d:.1f} mm and {np.degrees(a):.2f} deg"
    return None


def _stations(rows: np.ndarray, devices: dict) -> dict:
    """serial -> median of the first 5 s; stop world_moved if a later second differs."""
    out = {}
    if not len(rows):
        return out
    start = rows[:, 1].min()
    for dev in np.unique(rows[:, 3]):
        r = rows[(rows[:, 3] == dev) & _valid(rows)]
        if not len(r):
            continue
        serial = devices.get(int(dev))
        if serial is None:
            raise Stop("world_moved", f"stations.csv has device {int(dev)}, which vive.json does not list.")
        t = (r[:, 1] - start) / 1e9
        T = _poses(r)
        ref = _median_pose(T[t <= t[0] + limits.WORLD_FIRST_S])
        for k in range(len(T)):
            how = _far(ref, T[k], limits.STATION_POS_M, limits.STATION_ROT_DEG)
            if how:
                raise Stop("world_moved", f"base station {serial} moved by {how} at {t[k]:.0f} s of the "
                                          "log. Fix the station and record again.")
        out[serial] = ref
    return out


def load_vive(folder, rig: Rig) -> Vive:
    """Folder with vive.csv, stations.csv, vive.json. Roles are matched by the serials of rig.json."""
    folder = Path(folder)
    try:
        meta = json.loads((folder / "vive.json").read_text())
        devices = {int(d["dev"]): str(d["serial"]) for d in meta["devices"]}
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise Stop("role_missing", f"{folder / 'vive.json'} cannot be read or has no device list ({err}). "
                                   "Give the whole log folder of log_vive.py.")
    if rig.serials["right"] is None and rig.serials["left"] is None:
        raise Stop("rig_field", "right.tracker_serial and left.tracker_serial in rig.json are null. "
                                "Run log_vive.py --list and fill them in.")
    v = Vive()
    v.folder, v.meta, v.rig_serials = folder, meta, dict(rig.serials)
    # SPEC? the key names of vive.json are not fixed in SPEC 4.2; these are the ones used here
    v.universe_id = meta.get("universe_id")
    v.zero_pose = meta.get("zero_pose")
    v.clock_name = meta.get("clock")
    v.clock_step_ns = meta.get("clock_step_ns")

    rows, v.bad_lines = _read_csv(folder / "vive.csv", "role_missing")
    for role in ROLES:
        devs = [d for d, s in devices.items() if s == rig.serials[role]]
        mine = rows[np.isin(rows[:, 3], devs)]
        if len(mine):
            v.roles[role] = tr = _track(rig.serials[role], mine)
            if tr.frozen_runs:
                v.warnings.append(f"{role}: pose frozen {tr.frozen_runs} times, {tr.frozen_not_ok} samples not used")
            if tr.dropped_slow:
                v.warnings.append(f"{role}: {tr.dropped_slow} rows dropped, call above {limits.VIVE_MAX_CALL_US:.0f} us")
            if tr.pauses:
                v.warnings.append(f"{role}: {tr.pauses} pauses, longest {tr.longest_gap_s:.3f} s")
    # SPEC? a take may have one hand only, so a role stops the run when it is asked for
    if "right" not in v.roles and "left" not in v.roles:
        raise Stop("role_missing", f"neither hand tracker of rig.json is in {folder}. "
                                   "Check the serials with log_vive.py --list.")
    if v.bad_lines:
        v.warnings.append(f"vive.csv: {v.bad_lines} broken lines left out")
    station_rows, _ = _read_csv(folder / "stations.csv", "world_moved")
    v.stations = _stations(station_rows, devices)
    for text in v.warnings:
        warnings.warn(f"{folder.name}: {text}")
    return v


def same_world(a, b) -> list:
    """a, b: Vive objects or their world() dictionaries. Returns the red lines for the report
    (empty = everything was compared). "Not known" is not "moved": whether SteamVR gives a universe
    ID and station poses without a headset is not known. Stop world_moved if they differ, or if
    one of the two has a value the other one has not."""
    wa = a.world() if isinstance(a, Vive) else a
    wb = b.world() if isinstance(b, Vive) else b
    red = []
    ua, ub = wa["universe_id"], wb["universe_id"]
    if ua is None and ub is None:
        red.append("universe ID not checked")
    elif ua != ub:
        raise Stop("world_moved", f"universe ID {ua} against {ub}. "
                                  "Calibrate and record in the same SteamVR world.")
    A = {s: np.asarray(T, float) for s, T in wa["stations"].items()}
    B = {s: np.asarray(T, float) for s, T in wb["stations"].items()}
    if not A and not B:
        red.append("stations not checked, only home, board and reference tracker protect this take")
        return red
    common = sorted(set(A) & set(B))
    if not common:
        raise Stop("world_moved", f"no base station is seen in both logs ({sorted(A)} against {sorted(B)}), "
                                  "so the world cannot be compared. Record both with the same stations.")
    limit = (limits.STATION_POS_M, limits.STATION_ROT_DEG)
    for s in common:
        how = _far(A[s], B[s], *limit)
        if how:
            raise Stop("world_moved", f"base station {s} is {how} from where it was. Calibrate again.")
        for o in common:
            if o != s:
                how = _far(geom.inv(A[o]) @ A[s], geom.inv(B[o]) @ B[s], *limit)
                if how:
                    raise Stop("world_moved", f"base station {s} moved by {how} against {o}. Calibrate again.")
    return red


class ReferenceMotion(NamedTuple):
    shift_m: float       # largest shift of a 1 s median
    turn_rad: float      # largest turn of a 1 s median
    shift_at_s: float    # seconds from the start of the tracker's log
    turn_at_s: float
    red: bool            # above 1.5 mm or 0.3 degrees
    first_red_s: Optional[float]


def reference_motion(vive: Vive) -> Optional[ReferenceMotion]:
    """Motion of the reference tracker against the median of its first 5 s; None without one."""
    if "reference" not in vive.roles:
        return None
    tr = vive.roles["reference"]
    if not tr.ok.any():
        return None
    t = (tr.t_us[tr.ok] - tr.t_us[0]) / 1e6
    T = tr.T_W_X[tr.ok]
    ref = _median_pose(T[t <= t[0] + limits.WORLD_FIRST_S])
    shift, turn, at, first = 0.0, 0.0, [0.0, 0.0], None
    for second in np.unique(np.floor(t)):
        d, a = geom.pose_error(ref, _median_pose(T[np.floor(t) == second]))
        if d > shift:
            shift, at[0] = d, float(second)
        if a > turn:
            turn, at[1] = a, float(second)
        if first is None and (d > limits.REFERENCE_POS_M or np.degrees(a) > limits.REFERENCE_ROT_DEG):
            first = float(second)
    return ReferenceMotion(shift, turn, at[0], at[1], first is not None, first)
