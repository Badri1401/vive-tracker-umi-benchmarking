"""Made-up recordings with known truth (SPEC section 6). Second opinion: imports nothing from vb/.

    import fake
    take = fake.build("/tmp/x", "poses30", stage="stand", hands=("right",), stations=4, seed=1)
    python tests/fake.py --out /tmp/x --kind task --fault delay_15ms

See tests/FAKE.md for the plan kinds, the fault switches and truth.json.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import struct
import subprocess
import zlib
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial.transform import Rotation as Rot
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
FRAMES_FILE = PROJECT / "design" / "frames_V11.json"
VIVE_CAD_FILE = PROJECT / "design" / "frames_vive.json"

# ------------------------------------------------------------------ fixed facts
YUP_TO_ZUP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
SIZE = (1920, 1200)                      # one eye
PERIOD = 1.0 / 30.0
GRID = 1000.0                            # truth trajectories are sampled at this rate
POLL_RATE = 250.0
LEAD = 5.0                               # logger starts this long before the camera and stops this long after
STILL_ERROR = {4: (0.171e-3, 0.220), 2: (0.435e-3, 0.460)}   # per axis: m, deg (SPEC 6)
SHAKE = (0.05e-3, 0.06)                  # per axis and sample: m, deg
CUBE_PX = 0.2                            # corner noise of the `poses` output
CAMERA_SERIAL = "ORS-FAKE01"
SERIALS = {"right": "LHR-FAKE000R", "left": "LHR-FAKE000L", "head": "LHR-FAKE000H",
           "reference": "LHR-FAKE000X"}
STATION_SERIALS = ["LHB-FAKE0001", "LHB-FAKE0002", "LHB-FAKE0003", "LHB-FAKE0004"]
BOARDS = {"A3": (45.0, 33.0), "A4": (30.0, 22.0)}            # square mm, marker mm; 8 x 6 squares
TIMING_COLUMNS = ("video_frame,host_ns,generation,sample_index,sensor_idx,side,vi_pipe,frame_id,"
                  "frame_pts_us,exposure_us,camera_sequence,format_version,valid_flags,"
                  "start_line_rx_pts_us,exposure_start_pts_us,firmware_timing_pts_us")
VIVE_COLUMNS = ("poll,t_pc_ns,call_us,dev,connected,valid,result,activity,"
                + ",".join(f"m{r}{c}" for r in range(3) for c in range(4)) + ",vx,vy,vz,wx,wy,wz")
CUBE_COLUMNS = ("video_frame,t_us,hand,status,ids,n_markers,n_eyes,rms_px,x,y,z,qx,qy,qz,qw,"
                "sigma_mm,sigma_deg,alt_ratio")
X265 = "pools=1:frame-threads=1:rc-lookahead=0:bframes=0:ref=1"

KINDS = ("poses30", "test20", "task", "ruler", "refit", "axes", "placements", "home", "still",
         "bar", "layout", "board", "clip")

# name -> what it does. The SPEC section 6 row of each one is in FAKE.md.
FAULTS = {
    "encrypted": "only .srx files in the session",
    "gap_start": "5.7 s of flag-3 rows, then a hole of 3.2 s, start burst inside",
    "gap_middle": "hole after the middle, times one picture off afterwards",
    "double_row": "two timing rows pairs for one picture",
    "fewer_pictures": "video holds 3 pictures fewer than the timing file",
    "crc": "one byte of stereo_calibration.bin changed",
    "version": "calibration file version 7 (CRC correct)",
    "lens_up": "right lens turned 0.5 deg up against its file",
    "lens_side_plus": "right lens turned +0.1 deg sideways, blur 0.9 px",
    "lens_side_minus": "right lens turned -0.1 deg sideways, blur 0.9 px",
    "overexposed": "clipped white and gamma 2.2, blur 0.9 px",
    "halves_swapped": "right eye in the first half",
    "same_id": "one sticker of the left cube carries the ID of the right cube",
    "wrong_face": "two stickers of the right cube exchanged",
    "marker_40mm": "real marker side 40 mm, rig.json says 38",
    "focal_1pct": "real focal length 1 % larger than in the file",
    "board_no_corner": "board never in the top left corner cell",
    "board_few_places": "60 pictures from only 12 places",
    "square_1pct": "truth.typed.square_mm is 1 % wrong",
    "lens_centre_test": "lens centre 10 px off in the test clip",
    "tracker_90": "tracker frame turned by 90 deg",
    "serials_swapped": "rig.json has right and left serials exchanged",
    "one_axis": "calibration poses turned about one axis only",
    "mixed_stereo": "cube.json names another stereo file",
    "cad_layout": "cube read with CAD places, not with the layout",
    "factory": "cube read with the factory file",
    "other_camera": "head_camera file belongs to another camera",
    "reused": "take is a byte copy of the take in reuse_of",
    "vive_late": "Vive log starts 15 s late",
    "vive_other_take": "Vive log of another take",
    "equal_bursts": "three equal bursts",
    "no_middle_burst": "middle burst missing",
    "delay_jump": "Vive delay jumps by 10 ms before the middle burst",
    "delay_15ms": "Vive always 15 ms late",
    "delay_speed": "Vive delay grows with speed (40 ms per m/s, at most 30 ms)",
    "clock_coarse": "PC clock steps of 15.6 ms",
    "vive_gaps": "polling pause of 200 ms, drop-outs, frozen pose",
    "station_moved": "one station 5 mm from its place in stand.json",
    "station_pushed": "one station pushed 20 mm in the middle of the log",
    "knock": "one station 20 mm aside for the middle third of the log (kind still, 90 s)",
    "laser_spots": "bright spots in both pictures, as if the stations' lasers showed",
    "camera_moved": "camera stand moved 5 mm",
    "no_board": "no board pose in cube.json and no board in the picture",
    "ruler_45": "ruler at 45 deg to the viewing axis",
    "ruler_missing_stop": "one ruler stop missing",
    "hold_broken": "one hold broken in two (8 mm step)",
    "hold_extra": "one hold more than announced",
    "axes_order": "pushes in the wrong order",
    "drift_150": "clock drift 150 ppm, take of 5 min",
    "home_moved": "end home 6 mm away from start home",
    "no_end_home": "no still home after the end burst",
    "wrong_pairing": "cube poses of the holds shifted by one hold",
    "polls_150": "150 polls/s",
    "serial_null": "rig.json right tracker serial is null",
    "no_head_tracker": "head log without the head tracker",
    "video_size": "video is 2560 x 800",
    "noise_4x": "Vive noise 4 times larger",
    "bar_delay": "the two trackers on the bar are 10 ms apart",
    "refit_5": "only 5 still stretches in the refit log",
    "placements_9": "only 9 placements",
    "unmeasured": "rig.json markers measured: false",
    "reference_shift": "reference tracker shifts 5 mm in the middle",
    "other_world": "another Vive world (universe ID and frame)",
    "head_serial_late": "rig.json of this take has head serial null",
}
VIDEO_ONLY = {"lens_up", "lens_side_plus", "lens_side_minus", "overexposed", "halves_swapped",
              "same_id", "wrong_face", "laser_spots"}


# ------------------------------------------------------------------ small geometry
def make(R, t=(0, 0, 0)):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def inv(T):
    """inverse of one pose or of a stack of poses"""
    T = np.asarray(T)
    out = np.zeros_like(T)
    Rt = np.swapaxes(T[..., :3, :3], -1, -2)
    out[..., :3, :3] = Rt
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", Rt, T[..., :3, 3])
    out[..., 3, 3] = 1
    return out


def stack(R, p):
    out = np.zeros((len(p), 4, 4))
    out[:, :3, :3], out[:, :3, 3], out[:, 3, 3] = R, p, 1
    return out


def from_mm(d):
    return make(Rot.from_quat(d["quaternion"]).as_matrix(), np.array(d["position"], float) / 1000.0)


def rng_for(*key):
    """the same key always gives the same numbers, on every computer"""
    digest = hashlib.sha256("|".join(map(str, key)).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "little"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def plain(o):
        if isinstance(o, (np.ndarray, np.generic)):
            return o.tolist()
        return str(o)

    path.write_text(json.dumps(obj, indent=1, default=plain))
    return path


# ------------------------------------------------------------------ the set-up (constants of the rig and room)
class Setup:
    """Everything that stays the same from take to take: truth of the rig, lenses and room."""

    def __init__(self, seed: int = 0):
        self.seed = seed
        r = rng_for("setup", seed)
        frames = json.loads(FRAMES_FILE.read_text())
        cad = json.loads(VIVE_CAD_FILE.read_text())["V11"]
        fib = frames["frames_in_base"]
        self.T_B_Q = from_mm(fib["cube"])
        self.T_Q_B = inv(self.T_B_Q)
        self.faces, self.T_Q_M_cad, self.T_Q_M, self.T_G_Q_cad, self.T_G_Q = {}, {}, {}, {}, {}
        for hand in ("right", "left"):
            ids = frames["marker_ids"][hand + "_gripper"]
            self.faces[hand] = {int(i): face for face, i in ids.items()}
            self.T_Q_M_cad[hand] = {i: self.T_Q_B @ from_mm(fib[f]) for i, f in self.faces[hand].items()}
            self.T_Q_M[hand] = {}
            for i, T in self.T_Q_M_cad[hand].items():          # stickers: up to 0.5 mm and 0.7 deg in the face
                a, rad = r.uniform(0, 2 * np.pi), r.uniform(0, 0.5e-3)
                d = make(Rot.from_euler("z", r.uniform(-0.7, 0.7), degrees=True).as_matrix(),
                         [rad * np.cos(a), rad * np.sin(a), 0])
                self.T_Q_M[hand][i] = T @ d
            self.T_G_Q_cad[hand] = inv(from_mm(cad[hand + "_gripper"]["tracker_in_cube"]))
            d = make(Rot.from_rotvec(_in_ball(r, np.radians(1.5))).as_matrix(), _in_ball(r, 2e-3))
            self.T_G_Q[hand] = self.T_G_Q_cad[hand] @ d
        # lenses of the made-up head camera: numbers of the size a real version 2 file has
        self.K0 = np.array([[651.62, 0, 940.73], [0, 651.11, 585.85], [0, 0, 1.0]])
        self.K1 = np.array([[649.61, 0, 948.39], [0, 649.35, 625.37], [0, 0, 1.0]])
        self.D0 = np.array([0.0459043, -0.02526212, -0.00068523, 0.00278119, 0.0])
        self.D1 = np.array([0.03965803, -0.02155775, -0.00055251, 0.00336276, 0.0])
        self.T_C1_C0 = make(Rot.from_rotvec([-0.0026, -0.0322, -0.0011]).as_matrix(),
                            [-0.0606, 0.00017, -0.00105])
        self.T_C0_IMU = make(np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]), [0.0283, -0.0046, -0.0073])
        # room: W is z-up, x to the wearer's right, y forward. Head camera looks forward and 40 deg down
        c, s = np.cos(np.radians(40)), np.sin(np.radians(40))
        R_W_C = np.column_stack([[1, 0, 0], [0, -s, -c], [0, c, -s]])
        self.T_W_C = make(R_W_C, np.array([0, 0, 1.40]) + _in_ball(r, 0.02))
        self.R_nat = R_W_C.T @ self.T_B_Q[:3, :3]               # cube in the camera, gripper held level
        self.T_H_C = make(Rot.from_euler("xyz", [100 + r.uniform(-5, 5), r.uniform(-8, 8), r.uniform(-8, 8)],
                                         degrees=True).as_matrix(), [0.02, -0.06, 0.04])
        self.table_z = 0.75
        # board frame = OpenCV CharucoBoard: origin at the top left corner, x right, y down on the print
        self.T_W_Board = make(np.diag([1.0, -1.0, -1.0]), [-0.55, 0.50, self.table_z + 0.004])
        self.T_W_S = {}
        for k, pos in enumerate(([-2.0, 2.0, 2.4], [2.0, 2.0, 2.4], [-2.0, -1.5, 2.4], [2.0, -1.5, 2.4])):
            z = np.array([0, 0.2, 1.0]) - pos
            z /= np.linalg.norm(z)
            x = np.cross([0, 0, 1], z)
            x /= np.linalg.norm(x)
            self.T_W_S[STATION_SERIALS[k]] = make(np.column_stack([x, np.cross(z, x), z]), pos)
        self.T_W_ref = self.T_W_C @ make(np.eye(3), [0.12, 0.05, -0.02])
        self.universe_id = 1000 + seed

    def T_C_Board(self, T_W_C=None):
        return inv(self.T_W_C if T_W_C is None else T_W_C) @ self.T_W_Board


def _in_ball(r, radius):
    v = r.normal(size=3)
    return v / np.linalg.norm(v) * radius * r.uniform(0.3, 1.0)


# ------------------------------------------------------------------ projection and visibility
def project(X, K, D):
    """OpenCV's 5-number lens model, for any stack of camera points"""
    k1, k2, p1, p2, k3 = D
    x, y = X[..., 0] / X[..., 2], X[..., 1] / X[..., 2]
    r2 = x * x + y * y
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]], axis=-1)


def square(side):
    s = side / 2
    return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], float)


def cube_points(T_Q_M, side):
    """ids and corners (n_faces, 4, 3) in the cube frame"""
    ids = sorted(T_Q_M)
    sq = square(side)
    return ids, np.array([sq @ T_Q_M[i][:3, :3].T + T_Q_M[i][:3, 3] for i in ids])


def visible_faces(T_C_Q, T_Q_M, side, K, D):
    """T_C_Q (n,4,4) -> bool (n, n_faces): face turned to the lens and all corners inside the picture"""
    ids, P = cube_points(T_Q_M, side)
    X = np.einsum("nij,fkj->nfki", T_C_Q[:, :3, :3], P) + T_C_Q[:, None, None, :3, 3]
    normal = np.einsum("nij,fj->nfi", T_C_Q[:, :3, :3], np.array([T_Q_M[i][:3, 2] for i in ids]))
    centre = X.mean(axis=2)
    cos = -(normal * centre).sum(-1) / np.linalg.norm(centre, axis=-1)
    px = project(X, K, D)
    inside = ((px[..., 0] > 20) & (px[..., 0] < SIZE[0] - 20) & (px[..., 1] > 20) & (px[..., 1] < SIZE[1] - 20))
    return (cos > 0.25) & inside.all(-1) & (X[..., 2] > 0.1).all(-1)


# ------------------------------------------------------------------ the script of a take
def seg(kind, dur, label="", **kw):
    return dict(type=kind, dur=float(dur), label=label, **kw)


class Script:
    """Segments in camera time. tau = 0 is the middle exposure of the first picture."""

    def __init__(self, start):
        self.t0, self.t = start, start
        self.segs, self.poses, self.key = [], {}, None

    def add(self, s):
        s["t0"], s["t1"] = self.t, self.t + s["dur"]
        self.t = s["t1"]
        self.segs.append(s)
        return s

    def still(self, dur, label="still", **kw):
        return self.add(seg("still", dur, label, **kw))

    def move(self, dur, key, label="move"):
        self.key = key
        return self.add(seg("move", dur, label, key=key))

    def twist(self, f, amp_deg=30.0, label="burst", axis=(1.0, 0.3, 0.0)):
        return self.add(seg("twist", 5.0 / f, label, f=f, amp=amp_deg, axis=axis))

    def wander(self, dur, label="task", speed=1.0, head=1.0):
        return self.add(seg("wander", dur, label, speed=speed, head=head))

    def until(self, tau, label="still"):
        if tau > self.t:
            self.still(tau - self.t, label)


def rest_pose(hand):
    return np.array([0.11 if hand == "right" else -0.11, 0.07, 0.47]), np.zeros(3)


def random_pose(r, setup, hand, turn=(30, 30, 30), previous=None):
    """a still pose with 2 or more markers in both eyes"""
    sign = 1 if hand == "right" else -1
    for _ in range(500):
        z = r.uniform(0.34, 0.62)
        p = np.array([sign * r.uniform(0.10, 0.34) * z, r.uniform(-0.22, 0.22) * z, z])
        rv = np.radians(r.uniform(-1, 1, 3) * np.array(turn, float))
        T = make(Rot.from_rotvec(rv).as_matrix() @ setup.R_nat, p)[None]
        right_eye = setup.T_C1_C0 @ T
        if (visible_faces(T, setup.T_Q_M[hand], 0.038, setup.K0, setup.D0).sum() < 2 or
                visible_faces(right_eye, setup.T_Q_M[hand], 0.038, setup.K1, setup.D1).sum() < 2):
            continue
        if previous is not None and np.linalg.norm(p - previous) < 0.03:
            continue
        return p, rv
    raise RuntimeError("no visible pose found")


def facing_rv(setup, hand, ids, p, roll_deg=0.0):
    """rotation that turns the mean normal of the given faces towards the lens"""
    n = sum(setup.T_Q_M[hand][i][:3, 2] for i in ids)
    n = setup.R_nat @ (n / np.linalg.norm(n))
    to_lens = -p / np.linalg.norm(p)
    axis = np.cross(n, to_lens)
    angle = np.arctan2(np.linalg.norm(axis), n @ to_lens)
    R = Rot.from_rotvec(axis / (np.linalg.norm(axis) + 1e-12) * angle)
    return (Rot.from_rotvec(to_lens * np.radians(roll_deg)) * R).as_rotvec()


def build_script(plan, setup):
    """-> Script with all poses. Times follow GUIDE.html, steps 10 and 11."""
    r = rng_for("script", setup.seed, plan["seed"], plan["kind"])
    kind, faults, hands = plan["kind"], plan["faults"], plan["hands"]
    sc = Script(-LEAD)
    for hand in ("right", "left"):
        sc.poses[hand] = {"rest": rest_pose(hand)}
        p, rv = rest_pose(hand)
        sc.poses[hand]["elsewhere"] = (p + np.array([0.02, -0.07, 0.05]), rv)

    def pose(key, fn):
        for hand in ("right", "left"):
            sc.poses[hand][key] = fn(hand)
        return key

    def shifted(base, d_base):
        """the rest pose moved by d_base, given in the gripper base frame"""
        R_C_B = setup.T_W_C[:3, :3].T
        return lambda hand: (sc.poses[hand][base][0] + R_C_B @ np.array(d_base, float), sc.poses[hand][base][1])

    freq = [2.0 if "equal_bursts" in faults else 2.0 + r.uniform(-0.2, 0.2) for _ in range(3)]

    def burst(k):
        if k == 1 and "no_middle_burst" in faults:
            sc.wander(5.0 / freq[1], "task", head=0.3)
        else:
            sc.twist(freq[k], label="burst")

    def opening(wait=20.0, home=5.0):
        """logger on, camera on, wait, home, first burst"""
        if "gap_start" in faults:                       # the user did not wait: the burst is in the bad start
            wait, home = 0.0, 3.0
        sc.key = "elsewhere"
        sc.until(2.0 if wait >= 18 else 0.0)
        if wait >= 18:
            sc.wander(wait - 4.0, "wait", speed=0.6)
            sc.move(2.0, "rest")
        else:
            sc.move(0.3, "rest")
        sc.still(home, "home")
        sc.move(0.6, "rest")
        burst(0)

    def closing():
        burst(2)
        sc.move(0.6, "rest")
        if "home_moved" in faults:
            pose("end_home", shifted("rest", [0.006, 0, 0]))
        else:
            pose("end_home", lambda h: sc.poses[h]["rest"])
        sc.move(0.6, "end_home")
        if "no_end_home" in faults:
            sc.wander(5.0, "after", speed=2.0)
        else:
            sc.still(5.0, "home")
        sc.wander(1.0, "after")

    if kind in ("poses30", "test20"):
        n = plan["n_poses"]
        opening()
        total = n + (1 if "hold_extra" in faults else 0)
        turn = (30, 0, 0) if "one_axis" in faults else (30, 30, 30)
        prev = {h: sc.poses[h]["rest"][0] for h in ("right", "left")}
        for i in range(total):
            key = f"hold{i}"
            for hand in ("right", "left"):
                sc.poses[hand][key] = random_pose(r, setup, hand, turn, prev[hand])
                prev[hand] = sc.poses[hand][key][0]
            sc.move(r.uniform(1.0, 1.3), key)
            if i == 3 and "hold_broken" in faults:
                sc.still(1.6, "hold", hold=i)
                pose("broken", lambda h: (sc.poses[h][key][0] + [0.008, 0, 0], sc.poses[h][key][1]))
                sc.move(0.3, "broken", "step")
                sc.still(1.6, "hold", hold=i)
            else:
                sc.still(2.0, "hold", hold=i)
            if i == total // 2 - 1:
                sc.move(0.8, "rest")
                burst(1)
        sc.move(1.0, "rest")
        closing()
    elif kind in ("task", "home"):
        total = plan["seconds"] or (60.0 if kind == "home" else 90.0)
        opening()
        half = max((total - sc.t - 20.0) / 2.0, 6.0)
        sc.wander(half)
        burst(1)
        sc.wander(half)
        closing()
    elif kind == "ruler":
        away = plan["direction"] == "away"
        angle = 45.0 if "ruler_45" in faults else (10.0 if away else 90.0)     # to the camera's z axis
        direction = np.array([np.sin(np.radians(angle)), 0, np.cos(np.radians(angle))])
        for hand, sign in (("right", 1), ("left", -1)):
            mid = np.array([sign * 0.02, 0.05, 0.47])
            jitter = r.normal(0, 0.15e-3, 12)
            for k in range(12):
                d = (k % 4) * 0.1 - 0.15 + jitter[k]
                sc.poses[hand][f"mark{k}"] = (mid + direction * d, np.zeros(3))
        sc.key = "elsewhere"
        sc.until(-1.0)                                   # 3 s and more still before the camera starts
        sc.wander(17.0, "wait", speed=0.6)
        sc.move(1.0, "rest")
        sc.still(4.0, "home")
        for k in range(12):
            if k == 6 and "ruler_missing_stop" in faults:
                continue
            sc.move(1.5 if k % 4 == 0 else 1.0, f"mark{k}")
            sc.still(2.0, "mark", mark=(k % 4) * 100)
        sc.move(1.5, "rest")
        sc.still(4.0, "home")
    elif kind == "axes":
        order = [[0, 1, 0], [1, 0, 0], [0, 0, 1]]        # fingertips, right, up, in base_link
        if "axes_order" in faults:
            order = [order[1], order[0], order[2]]
        start = np.array([0.0, 0.09, 0.42])
        for hand in ("right", "left"):
            sc.poses[hand]["start"] = (start + [0.03 if hand == "right" else -0.03, 0, 0], np.zeros(3))
        keys = ["start"]
        for i, d in enumerate(order):
            keys.append(pose(f"push{i}", shifted("start", 0.2 * np.array(d))))
            if i < 2:
                keys.append("start")
        sc.key = "elsewhere"
        sc.until(1.0)
        sc.wander(18.0, "wait", speed=0.6)
        sc.move(1.5, "start")
        sc.still(3.0, "place")
        for k in keys[1:]:
            sc.move(1.2, k, "push")
            sc.still(2.0, "place")
        sc.move(1.5, "elsewhere")
        sc.still(4.0, "after")
    elif kind == "placements":
        n = 9 if "placements_9" in faults else 10
        sc.key = "elsewhere"
        sc.until(-1.0)
        for i in range(n):
            d, a = r.normal(0, 0.2e-3, 3), np.radians(r.normal(0, 0.08, 3))
            pose(f"put{i}", lambda h: (sc.poses[h]["rest"][0] + d, a))
            pose(f"lift{i}", shifted("rest", [0, 0, 0.1]))
            sc.move(1.0, f"lift{i}")
            sc.move(1.0, f"put{i}")
            sc.still(4.0, "placement")
        sc.move(1.0, "lift0")
        sc.move(1.0, "elsewhere")
        sc.still(4.0, "after")
    elif kind == "refit":
        sc.key = "rest"
        n = 5 if "refit_5" in faults else 6
        sc.still(5.0, "refit", mount=0)
        for k in range(1, n):
            sc.still(3.0, "tracker_off", mount=k, off=True)
            sc.still(5.0, "refit", mount=k)
    elif kind == "still":
        sc.key = "rest"
        sc.still(plan["seconds"] or 600.0, "still")
    elif kind == "bar":
        sc.key = "rest"
        sc.still(2.0)
        sc.wander((plan["seconds"] or 60.0) - 4.0, "bar", speed=1.5)
        sc.still(2.0)
    elif kind == "clip":
        total = plan["seconds"] or 12.0
        sc = Script(0.0)
        for hand in ("right", "left"):
            sc.poses[hand] = {}
            prev = None
            for i in range(int(total / 2.0) + 2):
                sc.poses[hand][f"c{i}"] = random_pose(r, setup, hand, (30, 30, 30), prev)
                prev = sc.poses[hand][f"c{i}"][0]
        sc.key = "c0"
        i = 0
        while sc.t < total - 1e-9:
            i += 1
            sc.still(0.8, "hold")
            sc.move(1.2, f"c{i}")
        return sc
    elif kind == "layout":
        total = plan["seconds"] or 60.0
        sc = Script(0.0)
        for hand in ("right", "left"):
            f = {face: i for i, face in setup.faces[hand].items()}
            pairs = [("cube_back", "cube_top"), ("cube_back", "cube_left"), ("cube_top", "cube_left"),
                     ("cube_top", "cube_right"), ("cube_back", "cube_right"), ("cube_right", "cube_under"),
                     ("cube_back", "cube_under"), ("cube_left", "cube_under")]
            p = rest_pose(hand)[0] - [0, 0.03, 0.05]
            sc.poses[hand] = {}
            for i, (a, b) in enumerate(pairs):
                for j, roll in enumerate((-15.0, 15.0)):
                    q = p + [0, 0.02 * (j - 0.5), 0.03 * (j - 0.5)]
                    sc.poses[hand][f"l{2 * i + j}"] = (q, facing_rv(setup, hand, (f[a], f[b]), q, roll))
        sc.key = "l0"
        step = total / 16.0
        for i in range(16):
            sc.move(step * 0.5, f"l{i}", "turn")
            sc.still(step * 0.5, "hold")
        return sc
    else:
        raise ValueError(f"unknown plan kind {kind!r}")
    sc.until(sc.t + 0.5)
    return sc


def smooth_noise(r, n, sigma_s, rms):
    """3 columns of smooth noise with the given rms"""
    x = gaussian_filter1d(r.normal(size=(n, 3)), sigma_s * GRID, axis=0, mode="nearest")
    return x / (x.std(axis=0) + 1e-12) * rms


class Motion:
    """True trajectory of the cube in the nominal camera frame C0, and of the head, on a 1000/s grid"""

    def __init__(self, sc: Script, setup: Setup, plan, hands):
        self.t0 = sc.t0
        self.n = int(round((sc.t - sc.t0) * GRID)) + 1
        self.tau = sc.t0 + np.arange(self.n) / GRID
        self.p, self.rv = {}, {}
        head_p, head_rv = np.zeros((self.n, 3)), np.zeros((self.n, 3))
        head_on = plan["stage"] == "head"
        for hand in ("right", "left"):
            r = rng_for("motion", setup.seed, plan["seed"], plan["kind"], hand)
            p, rv = np.zeros((self.n, 3)), np.zeros((self.n, 3))
            first = sc.segs[0].get("key") or ("elsewhere" if "elsewhere" in sc.poses[hand] else None)
            if first is None:
                first = next(iter(sc.poses[hand]))
            if plan["kind"] in ("refit", "still", "bar"):
                first = "rest"
            cur_p, cur_rv = (np.array(v, float) for v in sc.poses[hand][first])
            used = hand in hands
            for s in sc.segs:
                a = int(round((s["t0"] - sc.t0) * GRID))
                b = int(round((s["t1"] - sc.t0) * GRID)) + 1
                u = (np.arange(a, b) - a) / max(b - 1 - a, 1)
                p[a:b], rv[a:b] = cur_p, cur_rv
                if not used:
                    continue                             # the other gripper lies still on the table
                if s["type"] == "move":
                    q_p, q_rv = (np.array(v, float) for v in sc.poses[hand][s["key"]])
                    w = u**3 * (10 - 15 * u + 6 * u**2)
                    p[a:b] = cur_p + w[:, None] * (q_p - cur_p)
                    rv[a:b] = cur_rv + w[:, None] * (q_rv - cur_rv)
                    cur_p, cur_rv = q_p, q_rv
                elif s["type"] == "twist":
                    t = u * s["dur"]
                    axis = np.array(s["axis"]) / np.linalg.norm(s["axis"])
                    angle = np.radians(s["amp"]) * np.sin(2 * np.pi * s["f"] * t)
                    rv[a:b] = (Rot.from_rotvec(angle[:, None] * axis) * Rot.from_rotvec(cur_rv)).as_rotvec()
                elif s["type"] == "wander":
                    m = b - a
                    edge = np.clip(np.minimum(u, 1 - u) * s["dur"] / 0.8, 0, 1)
                    w = (edge**2 * (3 - 2 * edge))[:, None] * s["speed"]
                    p[a:b] = cur_p + w * smooth_noise(r, m, 0.25, [0.045, 0.035, 0.05]) / max(s["speed"], 1)
                    rv[a:b] = cur_rv + w * smooth_noise(r, m, 0.25, np.radians(11))
            self.p[hand], self.rv[hand] = p, rv
        if head_on:
            r = rng_for("head", setup.seed, plan["seed"])
            cur_p, cur_rv = np.zeros(3), np.zeros(3)
            for s in sc.segs:
                a = int(round((s["t0"] - sc.t0) * GRID))
                b = int(round((s["t1"] - sc.t0) * GRID)) + 1
                u = (np.arange(a, b) - a) / max(b - 1 - a, 1)
                head_p[a:b], head_rv[a:b] = cur_p, cur_rv
                if s["type"] == "move":
                    # the wearer looks somewhere else for the next pose, and straight again at the rest pose
                    rest = s["key"] in ("rest", "end_home")
                    q_p = np.zeros(3) if rest else r.uniform(-0.03, 0.03, 3)
                    q_rv = np.zeros(3) if rest else np.radians(r.uniform(-5, 5, 3))
                    w = u**3 * (10 - 15 * u + 6 * u**2)
                    head_p[a:b] = cur_p + w[:, None] * (q_p - cur_p)
                    head_rv[a:b] = cur_rv + w[:, None] * (q_rv - cur_rv)
                    cur_p, cur_rv = q_p, q_rv
                elif s["type"] in ("wander", "twist"):
                    edge = np.clip(np.minimum(u, 1 - u) * s["dur"] / 0.8, 0, 1)
                    w = (edge**2 * (3 - 2 * edge))[:, None] * (s.get("head", 1.0) if s["type"] == "wander" else 0.2)
                    head_p[a:b] = cur_p + w * smooth_noise(r, b - a, 0.5, 0.02)
                    head_rv[a:b] = cur_rv + w * smooth_noise(r, b - a, 0.5, np.radians(4))
        self.head_p, self.head_rv = head_p, head_rv

    def _at(self, table, tau):
        return np.column_stack([np.interp(tau, self.tau, table[:, k]) for k in range(3)])

    def T_C0_Q(self, setup, hand, tau):
        R = Rot.from_rotvec(self._at(self.rv[hand], tau)).as_matrix() @ setup.R_nat
        return stack(R, self._at(self.p[hand], tau))

    def T_C0_C(self, tau):
        return stack(Rot.from_rotvec(self._at(self.head_rv, tau)).as_matrix(), self._at(self.head_p, tau))


# ------------------------------------------------------------------ camera timing
def timing_rows(plan, duration, sc):
    """-> list of pictures (each: rows of both eyes, true exposure middle tau), rows as dicts"""
    r = rng_for("timing", plan["seed"], plan["kind"])
    faults = plan["faults"]
    n = int(np.floor(duration / PERIOD))
    exp = plan["exposure_us"]
    t0 = 300_000_000 + int(r.integers(0, 50_000_000))
    caps = []
    for i in range(n):
        tau = i * PERIOD
        jitter = r.integers(-1, 2)
        pts = int(round(t0 + tau * 1e6 - exp / 2))
        caps.append(dict(cap=i, tau=tau, pts=[pts, pts + int(r.integers(14, 28))],
                         exp=[exp + int(jitter), exp + int(jitter) + int(r.integers(0, 3))],
                         flags=31, shift_us=0.0))
    if "gap_start" in faults:
        keep = []
        for c in caps:
            if c["tau"] < 5.7:
                c["flags"] = 3
                keep.append(c)
            elif c["tau"] >= 8.9:
                keep.append(c)
        caps = keep
    if "gap_middle" in faults:
        ends = [s["t1"] for s in sc.segs if s["label"] == "burst"]
        cut = 0.5 * (ends[1] + ends[-1]) - 4.0 if len(ends) > 2 else 0.55 * duration
        caps = [c for c in caps if not cut <= c["tau"] < cut + 1.0]
        for c in caps:
            if c["tau"] >= cut + 1.0:
                c["shift_us"] = PERIOD * 1e6           # the written time is one picture off
    pictures = [[c] for c in caps]
    if "double_row" in faults:
        k = min(31, len(pictures) - 2)
        pictures[k] = pictures[k] + pictures.pop(k + 1)
    return pictures, t0


def write_timing(path, pictures, plan):
    lines = [TIMING_COLUMNS]
    for v, caps in enumerate(pictures):
        host = 208_000_000_000 + caps[0]["cap"] * 33_333_333
        for c in caps:
            for eye, side in enumerate(("left", "right")):
                pts = int(round(c["pts"][eye] + c["shift_us"]))
                if c["flags"] == 3:                        # no exposure value, line start of another moment
                    start = pts + (10_000 if eye == 0 else 2_000)
                    row = [v, host, 1, eye, eye, side, eye, c["cap"], start, 0, c["cap"] + 30, 3, 3, start, 0, 0]
                else:
                    row = [v, host, 1, eye, eye, side, eye, c["cap"], pts, c["exp"][eye], c["cap"] + 30, 3, 31,
                           pts + 10_225, pts, pts - 1200]
                lines.append(",".join(map(str, row)))
    path.write_text("\n".join(lines) + "\n")


def usable_times(pictures):
    """My own reading of SPEC 3.4: t_us of each picture, or None. Only the longest clean stretch is used."""
    times = []
    for caps in pictures:
        t = None
        if len(caps) == 1 and caps[0]["flags"] == 31:
            c = caps[0]
            t = float(np.mean([c["pts"][e] + c["shift_us"] + c["exp"][e] / 2 for e in (0, 1)]))
        times.append(t)
    breaks, gap_after, last = [0], [], None
    for v, caps in enumerate(pictures):
        if len(caps) != 1:
            breaks.append(v)
            last = None
            continue
        if times[v] is None:
            continue
        if last is not None:
            d_t, d_v = (times[v] - times[last]) / 1e6, (v - last) * PERIOD
            if abs(d_t - d_v) > 0.3 * PERIOD:
                breaks.append(v)
                gap_after.append(v)
        last = v
    breaks.append(len(pictures))
    for g in gap_after:
        for v in range(g, min(g + 10, len(times))):
            times[v] = None
    stretches = [(a, b) for a, b in zip(breaks[:-1], breaks[1:]) if b > a]

    def span(ab):
        have = [times[v] for v in range(*ab) if times[v] is not None]
        return (have[-1] - have[0]) if have else 0.0

    main = max(stretches, key=span)
    return [t if main[0] <= v < main[1] else None for v, t in enumerate(times)], main


# ------------------------------------------------------------------ files of the camera
def calibration_bytes(setup, serial, version=2):
    def mat(T):
        return "".join("  - [" + ", ".join(f"{v:.9f}" for v in row) + "]\n" for row in T)

    def cam(name, K, D, extra):
        return (f"{name}:\n  camera_model: pinhole\n"
                f"  distortion_coeffs: [{', '.join(f'{v:.8f}' for v in D)}]\n  distortion_model: plumb_bob\n"
                f"  intrinsics: [{K[0, 0]:.6f}, {K[1, 1]:.6f}, {K[0, 2]:.6f}, {K[1, 2]:.6f}]\n"
                f"  resolution: [{SIZE[0]}, {SIZE[1]}]\n" + extra)

    text = (f"# openrobot-calib made up by tests/fake.py camera {serial}\n"
            + cam("cam0", setup.K0, setup.D0, "  T_cam_imu:\n" + mat(setup.T_C0_IMU))
            + cam("cam1", setup.K1, setup.D1, "  T_cam_imu:\n" + mat(setup.T_C1_C0 @ setup.T_C0_IMU)
                  + "  T_cn_cnm1:\n" + mat(setup.T_C1_C0))).encode()
    head = b"ZXCZ" + struct.pack("<II", version, len(text)) + serial.encode().ljust(52, b"\0")
    return head + text + struct.pack("<I", zlib.crc32(head + text))


_black = {}


def black_access_unit(width, height):
    if (width, height) not in _black:
        cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=black:s={width}x{height}:r=30",
               "-frames:v", "1", "-pix_fmt", "yuvj420p", "-c:v", "libx265", "-preset", "ultrafast",
               "-x265-params", X265 + ":repeat-headers=1:log-level=error:info=0", "-f", "hevc", "-"]
        _black[(width, height)] = subprocess.run(cmd, check=True, capture_output=True).stdout
    return _black[(width, height)]


def unique_sei(tag):
    """a user-data message in front of the stream, so that no two made-up videos have the same SHA-256"""
    payload = b"fake-take-uuid-1" + hashlib.sha256(tag.encode()).hexdigest().encode()
    return b"\0\0\0\1\x4e\x01\x05" + bytes([len(payload)]) + payload + b"\x80"


def write_dummy_video(path, n, tag, size=(3840, 1200)):
    au = black_access_unit(*size)
    with open(path, "wb") as f:
        f.write(unique_sei(tag))
        for _ in range(n):
            f.write(au)


def write_meta(session, n_pictures, started_ms, duration):
    dump(session / "meta.json", {
        "session": session.name.replace("-decrypted", ""),
        "started_unix_ms": started_ms, "stopped_unix_ms": started_ms + int(duration * 1000),
        "calibration": {"bytes": 1700, "file": "stereo_calibration.bin.srx"},
        "sensor_source": "embedded_video",
        "video": {"codec": "H265", "container": "raw Annex-B elementary stream", "fps": 30,
                  "frames": n_pictures, "width": 3840, "height": 1200}})


# ------------------------------------------------------------------ cube poses without pictures
def solve_cube_poses(setup, plan, hand, T_C_Q, noise, r):
    """What a reader would report: corners of the true set-up in both eyes, solved with the assumed one."""
    faults = plan["faults"]
    n = len(T_C_Q)
    side_true = 0.040 if "marker_40mm" in faults else 0.038
    assumed = setup.T_Q_M_cad[hand] if "cad_layout" in faults else setup.T_Q_M[hand]
    ids, P_true = cube_points(setup.T_Q_M[hand], side_true)
    _, P = cube_points(assumed, 0.038)
    P, P_true = P.reshape(-1, 3), P_true.reshape(-1, 3)
    K_true = [setup.K0.copy(), setup.K1.copy()]
    if "focal_1pct" in faults:
        for K in K_true:
            K[0, 0] *= 1.01
            K[1, 1] *= 1.01
    lens = [(np.eye(4), setup.K0, setup.D0, K_true[0]), (setup.T_C1_C0, setup.K1, setup.D1, K_true[1])]
    seen, obs, W = [], [], []
    for eye, (T_E, K, D, Kt) in enumerate(lens):
        T_E_Q = T_E @ T_C_Q
        v = visible_faces(T_E_Q, setup.T_Q_M[hand], side_true, Kt, D)
        X = P_true @ np.swapaxes(T_E_Q[:, :3, :3], 1, 2) + T_E_Q[:, None, :3, 3]
        obs.append(project(X, Kt, D) + noise * r.normal(0, CUBE_PX, (n, len(P), 2)))
        W.append(np.repeat(v, 4, axis=1).astype(float))
        seen.append(v)
    obs, W = np.stack(obs, 1), np.stack(W, 1)              # (n, 2, points, 2), (n, 2, points)
    n_markers = (seen[0] | seen[1]).sum(1)
    n_eyes = seen[0].any(1).astype(int) + seen[1].any(1).astype(int)
    solve = (n_markers >= 2) | ((n_markers == 1) & (n_eyes == 2))
    R, t = T_C_Q[solve, :3, :3].copy(), T_C_Q[solve, :3, 3].copy()
    m = len(t)
    o, w = obs[solve], W[solve]

    def residual(R, t):
        out = []
        for eye, (T_E, K, D, _) in enumerate(lens):
            X = P @ np.swapaxes(T_E[:3, :3] @ R, 1, 2) + (t @ T_E[:3, :3].T + T_E[:3, 3])[:, None]
            out.append((project(X, K, D) - o[:, eye]) * w[:, eye, :, None])
        return np.stack(out, 1).reshape(m, -1)

    def bumped(k, h):
        if k < 3:
            d = np.zeros(3)
            d[k] = h
            return Rot.from_rotvec(d).as_matrix() @ R, t
        d = np.zeros(3)
        d[k - 3] = h
        return R, t + d

    for _ in range(4 if m else 0):
        res = residual(R, t)
        J = np.stack([(residual(*bumped(k, 1e-6)) - res) / 1e-6 for k in range(6)], axis=2)
        A = np.swapaxes(J, 1, 2) @ J + np.eye(6) * 1e-9
        step = -np.linalg.solve(A, np.einsum("nij,ni->nj", J, res)[..., None])[..., 0]
        R = Rot.from_rotvec(step[:, :3]).as_matrix() @ R
        t = t + step[:, 3:]
    out = dict(n_markers=n_markers, n_eyes=n_eyes, solve=solve,
               ids=[[ids[f] for f in np.flatnonzero(seen[0][i] | seen[1][i])] for i in range(n)],
               T=np.tile(np.eye(4), (n, 1, 1)), rms=np.full(n, np.nan), sigma_mm=np.full(n, np.nan),
               sigma_deg=np.full(n, np.nan))
    if m:
        res = residual(R, t)
        count = 2 * w.reshape(m, -1).sum(1)
        ss = (res**2).sum(1)
        cov = np.linalg.inv(np.swapaxes(J, 1, 2) @ J + np.eye(6) * 1e-9)
        var = np.maximum(CUBE_PX**2, ss / np.maximum(count - 6, 1))
        out["T"][solve] = stack(R, t)
        out["rms"][solve] = np.sqrt(ss / count)
        out["sigma_deg"][solve] = np.degrees(np.sqrt(var * np.trace(cov[:, :3, :3], axis1=1, axis2=2)))
        out["sigma_mm"][solve] = 1000 * np.sqrt(var * np.trace(cov[:, 3:, 3:], axis1=1, axis2=2))
    return out


def write_cube_csv(path, times, per_hand):
    lines = [CUBE_COLUMNS]
    counts = {h: {} for h in per_hand}
    for v, t in enumerate(times):
        for hand, c in per_hand.items():
            k = int(c["n_markers"][v])
            if t is None:
                status = "no_time"
            elif k == 0:
                status = "none"
            elif not c["solve"][v]:
                status = "ambiguous"
            elif c["rms"][v] > 1.0:
                status = "high_error"
            else:
                status = "one_marker" if k == 1 else "ok"
            counts[hand][status] = counts[hand].get(status, 0) + 1
            row = [str(v), "" if t is None else f"{t:.3f}", hand, status]
            row += [";".join(map(str, c["ids"][v])), str(k), str(int(c["n_eyes"][v]))]
            if status in ("ok", "one_marker", "high_error"):
                T = c["T"][v]
                q = Rot.from_matrix(T[:3, :3]).as_quat()
                row += [f"{c['rms'][v]:.4f}"] + [f"{x:.10f}" for x in (*T[:3, 3], *q)]
                row += [f"{c['sigma_mm'][v]:.4f}", f"{c['sigma_deg'][v]:.4f}", "3.0" if k == 1 else ""]
            else:
                row += [""] * 10 + ["1.2" if status == "ambiguous" else ""]
            lines.append(",".join(row))
    path.write_text("\n".join(lines) + "\n")
    return counts


# ------------------------------------------------------------------ Vive log
def still_error(r, moving, dt, sigma):
    """An error that stays while still and changes smoothly over 1 s of movement; rms stays `sigma`."""
    s = np.cumsum(moving) * dt
    knots = r.normal(0, 1, (int(s[-1]) + 2, 3))
    k = s.astype(int)
    f = (s - k)[:, None]
    f = f * f * (3 - 2 * f)
    return sigma * (np.cos(np.pi / 2 * f) * knots[k] + np.sin(np.pi / 2 * f) * knots[k + 1])


def moving_flags(T):
    d = np.abs(np.diff(T[:, :3, :], axis=0)).max(axis=(1, 2))
    return np.concatenate([[False], d > 1e-9])


SAME_PLACE = (0.010, 5.0)        # m, deg: two still poses this close are one place
REVISIT_SHARE = 0.25             # SPEC 6: at a place seen before, a quarter of a new error on top


def place_offsets(r, T, moving, error, sigma):
    """What to add to the movement error so that a place seen again keeps its own error.

    error: list of (n, 3) arrays (position, rotation). Returns the same list, corrected.
    """
    edges = np.flatnonzero(np.diff(np.concatenate([[True], moving, [True]]).astype(int)))
    stretches = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= POLL_RATE]   # 1 s or more
    s = np.cumsum(moving) / POLL_RATE
    places, at, offsets = [], [], []
    for a, b in stretches:
        m = (a + b) // 2
        offset = [np.zeros(3), np.zeros(3)]
        for pose, own in places:
            turn = np.degrees(Rot.from_matrix(pose[:3, :3].T @ T[m, :3, :3]).magnitude())
            if np.linalg.norm(pose[:3, 3] - T[m, :3, 3]) < SAME_PLACE[0] and turn < SAME_PLACE[1]:
                offset = [own[k] + REVISIT_SHARE * sigma[k] * r.normal(0, 1, 3) - error[k][m] for k in (0, 1)]
                break
        else:
            places.append((T[m].copy(), [error[0][m].copy(), error[1][m].copy()]))
        at.append(s[m])
        offsets.append(offset)
    if not at:
        return error
    return [error[k] + np.column_stack([np.interp(s, at, [o[k][i] for o in offsets]) for i in range(3)])
            for k in (0, 1)]


def noisy_log(r, T, stations, scale):
    pos, ang = STILL_ERROR[stations]
    sigma = (pos, np.radians(ang))
    moving = moving_flags(T)
    error = [still_error(r, moving, 1 / POLL_RATE, sigma[k]) for k in (0, 1)]
    dp, da = place_offsets(r, T, moving, error, sigma)
    dp = dp + r.normal(0, SHAKE[0], (len(T), 3))
    da = da + r.normal(0, np.radians(SHAKE[1]), (len(T), 3))
    return T @ stack(Rot.from_rotvec(scale * da).as_matrix(), scale * dp)


class Clock:
    """t_pc = a + b * (t_ego - t0); t0 = exposure middle of the first picture = tau 0"""

    def __init__(self, t0_ego_us, drift_ppm):
        self.t0 = t0_ego_us
        self.a = t0_ego_us + 5000e6
        self.b = 1 + drift_ppm * 1e-6

    def pc_us(self, tau):
        return self.a + self.b * tau * 1e6

    def tau(self, pc_us):
        return (pc_us - self.a) / self.b / 1e6


def write_vive(folder, setup, plan, sc, mo, clock, started_ms, duration):
    """-> facts for truth.json"""
    faults = plan["faults"]
    r = rng_for("vive", setup.seed, plan["seed"], plan["kind"])
    folder.mkdir(parents=True, exist_ok=True)
    rate = 150.0 if "polls_150" in faults else POLL_RATE
    start = -LEAD + (15.0 if "vive_late" in faults else 0.0)
    start = max(start, mo.tau[0] + (15.0 if "vive_late" in faults else 0.0))
    end = duration + (LEAD if plan["kind"] not in ("clip", "layout") else 0.5)
    n = int((end - start) * rate)
    tau = start + np.arange(n) / rate + r.uniform(-0.15e-3, 0.15e-3, n)    # true time of each poll, camera scale
    t_pc_us = clock.pc_us(tau)
    info = {"delay_s_at_bursts": [], "events": {}}

    bursts = [s for s in sc.segs if s["label"] == "burst"]
    delay = np.zeros(n)
    if "delay_15ms" in faults:
        delay += 0.015
    if "delay_jump" in faults:
        jump = (bursts[1]["t0"] - 8.0) if len(bursts) > 1 else 0.5 * duration
        delay += 0.010 * (tau > jump)
        info["events"]["delay_jump_tau"] = jump
    if "delay_speed" in faults:
        hand = plan["hands"][0]
        v = np.linalg.norm(np.gradient(mo.p[hand], 1 / GRID, axis=0), axis=1)
        v = gaussian_filter1d(v, 0.05 * GRID)
        delay += np.minimum(0.040 * np.interp(tau, mo.tau, v), 0.030)

    T_W_C = plan["T_W_C"]

    def true_pose(role, at):
        """T_W_X at camera time `at`"""
        if role in ("right", "left"):
            if plan["kind"] == "bar":
                T = setup.T_W_C @ mo.T_C0_Q(setup, "right", at) @ inv(setup.T_G_Q["right"])
                return T if role == "right" else T @ make(np.eye(3), [-0.2, 0, 0])
            return setup.T_W_C @ mo.T_C0_Q(setup, role, at) @ inv(plan["T_G_Q"][role])   # gripper is in the room
        if role == "head":
            return T_W_C @ mo.T_C0_C(at) @ inv(setup.T_H_C)
        return np.tile(setup.T_W_ref, (len(at), 1, 1))

    roles = ["right", "left"]
    if plan["stage"] == "head" and "no_head_tracker" not in faults:
        roles.append("head")
    if plan["stage"] == "stand" and plan["reference"] and plan["kind"] != "bar":
        roles.append("reference")
    scale = plan["noise"] * (4.0 if "noise_4x" in faults else 1.0)
    logged = {}
    for role in roles:
        d = delay
        if "bar_delay" in faults and role == "left":
            d = delay + 0.010
        T = true_pose(role, tau - d / clock.b)
        if plan["kind"] == "refit" and role in plan["hands"]:
            mounts = [np.eye(4)]
            for _ in range(8):
                mounts.append(make(Rot.from_rotvec(np.radians(r.normal(0, 0.05, 3))).as_matrix(),
                                   r.normal(0, 0.08e-3, 3)))
            index = np.zeros(n, int)
            for s in sc.segs:
                index[tau >= s["t0"]] = s.get("mount", 0)
            T = T @ np.array(mounts)[index]
        if role == "reference" and "reference_shift" in faults:
            when = 0.5 * duration
            T[tau > when, :3, 3] += [0.005, 0, 0]
            info["events"]["reference_shift_tau"] = when
        logged[role] = noisy_log(rng_for("noise", setup.seed, plan["seed"], plan["kind"], role),
                                 T, plan["stations"], scale)

    valid = {role: np.ones(n, bool) for role in roles}
    connected = {role: np.ones(n, bool) for role in roles}
    keep = np.ones(n, bool)
    if plan["kind"] == "refit":
        for s in sc.segs:
            if s.get("off"):
                off = (tau >= s["t0"]) & (tau < s["t1"])
                for role in plan["hands"]:
                    valid[role][off] = connected[role][off] = False
    if "vive_gaps" in faults:
        hand = plan["hands"][0]
        base = 0.25 * duration
        pause = (tau >= base) & (tau < base + 0.2)
        keep &= ~pause
        drop = (tau >= base + 3.0) & (tau < base + 3.4)
        valid[hand][drop] = False
        task = [s for s in sc.segs if s["label"] in ("task", "bar")]
        f0 = (task[0]["t0"] + 0.5 * task[0]["dur"]) if task else base + 6.0
        frozen = np.flatnonzero((tau >= f0) & (tau < f0 + 0.2))
        if len(frozen):
            logged[hand][frozen] = logged[hand][frozen[0]]
        info["events"].update(pause_tau=[base, base + 0.2], dropout_tau=[base + 3.0, base + 3.4],
                              frozen_tau=[f0, f0 + 0.2], frozen_role=hand)

    # other world (head takes on another day): the frame of W and the universe change together
    G = np.eye(4)
    universe = setup.universe_id
    if "other_world" in faults:
        G = make(Rot.from_euler("z", 37, degrees=True).as_matrix(), [0.4, -0.3, 0.0])
        universe += 77
    Y_inv = inv(make(YUP_TO_ZUP))

    devices = []
    for role in roles:
        devices.append({"dev": len(devices), "serial": SERIALS[role], "class": "tracker",
                        "model": "VIVE Tracker 3.0 MV", "role": role})   # role follows the true serial
    stations = STATION_SERIALS[: plan["stations"]]
    for serial in stations:
        devices.append({"dev": len(devices), "serial": serial, "class": "station",
                        "model": "Valve SteamVR Base Station 2.0", "role": None})

    q_us = 15600.0 if "clock_coarse" in faults else None

    def stamp(us):
        if q_us:
            us = np.floor(us / q_us) * q_us
        return np.round(us * 1000).astype(np.int64)

    index = np.flatnonzero(keep)
    columns = []
    for dev, role in enumerate(roles):
        M = Y_inv @ G @ logged[role]
        vel = np.gradient(M[:, :3, 3], axis=0) * rate
        Rm = Rot.from_matrix(M[:, :3, :3])
        step = (Rm[1:] * Rm[:-1].inv()).as_rotvec() * rate
        omega = np.vstack([step, step[-1:]])
        columns.append((dev, stamp(t_pc_us + dev * 60.0), M[:, :3, :].reshape(n, 12), np.hstack([vel, omega]),
                        valid[role], connected[role]))
    call = r.uniform(30, 180, n)
    lines = [VIVE_COLUMNS]
    fmt_m = ",".join(["%.9f"] * 12)
    fmt_v = ",".join(["%.5f"] * 6)
    data = [(dev, ts.tolist(), M.tolist(), V.tolist(), va.tolist(), co.tolist())
            for dev, ts, M, V, va, co in columns]
    for poll, i in enumerate(tqdm(index.tolist(), desc=f"vive log {folder.parent.name}", unit="poll",
                                  disable=len(index) < 60_000, leave=False)):
        for dev, ts, M, V, va, co in data:
            ok = va[i]
            lines.append(f"{poll},{ts[i]},{call[i]:.1f},{dev},{int(co[i])},{int(ok)},{200 if ok else 101},1,"
                         + fmt_m % tuple(M[i]) + "," + fmt_v % tuple(V[i]))
    (folder / "vive.csv").write_text("\n".join(lines) + "\n")

    lines = [VIVE_COLUMNS]
    moved = {s: setup.T_W_S[s].copy() for s in stations}
    if "station_moved" in faults:
        moved[stations[0]][:3, 3] += [0.005, 0, 0]
    push = start + 0.5 * (end - start)
    knock = (start + (end - start) / 3, start + 2 * (end - start) / 3)
    for poll, at in enumerate(np.arange(start + 0.01, end, 1.0)):
        for k, serial in enumerate(stations):
            T = moved[serial].copy()
            if "station_pushed" in faults and k == 0 and at > push:
                T[:3, 3] += [0.020, 0, 0]
            if "knock" in faults and k == 0 and knock[0] <= at < knock[1]:
                T[:3, 3] += [0.020, 0, 0]
            T = T @ make(Rot.from_rotvec(np.radians(r.normal(0, 0.01, 3))).as_matrix(), r.normal(0, 0.05e-3, 3))
            M = (Y_inv @ G @ T)[:3].ravel()
            lines.append(f"{poll},{int(stamp(clock.pc_us(at)))},{r.uniform(30, 180):.1f},{len(roles) + k},1,1,200,1,"
                         + fmt_m % tuple(M) + "," + fmt_v % (0, 0, 0, 0, 0, 0))
    (folder / "stations.csv").write_text("\n".join(lines) + "\n")
    if "station_pushed" in faults:
        info["events"]["station_pushed_tau"] = push

    if "knock" in faults:
        info["events"]["knock_tau"] = list(knock)
    pauses = np.diff(tau[index])
    dump(folder / "vive.json", {
        # key names as log_vive.py writes them (SPEC 4.2 lists the content, not the names)
        "started_unix_ms": started_ms + int(start * 1000),
        "started_utc": datetime.fromtimestamp(started_ms / 1000 + start, timezone.utc).isoformat(),
        "tracking_universe": "TrackingUniverseRawAndUncalibrated",
        "clock": "CLOCK_MONOTONIC_RAW",
        "clock_step_ns": int(15_600_000 if q_us else 100),
        "steamvr_version": "2.0.0 (made up)", "openvr_version": "2.12.1401",
        "rate_asked_hz": 250.0, "rate_reached_hz": rate, "prediction_s": 0.0,
        "devices": devices, "universe_id": universe,
        "zero_pose": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]],
        "chaperone": [{"t_pc_ns": int(stamp(t_pc_us[0])), "state": 1}],
        "longest_pause_ms": float(1000 * pauses.max()), "ended": "ctrl_c"})

    for s in bursts:
        mid = 0.5 * (s["t0"] + s["t1"])
        info["delay_s_at_bursts"].append(float(np.interp(mid, tau, delay)))
    info["roles"] = roles
    info["universe_id"] = universe
    info["G"] = G
    return info


# ------------------------------------------------------------------ scene for `log_vive.py --fake`
def replay_scene(path: str | Path, faults=(), head: bool = False, stations: int = 4) -> Path:
    """The JSON scene that log_vive.py --fake replays. Faults: polls_150, clock_coarse."""
    faults = set([faults] if isinstance(faults, str) else faults)
    roles = ["right", "left", "reference"] + (["head"] if head else [])
    devices = [{"serial": SERIALS[r], "class": "tracker", "model": "VIVE Tracker 3.0 MV",
                "pos": [0.1 * k, 1.0, -0.5]} for k, r in enumerate(roles)]
    devices += [{"serial": s, "class": "station", "model": "Valve SteamVR Base Station 2.0",
                 "pos": [1.0 * k, 2.4, -2.0]} for k, s in enumerate(STATION_SERIALS[:stations])]
    scene = {"devices": devices, "universe_id": 1000, "wait_s": 0.5, "list_s": 0.3}
    if "polls_150" in faults:
        scene["call_ms"] = 1000 / 150
    if "clock_coarse" in faults:
        scene["clock_step_ms"] = 15.6
    return dump(path, scene)


# ------------------------------------------------------------------ drawing
class Lens:
    """rays of one lens, to draw flat objects exactly through the distortion"""

    def __init__(self, K, D):
        self.K, self.D = K, D
        u, v = np.meshgrid(np.arange(SIZE[0], dtype=np.float32), np.arange(SIZE[1], dtype=np.float32))
        self.rays = self.undistort(np.stack([u, v], -1))

    def undistort(self, px):
        shape = px.shape
        p = px.reshape(-1, 1, 2).astype(np.float64)
        out = cv2.undistortPointsIter(p, self.K, self.D, None, None,
                                      (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, 1e-10))
        return out.reshape(shape).astype(np.float32)


_lenses = {}


def cached_lens(K, D):
    key = (K.tobytes(), D.tobytes())
    if key not in _lenses:
        _lenses[key] = Lens(K, D)
    return _lenses[key]


def plane_coords(rays, T_C_P):
    """where each ray meets the plane z = 0 of P: (x, y) in P, and whether it is in front"""
    R, t = T_C_P[:3, :3], T_C_P[:3, 3]
    H = np.linalg.inv(np.column_stack([R[:, 0], R[:, 1], t])).astype(np.float32)
    x, y = rays[..., 0], rays[..., 1]
    w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    front = w > 1e-6
    w = np.where(front, w, 1)
    return (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / w, (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / w, front


def box_rays(lens, outline_P, T_C_P, scale):
    """sub-pixel rays of the picture box around a flat object; None if it is not in the picture"""
    X = outline_P @ T_C_P[:3, :3].T + T_C_P[:3, 3]
    if (X[:, 2] < 0.05).any():
        return None
    px = project(X, lens.K, lens.D)
    x0, y0 = np.floor(px.min(0)).astype(int) - 2
    x1, y1 = np.ceil(px.max(0)).astype(int) + 3
    x0, y0, x1, y1 = max(x0, 1), max(y0, 1), min(x1, SIZE[0] - 1), min(y1, SIZE[1] - 1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    # rays between pixel centres: linear interpolation of the exact ones (the lens is smooth, and
    # cv2.resize puts sample i at (i + 0.5) / scale - 0.5, which are the sub-pixel places of pixel 0)
    big = cv2.resize(lens.rays[y0 - 1:y1 + 1, x0 - 1:x1 + 1], None, fx=scale, fy=scale,
                     interpolation=cv2.INTER_LINEAR)
    return (x0, y0, x1, y1), big[scale:-scale, scale:-scale]


def paint(img, lens, T_C_P, outline, sample, scale=4):
    """draw a flat object; sample(x, y) gives (value, inside)"""
    got = box_rays(lens, outline, T_C_P, scale)
    if got is None:
        return
    (x0, y0, x1, y1), rays = got
    x, y, front = plane_coords(rays, T_C_P)
    value, inside = sample(x, y)
    cover = (inside & front).astype(np.float32)
    size = (x1 - x0, y1 - y0)
    colour = cv2.resize(value * cover, size, interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(cover, size, interpolation=cv2.INTER_AREA)
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - alpha) + colour


_bits = {}


def marker_sample(marker_id, side, pad=0.003, white=190.0, black=12.0):
    if marker_id not in _bits:
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        _bits[marker_id] = cv2.aruco.generateImageMarker(d, marker_id, 6) > 127
    bits = _bits[marker_id]
    s = side / 2

    def sample(x, y):
        inside = (np.abs(x) <= s + pad) & (np.abs(y) <= s + pad)
        col = np.floor((x + s) / side * 6).astype(int)
        row = np.floor((s - y) / side * 6).astype(int)
        in_black = (col >= 0) & (col < 6) & (row >= 0) & (row < 6)
        light = np.where(in_black, bits[np.clip(row, 0, 5), np.clip(col, 0, 5)], True)
        return np.where(light, white, black).astype(np.float32), inside

    outline = square(side + 2 * pad)
    return outline, sample


_board_cache = {}


def board_sample(name):
    """the ChArUco print with a 10 mm white edge, at 14 px per mm"""
    if name not in _board_cache:
        sq, mk = BOARDS[name]
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
        board = cv2.aruco.CharucoBoard((8, 6), sq / 1000, mk / 1000, d)
        board.setLegacyPattern(False)
        img = board.generateImage((int(8 * sq * 14), int(6 * sq * 14)))
        img = cv2.copyMakeBorder(img, 140, 140, 140, 140, cv2.BORDER_CONSTANT, value=255)
        tex = (12 + img.astype(np.float32) / 255 * 178).astype(np.float32)
        _board_cache[name] = tex, board
    tex, board = _board_cache[name]
    ppm = 14000.0
    w, h = 8 * BOARDS[name][0] / 1000, 6 * BOARDS[name][0] / 1000

    def sample(x, y):
        mx = (x * ppm + 140 - 0.5).astype(np.float32)
        my = (y * ppm + 140 - 0.5).astype(np.float32)
        value = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        inside = (x >= -0.01) & (x <= w + 0.01) & (y >= -0.01) & (y <= h + 0.01)
        return value, inside

    edge = 0.01
    xs = np.linspace(-edge, w + edge, 9)
    ys = np.linspace(-edge, h + edge, 7)
    outline = np.array([[x, y, 0] for x in xs for y in ys])
    return outline, sample


_textures = {}


def background(lens, T_C_W, seed, table_z):
    """textured table and wall, so that the two eyes can be matched"""
    if seed not in _textures:
        r = rng_for("texture", seed)
        a = gaussian_filter(r.normal(size=(1024, 1024)), 1.2, mode="wrap")
        b = gaussian_filter(r.normal(size=(1024, 1024)), 9, mode="wrap")
        _textures[seed] = np.clip(95 + 28 * a / a.std() + 14 * b / b.std(), 30, 170).astype(np.float32)
    tex = _textures[seed]
    out = np.full(lens.rays.shape[:2], 80, np.float32)
    table = make(np.eye(3), [0, 0, table_z])
    wall = make(np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float), [0, 2.2, 0])
    depth = np.full(out.shape, np.inf, np.float32)
    for T_W_P in (table, wall):
        T_C_P = T_C_W @ T_W_P
        x, y, front = plane_coords(lens.rays, T_C_P)
        z = (T_C_P[2, 0] * x + T_C_P[2, 1] * y + T_C_P[2, 3]).astype(np.float32)
        ok = front & (z > 0) & (z < depth) & (np.abs(x) < 4) & (np.abs(y) < 4)
        value = cv2.remap(tex, (x * 400).astype(np.float32), (y * 400).astype(np.float32),
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        out[ok], depth[ok] = value[ok], z[ok]
    return out


def camera_model(setup, faults):
    """the lenses that really took the picture"""
    K0, K1, T = setup.K0.copy(), setup.K1.copy(), setup.T_C1_C0.copy()
    turn = None
    if "lens_up" in faults:
        turn = [np.radians(0.5), 0, 0]
    if "lens_side_plus" in faults:
        turn = [0, np.radians(0.1), 0]
    if "lens_side_minus" in faults:
        turn = [0, np.radians(-0.1), 0]
    if turn is not None:
        T[:3, :3] = Rot.from_rotvec(turn).as_matrix() @ T[:3, :3]
    if "focal_1pct" in faults:
        for K in (K0, K1):
            K[0, 0] *= 1.01
            K[1, 1] *= 1.01
    return [cached_lens(K0, setup.D0), cached_lens(K1, setup.D1)], [np.eye(4), T]


_noise_bank = None


def noise_field(r, shape, sigma):
    """picture noise: a random window of one big table is much faster than new numbers every time"""
    global _noise_bank
    n = shape[0] * shape[1]
    if _noise_bank is None or len(_noise_bank) < 2 * n:
        _noise_bank = np.random.default_rng(12345).standard_normal(max(2 * n, 1 << 23), np.float32)
    start = int(r.integers(0, len(_noise_bank) - n))
    return _noise_bank[start:start + n].reshape(shape) * np.float32(sigma)


def finish(img, r, blur, faults):
    """optics blur and exposure in linear light, then gamma, noise, 8 bits"""
    img = cv2.GaussianBlur(img, (0, 0), blur)
    if "overexposed" in faults:
        img = 255 * (np.clip(img * 1.6, 0, 255) / 255) ** (1 / 2.2)
    img = img + noise_field(r, img.shape, 1.2)
    return np.clip(img + 0.5, 0, 255).astype(np.uint8)


class VideoWriter:
    def __init__(self, path, size, tag):
        self.path, self.size, self.tag = path, size, tag
        self.part = path.with_suffix(".part")
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{size[0]}x{size[1]}",
               "-r", "30", "-i", "-", "-pix_fmt", "yuvj420p", "-c:v", "libx265", "-preset", "ultrafast",
               "-crf", "18", "-x265-params", X265 + ":log-level=error:info=0", "-f", "hevc", str(self.part)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame):
        self.proc.stdin.write(frame.tobytes())

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError("ffmpeg failed")
        with open(self.path, "wb") as out, open(self.part, "rb") as src:
            out.write(unique_sei(self.tag))
            for block in iter(lambda: src.read(1 << 20), b""):
                out.write(block)
        self.part.unlink()


def render_video(path, setup, plan, mo, pictures, tag):
    faults = plan["faults"]
    hands = plan["hands"]
    r = rng_for("pixels", setup.seed, plan["seed"], plan["kind"])
    lenses, eyes = camera_model(setup, faults)
    size = (2560, 800) if "video_size" in faults else (3840, 1200)
    taus = np.array([caps[0]["tau"] for caps in pictures])
    exp = plan["exposure_us"] * 1e-6
    subs = [taus + (k - 1.5) / 4 * exp for k in range(4)]     # motion blur: 4 moments inside the exposure
    cubes = {h: [mo.T_C0_Q(setup, h, s) for s in subs] for h in hands}
    heads = [mo.T_C0_C(s) for s in subs]
    moving_head = plan["stage"] == "head"
    T_W_C = plan["T_W_C"]
    side = 0.040 if "marker_40mm" in faults else 0.038
    drawn = {h: {i: i for i in setup.T_Q_M[h]} for h in hands}
    if "same_id" in faults and "left" in drawn:
        back = {f: i for i, f in setup.faces["left"].items()}["cube_back"]
        drawn["left"][back] = {f: i for i, f in setup.faces["right"].items()}["cube_back"]
    if "wrong_face" in faults and "right" in drawn:
        f = {face: i for i, face in setup.faces["right"].items()}
        a, b = f["cube_back"], f["cube_top"]
        drawn["right"][a], drawn["right"][b] = b, a
    static = {}

    def scene(eye, k):
        """everything but the grippers, for head motion sample k"""
        T_C_W = eyes[eye] @ inv(T_W_C @ (heads[1][k] if moving_head else np.eye(4)))
        base = background(lenses[eye], T_C_W, setup.seed, setup.table_z)
        if "no_board" not in faults and plan["stage"] == "stand" and plan["board_in_view"]:
            outline, sample = board_sample(plan["board"])
            paint(base, lenses[eye], T_C_W @ setup.T_W_Board, outline, sample, scale=3)
        return base

    writer = VideoWriter(path, size, tag)
    for v in tqdm(range(len(pictures)), desc=f"draw {path.parent.name}", unit="pic"):
        halves = []
        for eye in (0, 1):
            if moving_head:
                base = scene(eye, v)
            else:
                if eye not in static:
                    static[eye] = scene(eye, 0)
                base = static[eye]
            poses = []
            for h in hands:
                for k in range(4):
                    T = inv(heads[k][v]) @ cubes[h][k][v] if moving_head else cubes[h][k][v]
                    poses.append(T)
            poses = np.array(poses).reshape(len(hands), 4, 4, 4)
            moved = np.abs(poses[:, 3] - poses[:, 0]).max()
            ks = range(4) if moved > 4e-4 else (1,)             # under about 0.5 px of smear: one moment
            frames = []
            for k in ks:
                img = base.copy()
                order = sorted(range(len(hands)), key=lambda j: -poses[j, k, 2, 3])     # far first
                for j in order:
                    h = hands[j]
                    T_E_Q = eyes[eye] @ poses[j, k]
                    for i, T_Q_M in setup.T_Q_M[h].items():
                        T_E_M = T_E_Q @ T_Q_M
                        c = T_E_M[:3, 3]
                        if -(T_E_M[:3, 2] @ c) / np.linalg.norm(c) < 0.05:
                            continue
                        outline, sample = marker_sample(drawn[h][i], side)
                        paint(img, lenses[eye], T_E_M, outline, sample)
                frames.append(img)
            img = sum(frames) / len(frames)
            picture = finish(img, r, plan["blur_px"], faults)
            if "laser_spots" in faults:
                for x, y in r.integers((10, 10), (SIZE[0] - 10, SIZE[1] - 10), (150, 2)):
                    cv2.circle(picture, (int(x), int(y)), 3, 255, -1)
            halves.append(picture)
        if "halves_swapped" in faults:
            halves = halves[::-1]
        frame = np.hstack(halves)
        if size != (3840, 1200):
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        writer.write(frame)
    writer.close()


# ------------------------------------------------------------------ the calibration board clip
def in_picture(px):
    return (px[:, 0] > 0) & (px[:, 0] < SIZE[0]) & (px[:, 1] > 0) & (px[:, 1] < SIZE[1])


def board_places(setup, plan, name):
    """60 places of the board: the first and the second 30 each reach all corners"""
    r = rng_for("board", setup.seed, plan["seed"], plan["part"])
    faults = plan["faults"]
    w, h = 8 * BOARDS[name][0] / 1000, 6 * BOARDS[name][0] / 1000
    z0 = 0.52 if name == "A3" else 0.36
    centre = np.array([w / 2, h / 2, 0])
    corners = cv2.aruco.CharucoBoard((8, 6), w / 8, w / 16, cv2.aruco.getPredefinedDictionary(
        cv2.aruco.DICT_5X5_100)).getChessboardCorners()

    def place(u, v):
        ray = Lens.undistort(_plain, np.array([[u, v]], np.float32))[0]
        for _ in range(50):
            z = z0 * r.uniform(0.85, 1.25)
            R = Rot.from_euler("xyz", r.uniform([-35, -35, -25], [35, 35, 25]), degrees=True).as_matrix()
            T = make(R, np.array([ray[0] * z, ray[1] * z, z]) - R @ centre)
            px = project(corners @ T[:3, :3].T + T[:3, 3], setup.K0, setup.D0)
            top_left = (px[:, 0] < SIZE[0] / 4 + 40) & (px[:, 1] < SIZE[1] / 3 + 40)
            if "board_no_corner" in faults:
                right = project((corners @ T[:3, :3].T + T[:3, 3]) @ setup.T_C1_C0[:3, :3].T
                                + setup.T_C1_C0[:3, 3], setup.K1, setup.D1)
                top_left |= (right[:, 0] < SIZE[0] / 4 + 40) & (right[:, 1] < SIZE[1] / 3 + 40)
                if top_left.any():
                    continue
            return T
        return None

    _plain = type("P", (), {"K": setup.K0, "D": setup.D0})()

    def filled_by(T):
        """corners that fall in each of the 4 x 3 cells, for both eyes: (2, 12)"""
        out = []
        for T_E, K, D in ((np.eye(4), setup.K0, setup.D0), (setup.T_C1_C0, setup.K1, setup.D1)):
            X = corners @ (T_E @ T)[:3, :3].T + (T_E @ T)[:3, 3]
            px = project(X, K, D)
            px = px[(px > 5).all(1) & (px[:, 0] < SIZE[0] - 5) & (px[:, 1] < SIZE[1] - 5)]
            out.append(np.histogram2d(px[:, 1], px[:, 0], bins=(3, 4),
                                      range=((0, SIZE[1]), (0, SIZE[0])))[0].ravel())
        return np.array(out)

    tried, attempt = 0, 0
    out = []
    while len(out) < 60:
        pictures, found = np.zeros((2, 12)), np.zeros((2, 12))
        for _ in range(30):
            # of some random places, take the one that helps the most cells that are still short
            best, best_score = None, -1.0
            while best_score < 0 or tried < 40:
                tried = tried + 1 if best_score >= 0 else 0
                cx, cy = r.integers(0, 4), r.integers(0, 3)
                u = (cx + 0.5) * SIZE[0] / 4 + {0: -110, 3: 110}.get(int(cx), 0) + r.uniform(-90, 90)
                v = (cy + 0.5) * SIZE[1] / 3 + {0: -70, 2: 70}.get(int(cy), 0) + r.uniform(-70, 70)
                T = place(u, v)
                if T is None:
                    continue
                got = filled_by(T)
                short_p = (pictures < 4) & (got > 0)
                short_c = np.clip(24 - found, 0, None)
                weight = np.ones(12)
                weight[[0, 3, 8, 11]] = 1.6                    # the corner cells count more
                score = (short_p * weight).sum() + (np.minimum(got, short_c) * weight).sum() / 20
                if score > best_score:
                    best, best_score = T, score
            tried = 0
            got = filled_by(best)
            pictures += got > 0
            found += got
            out.append(best)
        full = (found >= 20) & (pictures >= 3)                  # SPEC 5.2 "filled"
        good = full[:, [0, 3, 8, 11]].all() and (full.sum(1) >= 10).all()
        if not good and "board_no_corner" not in faults and attempt < 8:
            del out[-30:]                                        # draw this half again
            attempt += 1
        else:
            attempt = 0
    if "board_few_places" in faults:
        base, shown = [], []                                 # 12 places that are clearly different
        for T in out:
            px = project(corners @ T[:3, :3].T + T[:3, 3], setup.K0, setup.D0)
            # only corners inside the picture: far outside it the lens formula means nothing
            if len(base) < 12 and all(np.linalg.norm((px - q)[in_picture(q)], axis=1).mean() > 60 for q in shown):
                base.append(T)
                shown.append(px)
        out = [base[i % 12] @ make(np.eye(3), r.normal(0, 0.0005, 3)) for i in range(60)]
    return out


def build_board(root, setup, plan, name):
    session = root / "sessions" / f"{name}-decrypted"
    session.mkdir(parents=True)
    faults = plan["faults"]
    places = board_places(setup, plan, plan["board"])
    lens_setup = copy.copy(setup)
    if "lens_centre_test" in faults and plan["part"] == "test":
        lens_setup.K0, lens_setup.K1 = setup.K0.copy(), setup.K1.copy()
        for K in (lens_setup.K0, lens_setup.K1):
            K[0, 2] += 10
            K[1, 2] += 10
    per = plan["frames_per_place"]
    pictures = [[dict(cap=i, tau=i * PERIOD, pts=[0, 0], exp=[1000, 1000], flags=31, shift_us=0.0)]
                for i in range(len(places) * per)]
    for i, caps in enumerate(pictures):
        c = caps[0]
        pts = 300_000_000 + int(round(i * PERIOD * 1e6))
        c["pts"] = [pts, pts + 20]
    write_timing(session / "h265_frame_meta.csv", pictures, plan)
    (session / "stereo_calibration.bin").write_bytes(calibration_bytes(setup, CAMERA_SERIAL))
    write_meta(session, len(pictures), 1_798_600_000_000, len(pictures) * PERIOD)
    r = rng_for("boardpix", setup.seed, plan["seed"], plan["part"])
    lenses, eyes = camera_model(lens_setup, faults)
    outline, sample = board_sample(plan["board"])
    writer = VideoWriter(session / "video.h265", (3840, 1200), name + str(plan["seed"]) + plan["part"])
    for T in tqdm(places, desc=f"draw {name}", unit="place"):
        clean = []
        for eye in (0, 1):
            img = np.full((SIZE[1], SIZE[0]), 90, np.float32)
            paint(img, lenses[eye], eyes[eye] @ T, outline, sample, scale=2)     # 3 needed 900 MB
            clean.append(cv2.GaussianBlur(img, (0, 0), plan["blur_px"]))
        for _ in range(per):
            frame = np.hstack(clean) + noise_field(r, (SIZE[1], 2 * SIZE[0]), 1.0)
            writer.write(np.clip(frame + 0.5, 0, 255).astype(np.uint8))
    writer.close()
    sq, mk = BOARDS[plan["board"]]
    typed = {"board": plan["board"], "square_mm": sq * (1.01 if "square_1pct" in faults else 1.0),
             "marker_mm": mk, "check_mm": 6 * sq}
    truth = {"plan": plan_record(plan), "typed": typed, "K0": lens_setup.K0, "D0": setup.D0, "K1": lens_setup.K1,
             "D1": setup.D1, "T_C1_C0": setup.T_C1_C0, "places_T_C_Board": places, "frames_per_place": per}
    truth_path = dump(root / "truth" / name / "truth.json", truth)
    return dict(name=name, root=root, session=session, take=None, truth=truth_path, typed=typed)


# ------------------------------------------------------------------ rig.json and calib/
def rig_dict(setup, faults=()):
    rig = {"design": "V11", "frames_file": str(FRAMES_FILE), "vive_cad_file": str(VIVE_CAD_FILE),
           "dictionary": "DICT_4X4_50"}
    for hand in ("right", "left"):
        rig[hand] = {"tracker_serial": SERIALS[hand], "markers": {
            str(i): {"face": face, "side_mm": 38.0, "measured": False if "unmeasured" in faults else "caliper"}
            for i, face in sorted(setup.faces[hand].items())}}
    if "serials_swapped" in faults:
        rig["right"]["tracker_serial"], rig["left"]["tracker_serial"] = SERIALS["left"], SERIALS["right"]
    if "serial_null" in faults:
        rig["right"]["tracker_serial"] = None
    rig["head"] = {"tracker_serial": None if "head_serial_late" in faults else SERIALS["head"],
                   "camera_serial": CAMERA_SERIAL}
    rig["reference"] = {"tracker_serial": SERIALS["reference"]}
    rig["ignore_ids"] = [0, 1]
    return rig


def stereo_dict(setup, serial, source="own5", K0=None):
    # SPEC? 3.3 and 5.2 do not give the key names of head_camera_<serial>.json; these follow Stereo(...)
    return {"serial": serial, "source": source, "passed": True, "size": list(SIZE),
            "K0": setup.K0 if K0 is None else K0, "D0": setup.D0, "K1": setup.K1, "D1": setup.D1,
            "T_C1_C0": setup.T_C1_C0, "T_C0_IMU": setup.T_C0_IMU,
            "inputs": {"fit": {"sha256": hashlib.sha256(b"board fit " + serial.encode()).hexdigest()},
                       "test": {"sha256": hashlib.sha256(b"board test " + serial.encode()).hexdigest()}}}


def placements_limits(setup, stations=4):
    """calib/home.json as SPEC 5.6 makes it: 3 x RMS scatter of ten placements, inside its two bounds"""
    r = rng_for("placements", setup.seed, stations)
    pos, ang = STILL_ERROR[stations]
    scatter = []
    for sigma, put_down in ((pos, 0.2e-3), (np.radians(ang), np.radians(0.08))):
        new = REVISIT_SHARE * sigma * r.normal(0, 1, (10, 3))
        new[0] = 0                                             # the first visit is the place's own error
        x = new + r.normal(0, put_down, (10, 3))               # the hand does not put it down exactly
        scatter.append(float(np.sqrt(np.mean(np.sum((x - x.mean(0)) ** 2, axis=1)))))
    return {"limit_mm": float(np.clip(3000 * scatter[0], 1.0, 3.0)),
            "limit_deg": float(np.clip(3 * np.degrees(scatter[1]), 0.3, 1.0)),
            "scatter_mm": 1000 * scatter[0], "scatter_deg": float(np.degrees(scatter[1])), "placements": 10}


def write_calib(root: str | Path, setup: Setup, stations: int = 4, board: str = "A3") -> dict:
    """rig.json and calib/{head_camera, cube_<hand>, board, home}.json from the truth, only if not there yet"""
    root = Path(root)
    calib = root / "calib"
    paths = {"rig": root / "rig.json", "stereo": calib / f"head_camera_{CAMERA_SERIAL}.json",
             "cube_right": calib / "cube_right.json", "cube_left": calib / "cube_left.json",
             "board": calib / "board.json", "home": calib / "home.json"}
    if not paths["rig"].exists():
        dump(paths["rig"], rig_dict(setup))
    if not paths["stereo"].exists():
        dump(paths["stereo"], stereo_dict(setup, CAMERA_SERIAL))
    for hand in ("right", "left"):
        if paths["cube_" + hand].exists():
            continue
        # SPEC? 5.4 does not give the key names of cube_<hand>.json
        dump(paths["cube_" + hand], {"hand": hand, "markers": {
            str(i): {"face": setup.faces[hand][i], "T_Q_M": T, "side_mm": 38.0, "measured": True}
            for i, T in sorted(setup.T_Q_M[hand].items())},
            "inputs": {"session": {"sha256": hashlib.sha256(f"layout {hand} {setup.seed}".encode()).hexdigest()},
                       "stereo": {"sha256": sha256(paths["stereo"])}}})
    if not paths["board"].exists():
        sq, mk = BOARDS[board]
        dump(paths["board"], {"board": board, "square_mm": sq, "marker_mm": mk, "squares_x": 8, "squares_y": 6,
                              "dictionary": "DICT_5X5_100", "legacy": False})
    if not paths["home"].exists():
        dump(paths["home"], placements_limits(setup, stations))
    return paths


def used_rig_values(rig, hands, head=False):
    out = {"design": rig["design"], "dictionary": rig["dictionary"]}
    for h in hands:
        out[h] = {"tracker_serial": rig[h]["tracker_serial"],
                  "markers": {i: {k: m[k] for k in ("face", "side_mm")} for i, m in rig[h]["markers"].items()}}
    if head:
        out["head_tracker_serial"] = rig["head"]["tracker_serial"]
    return out


def write_stand(root: str | Path, setup: Setup, stations: int = 4, hands=("right", "left"),
                fit=(), test=()) -> Path:
    """calib/stand.json from the truth. fit/test: takes returned by build(), for the recording SHA-256"""
    root = Path(root)
    paths = write_calib(root, setup, stations)
    rig = json.loads(paths["rig"].read_text())

    def recording(take):
        return {"take": str(take["take"]), "sha256": sha256(take["session"] / "video.h265")}

    # SPEC? 4.5 does not give the key names of stand.json
    return dump(root / "calib" / "stand.json", {
        "stage": "stand", "date": "2026-12-30", "T_W_C": setup.T_W_C,
        "T_G_Q": {h: setup.T_G_Q[h] for h in hands},
        "world": {"universe_id": setup.universe_id,
                  "stations": {s: setup.T_W_S[s] for s in STATION_SERIALS[:stations]}},
        "board": {"T_C_Board": setup.T_C_Board()},
        "test": {"passed": True},
        "inputs": {"rig": used_rig_values(rig, hands), "stereo": {"path": str(paths["stereo"]),
                                                                    "sha256": sha256(paths["stereo"])},
                   "layout": {h: {"path": str(paths["cube_" + h]), "sha256": sha256(paths["cube_" + h])}
                              for h in hands},
                   "fit": [recording(t) for t in fit], "test": [recording(t) for t in test]}})


def write_head(root: str | Path, setup: Setup, stations: int = 4) -> Path:
    root = Path(root)
    stand = root / "calib" / "stand.json"
    if not stand.exists():
        write_stand(root, setup, stations)
    paths = write_calib(root, setup, stations)
    return dump(root / "calib" / "head.json", {
        "stage": "head", "date": "2026-12-30", "T_H_C": setup.T_H_C, "test": {"passed": True},
        "stand_json": {"path": str(stand), "sha256": sha256(stand)},
        "inputs": {"stereo": {"sha256": sha256(paths["stereo"])},
                   "layout": {h: {"sha256": sha256(paths["cube_" + h])} for h in ("right", "left")},
                   "fit": [], "test": []}})


# ------------------------------------------------------------------ build one take
def plan_record(plan):
    return {k: (sorted(v) if k == "faults" else v) for k, v in plan.items() if k not in ("T_W_C", "T_G_Q")}


def build(root, kind, *, stage="stand", hands=("right",), stations=4, seed=0, setup_seed=0, output="poses",
          faults=(), name=None, seconds=None, n_poses=None, direction="across", blur=None, exposure_us=1000,
          noise=1.0, drift_ppm=50.0, reference=True, part="fit", board="A3", frames_per_place=3, reuse_of=None):
    """Make one take under `root` and return the paths. See FAKE.md.

    noise: 1 = SPEC noise of Vive and cube corners, 0 = none (to test conventions).
    """
    root = Path(root)
    faults = set([faults] if isinstance(faults, str) else faults)
    if kind not in KINDS:
        raise ValueError(f"unknown plan kind {kind!r}; known: {KINDS}")
    if faults - set(FAULTS):
        raise ValueError(f"unknown faults {sorted(faults - set(FAULTS))}")
    if output not in ("poses", "video"):
        raise ValueError("output is 'poses' or 'video'")
    if faults & VIDEO_ONLY and output != "video":
        raise ValueError(f"{sorted(faults & VIDEO_ONLY)} only show in pictures: use output='video'")
    hands = (hands,) if isinstance(hands, str) else tuple(hands)
    name = name or f"{kind}_{stage}_{seed}" + ("_" + "_".join(sorted(faults)) if faults else "")
    setup = Setup(setup_seed)
    take = root / "takes" / name
    session = root / "sessions" / f"{name}-decrypted"
    if take.exists() or session.exists():
        raise FileExistsError(f"{take} or {session} exists already")
    if blur is None:
        blur = float(rng_for("blur", seed, kind).uniform(0.6, 1.5))
        if faults & {"lens_side_plus", "lens_side_minus", "overexposed"}:
            blur = 0.9
    if "knock" in faults and seconds is None:
        seconds = 84.5                    # kind still: the log is 5.5 s longer than this, so 90 s
    if "drift_150" in faults:
        drift_ppm, seconds = 150.0, max(seconds or 0, 310.0)   # the segments end a little early
    plan = dict(kind=kind, stage=stage, hands=hands, stations=stations, seed=seed, setup_seed=setup_seed,
                output=output, faults=faults, seconds=seconds, direction=direction, blur_px=blur,
                exposure_us=exposure_us, noise=noise, drift_ppm=drift_ppm, reference=reference, part=part,
                board=board, frames_per_place=frames_per_place,
                n_poses=n_poses or (20 if kind == "test20" else 30), board_in_view=kind not in ("layout", "bar"))
    stereo_paths = write_calib(root, setup, stations, board)
    if kind == "board":
        return build_board(root, setup, plan, name)
    if "reused" in faults:
        return copy_take(reuse_of, root, name)

    T_W_C = setup.T_W_C.copy()
    if "camera_moved" in faults:
        T_W_C[:3, 3] += [0.005, 0, 0]
    plan["T_W_C"] = T_W_C
    T_G_Q = {h: setup.T_G_Q[h].copy() for h in ("right", "left")}
    if "tracker_90" in faults:
        for h in T_G_Q:
            T_G_Q[h] = make(Rot.from_euler("z", 90, degrees=True).as_matrix()) @ T_G_Q[h]
    plan["T_G_Q"] = T_G_Q

    sc = build_script(plan, setup)
    mo = Motion(sc, setup, plan, hands)
    duration = min(sc.t, seconds) if kind == "clip" and seconds else sc.t     # a clip is cut exactly
    pictures, t0_pts = timing_rows(plan, duration, sc)
    times, main = usable_times(pictures)
    clock = Clock(t0_pts, drift_ppm)
    started_ms = 1_798_600_000_000 + seed * 3_600_000

    session.mkdir(parents=True)
    take.mkdir(parents=True)
    write_timing(session / "h265_frame_meta.csv", pictures, plan)
    write_meta(session, len(pictures), started_ms, duration)
    serial = CAMERA_SERIAL
    blob = bytearray(calibration_bytes(setup, serial, 7 if "version" in faults else 2))
    if "crc" in faults:
        blob[200] ^= 0x01
    (session / "stereo_calibration.bin").write_bytes(bytes(blob))

    n_video = len(pictures) - (3 if "fewer_pictures" in faults else 0)
    if output == "video":
        drawn = pictures[:n_video]
        render_video(session / "video.h265", setup, plan, mo, drawn, f"{name} {seed} {setup_seed}")
    else:
        size = (2560, 800) if "video_size" in faults else (3840, 1200)
        write_dummy_video(session / "video.h265", n_video, f"{name} {seed} {setup_seed}", size)

    if "vive_other_take" in faults:
        other = dict(plan, seed=seed + 1000, faults=faults - {"vive_other_take"})
        other_sc = build_script(other, setup)
        info = write_vive(take / "vive", setup, other, other_sc, Motion(other_sc, setup, other, hands), clock,
                          started_ms, duration)
    else:
        info = write_vive(take / "vive", setup, plan, sc, mo, clock, started_ms, duration)

    # truth at the picture times the files say (wrong on purpose only for gap_middle)
    taus = np.array([caps[0]["tau"] for caps in pictures])
    true_t = np.array([np.mean([c[0]["pts"][e] + c[0]["exp"][e] / 2 for e in (0, 1)]) for c in pictures])
    true_tau = (true_t - clock.t0) / 1e6
    T_C0_C = mo.T_C0_C(true_tau) if stage == "head" else np.tile(np.eye(4), (len(taus), 1, 1))
    T_C_Q = {}
    for h in hands:
        seen_tau = true_tau.copy()
        if "wrong_pairing" in faults:
            holds = [s for s in sc.segs if s["label"] == "hold"]
            for k, s in enumerate(holds):
                nxt = holds[(k + 1) % len(holds)]
                inside = (true_tau >= s["t0"]) & (true_tau <= s["t1"])
                seen_tau[inside] = 0.5 * (nxt["t0"] + nxt["t1"])
        world_cube = setup.T_W_C @ mo.T_C0_Q(setup, h, seen_tau)
        T_C_Q[h] = inv(T_C0_C) @ inv(T_W_C) @ world_cube

    if output == "poses":
        per_hand = {h: solve_cube_poses(setup, plan, h, T_C_Q[h], noise, rng_for("cube", seed, kind, h))
                    for h in hands}
        counts = write_cube_csv(take / "cube.csv", times, per_hand)
        write_cube_json(take, session, root, setup, plan, stereo_paths, times, main, counts, pictures)

    rig_path = stereo_paths["rig"]
    if faults & {"serials_swapped", "serial_null", "unmeasured", "head_serial_late"}:
        rig_path = dump(root / f"rig_{name}.json", rig_dict(setup, faults=faults))
    stereo = stereo_paths["stereo"]
    if "other_camera" in faults:
        stereo = dump(root / "calib" / "head_camera_ORS-OTHER9.json", stereo_dict(setup, "ORS-OTHER9"))
    if "encrypted" in faults:
        for f in ("video.h265", "h265_frame_meta.csv", "stereo_calibration.bin"):
            p = session / f
            p.with_name(f + ".srx").write_bytes(b"SRXE1" + rng_for("srx", f).bytes(256))
            p.unlink()

    G = info["G"]
    truth = {
        "plan": plan_record(plan),
        "clock": {"a_us": clock.a, "b": clock.b, "t0_ego_us": clock.t0, "drift_ppm": drift_ppm,
                  "offset_s": (clock.a - clock.t0) / 1e6},
        "line_through_start_end": line_through_bursts(sc, clock, info["delay_s_at_bursts"]),
        "delay_s_at_bursts": info["delay_s_at_bursts"], "events": info["events"],
        "T_G_Q": {h: T_G_Q[h] for h in ("right", "left")}, "T_W_C": G @ T_W_C, "T_H_C": setup.T_H_C,
        "T_Q_B": setup.T_Q_B, "T_Q_M": {h: setup.T_Q_M[h] for h in ("right", "left")},
        "T_C_Board": setup.T_C_Board(T_W_C),
        "K0": setup.K0, "D0": setup.D0, "K1": setup.K1, "D1": setup.D1, "T_C1_C0": setup.T_C1_C0,
        "segments": [{k: s[k] for k in ("t0", "t1", "label", "type") } | {k: s[k] for k in ("hold", "mark") if k in s}
                     for s in sc.segs],
        "n_holds": len({s["hold"] for s in sc.segs if "hold" in s}),
        "expected_poses": plan["n_poses"] if kind in ("poses30", "test20") else None,
        "bursts": [{"tau0": s["t0"], "tau1": s["t1"], "t_ego_us": [clock.t0 + 1e6 * s["t0"], clock.t0 + 1e6 * s["t1"]]}
                   for s in sc.segs if s["label"] == "burst"],
        "pictures": {"t_true_us": true_t, "t_written_us": times, "main_stretch": list(main),
                     "T_C_Q": {h: T_C_Q[h] for h in hands}, "T_W_C_t": G @ T_W_C @ T_C0_C},
    }
    truth_path = dump(root / "truth" / name / "truth.json", truth)
    return dict(name=name, root=root, take=take, session=session, rig=rig_path, stereo=stereo,
                layout={h: stereo_paths["cube_" + h] for h in hands}, calib=root / "calib", truth=truth_path)


def line_through_bursts(sc, clock, delays):
    """the clock line a perfect burst match would find: it cannot tell the Vive delay from the clock"""
    bursts = [s for s in sc.segs if s["label"] == "burst"]
    if len(bursts) < 2:
        return None
    mids = [0.5 * (s["t0"] + s["t1"]) for s in (bursts[0], bursts[-1])]
    y = [clock.pc_us(m) + 1e6 * d for m, d in zip(mids, (delays[0], delays[-1]))]
    x = [clock.t0 + 1e6 * m for m in mids]
    b = (y[1] - y[0]) / (x[1] - x[0])
    return {"a_us": y[0] - b * (x[0] - clock.t0), "b": b, "t0_ego_us": clock.t0}


def write_cube_json(take, session, root, setup, plan, paths, times, main, counts, pictures):
    faults, hands = plan["faults"], plan["hands"]
    r = rng_for("board_noise", plan["seed"], plan["kind"])

    def entry(p, **more):
        return {"path": str(p), "sha256": sha256(p), **more}

    if "factory" in faults:
        stereo = entry(session / "stereo_calibration.bin", source="factory", serial=CAMERA_SERIAL, passed=None)
    elif "mixed_stereo" in faults:
        other = copy.copy(setup)
        other.K0 = setup.K0 + np.array([[0.2, 0, 0], [0, 0.2, 0], [0, 0, 0]])
        p = dump(root / "calib" / "older" / f"head_camera_{CAMERA_SERIAL}.json", stereo_dict(other, CAMERA_SERIAL))
        stereo = entry(p, source="own5", serial=CAMERA_SERIAL, passed=True)
    else:
        stereo = entry(paths["stereo"], source="own5", serial=CAMERA_SERIAL, passed=True)
    cad = "cad_layout" in faults
    board = None
    if plan["stage"] == "stand" and "no_board" not in faults:
        T = setup.T_C_Board(plan["T_W_C"])
        board = {}
        for end in ("start", "end"):
            d = make(Rot.from_rotvec(np.radians(r.normal(0, 0.01, 3) * plan["noise"])).as_matrix(),
                     r.normal(0, 0.05e-3, 3) * plan["noise"])
            board[end] = {"T_C_Board": T @ d, "corners": 35}
    have = [t for t in times if t is not None]
    # SPEC? 4.3 does not give the key names of cube.json
    dump(take / "cube.json", {
        "inputs": {"session": str(session),
                   "video": entry(session / "video.h265"),
                   "timing": entry(session / "h265_frame_meta.csv"),
                   "rig": entry(paths["rig"]),
                   "stereo": stereo,
                   "layout": {h: ("cad" if cad else entry(paths["cube_" + h])) for h in hands}},
        "ego": {"pictures": len(pictures), "main_stretch": list(main),
                "seconds_before_first_time": next((v * PERIOD for v, t in enumerate(times) if t is not None), None),
                "share_without_time": 1 - len(have) / max(len(times), 1),
                "median_exposure_us": plan["exposure_us"]},
        "epipolar_miss_px": 0.3, "eye_order": "ok",
        "layout_source": "cad" if cad else "layout",
        "counts": counts, "board": board})


def copy_take(source, root, name):
    """a byte copy of an existing take under a new name (planted fault `reused`)"""
    import shutil

    if source is None:
        raise ValueError("fault 'reused' needs reuse_of=<a take returned by build()>")
    take = Path(root) / "takes" / name
    shutil.copytree(source["take"], take)
    truth = Path(root) / "truth" / name / "truth.json"
    truth.parent.mkdir(parents=True)
    shutil.copy(source["truth"], truth)
    return dict(source, name=name, take=take, truth=truth)


def main():
    ap = argparse.ArgumentParser(description="Make one made-up take. Example: python tests/fake.py --out /tmp/x "
                                             "--kind poses30 --hands right left --seed 1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--kind", required=True, choices=KINDS)
    ap.add_argument("--stage", default="stand", choices=("stand", "head"))
    ap.add_argument("--hands", nargs="+", default=["right"], choices=("right", "left"))
    ap.add_argument("--stations", type=int, default=4, choices=(2, 4))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", default="poses", choices=("poses", "video"))
    ap.add_argument("--fault", nargs="*", default=[], choices=sorted(FAULTS))
    ap.add_argument("--seconds", type=float)
    a = ap.parse_args()
    got = build(a.out, a.kind, stage=a.stage, hands=a.hands, stations=a.stations, seed=a.seed, output=a.output,
                faults=a.fault, seconds=a.seconds)
    for k, v in got.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
