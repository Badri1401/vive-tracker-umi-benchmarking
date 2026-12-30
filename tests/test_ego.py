"""vb.ego: timing rules on hand-made timing files, pictures from a tiny video, the head camera
checks on drawn pictures, and the real recordings of SPEC 8.2."""
import csv
import struct
import subprocess
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from vb import ego, geom, limits
from vb.cube_pose import CubePose, _bits, _measure_edges, find_markers, make_detector
from vb.rig import Stereo, load_rig, load_stereo
from vb.stop import Stop

ROOT = Path(__file__).resolve().parents[1]
P = 33333
FIELDS = "video_frame,sensor_idx,side,frame_id,frame_pts_us,exposure_us,valid_flags,exposure_start_pts_us".split(",")


def timing_rows(n, edit=None):
    """Two rows per picture; edit(v, eye, row) may change or return extra rows."""
    rows = []
    for v in range(n):
        for eye in (0, 1):
            t = 1_000_000 + v * P + eye * 14
            r = dict(zip(FIELDS, (v, eye, ("left", "right")[eye], v, t, 1000, 31, t)))
            rows.extend(edit(v, eye, r) if edit else [r])
    return rows


def shift(r, pictures):
    r["frame_pts_us"] += pictures * P
    r["exposure_start_pts_us"] += pictures * P


def write_timing(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    return path


def test_times_and_bad_rows(tmp_path):
    def edit(v, eye, r):
        if v < 5:
            r.update(valid_flags=3, exposure_us=0, exposure_start_pts_us=0)
            r["frame_pts_us"] += 10000 - eye * 8000
        if v == 10 and eye == 1:
            r["frame_pts_us"] += 300                      # eyes disagree
            r["exposure_start_pts_us"] += 300
        if v == 12 and eye == 0:
            r["exposure_start_pts_us"] += 1
        if v == 14:
            r["exposure_us"] = 0
        return [r]
    t = ego.read_timing(write_timing(tmp_path / "a.csv", timing_rows(40, edit)))
    assert t.pictures == 40 and np.flatnonzero(~np.isfinite(t.t_us)).tolist() == [0, 1, 2, 3, 4, 10, 12, 14]
    assert t.t_us[5] == 1_000_000 + 5 * P + 7 + 500       # mean of the eyes + exposure / 2
    assert t.stretches == [(5, 39)] and t.gaps == [] and t.main_stretch == (5, 39)
    assert t.seconds_before_first == pytest.approx((5 * P - 8000 - 2000) / 1e6, abs=0.01)
    assert t.median_exposure_us == 1000


def test_gap_double_row_and_slip(tmp_path):
    def edit(v, eye, r):
        if v >= 30:
            shift(r, 40)                                  # hole of 40 pictures in time
        if v == 70:
            return [r, dict(r, frame_id=1000)] if eye == 0 else [r]
        return [r]
    t = ego.read_timing(write_timing(tmp_path / "a.csv", timing_rows(200, edit)))
    assert t.gaps == [30] and t.double_rows == [70]
    assert np.flatnonzero(~np.isfinite(t.t_us)).tolist() == list(range(30, 40)) + [70]
    assert t.stretches == [(0, 29), (40, 69), (71, 199)] and t.main_stretch == (71, 199)


def test_time_backwards_and_small_jitter(tmp_path):
    def edit(v, eye, r):
        if v >= 20:
            shift(r, -3)
        if v == 5:
            r["frame_pts_us"] += 8000                     # under 0.3 periods
            r["exposure_start_pts_us"] += 8000
        return [r]
    t = ego.read_timing(write_timing(tmp_path / "a.csv", timing_rows(60, edit)))
    assert t.gaps == [20] and t.stretches == [(0, 19), (30, 59)]


def calibration(path, serial=b"CAM-1"):
    cam = lambda n: (f"cam{n}:\n  distortion_coeffs: [0, 0, 0, 0, 0]\n  intrinsics: [80, 80, 64, 32]\n"
                     f"  resolution: [128, 64]\n")
    text = cam(0) + cam(1) + ("  T_cn_cnm1:\n  - [1, 0, 0, -0.06]\n  - [0, 1, 0, 0]\n"
                              "  - [0, 0, 1, 0]\n  - [0, 0, 0, 1]\n")
    head = b"ZXCZ" + struct.pack("<II", 2, len(text)) + serial.ljust(52, b"\0")
    path.write_bytes(head + text.encode() + struct.pack("<I", zlib.crc32(head + text.encode())))


def make_session(folder, pictures=12, rows=None, size=(256, 64)):
    """A session with a tiny video; picture v has brightness 20 + 10 v left, 200 - 10 v right."""
    folder.mkdir()
    calibration(folder / "stereo_calibration.bin")
    write_timing(folder / "h265_frame_meta.csv", timing_rows(rows or pictures))
    w, h = size
    raw = b"".join(np.hstack([np.full((h, w // 2), 20 + 10 * v), np.full((h, w // 2), 200 - 10 * v)])
                   .astype(np.uint8).tobytes() for v in range(pictures))
    subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-f", "rawvideo", "-pix_fmt", "gray",
                    "-s", f"{w}x{h}", "-r", "30", "-i", "-", "-c:v", "libx265", "-x265-params",
                    "pools=1:frame-threads=1:rc-lookahead=0:bframes=0:ref=1:log-level=none",
                    "-pix_fmt", "yuv420p", str(folder / "video.h265")], input=raw, check=True)
    return folder


def stereo_of(folder):
    return load_stereo(folder / "stereo_calibration.bin")


@pytest.mark.video
def test_frames(tmp_path, monkeypatch):
    folder = make_session(tmp_path / "s")
    session = ego.EgoSession(folder, stereo_of(folder))
    got = list(session.frames(2, 9, 3))
    assert [g[0] for g in got] == [2, 5, 8] and got[0][1] == 1_000_000 + 2 * P + 507
    for v, _, left, right in got:
        assert left.shape == right.shape == (64, 128)
        assert abs(left.mean() - (20 + 10 * v)) < 4 and abs(right.mean() - (200 - 10 * v)) < 4
    assert [g[0] for g in session.frames()] == list(range(12))
    processes = []
    real = subprocess.Popen
    monkeypatch.setattr(ego.subprocess, "Popen", lambda *a, **k: processes.append(real(*a, **k)) or processes[-1])
    for _ in session.frames():
        break                                              # generator is closed by the loop's end
    assert processes[0].poll() is not None                 # ffmpeg has ended
    s = session.summary()
    assert s["pictures"] == 12 and s["serial"] == "CAM-1" and s["stretches"][0]["share_without_time"] == 0


@pytest.mark.video
@pytest.mark.parametrize("rows", [13, 11])
def test_count(tmp_path, rows):
    folder = make_session(tmp_path / "s", 12, rows)
    with pytest.raises(Stop) as e:
        ego.EgoSession(folder, stereo_of(folder))
    assert e.value.code == "count"


@pytest.mark.video
def test_size_serial_encrypted(tmp_path):
    folder = make_session(tmp_path / "s")
    stereo = stereo_of(folder)
    for bad, code in ((stereo._replace(size=(1920, 1200)), "size"), (stereo._replace(serial="CAM-2"), "serial")):
        with pytest.raises(Stop) as e:
            ego.EgoSession(folder, bad)
        assert e.value.code == code
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "video.h265.srx").write_bytes(b"x")
    with pytest.raises(Stop) as e:
        ego.EgoSession(locked, stereo)
    assert e.value.code == "encrypted"


# ---- head camera checks on drawn pictures --------------------------------------------------
K = np.array([[600.0, 0, 480], [0, 600, 300], [0, 0, 1]])
TRUE = Stereo(K, np.zeros(5), K, np.zeros(5), geom.make(np.eye(3), [-0.06, 0, 0]), (960, 600), "X", "factory", None)


def texture(seed):
    noise = np.random.default_rng(seed).integers(0, 256, (150, 240)).astype(np.uint8)
    return cv2.GaussianBlur(cv2.resize(noise, (960, 600), interpolation=cv2.INTER_CUBIC), (0, 0), 0.8)


def views(seed, stereo=TRUE):
    """Far wall in the upper half, near table in the lower half, seen by both eyes."""
    base = texture(seed)
    y, x = np.mgrid[0:600, 0:960].astype(np.float32)
    disparity = np.where(y < 300, 600 * 0.06 / 3.0, 600 * 0.06 / 0.8).astype(np.float32)
    return base, cv2.remap(base, x + disparity, y, cv2.INTER_LINEAR)


@pytest.fixture(scope="module")
def pairs():
    return [views(s) for s in range(5)]


def test_first_half_is_left(pairs):
    assert ego.first_half_is_left(pairs) is True
    assert ego.first_half_is_left([(b, a) for a, b in pairs]) is False
    assert ego.first_half_is_left([np.hstack(p) for p in pairs]) is True
    assert ego.first_half_is_left([(np.zeros((600, 960), np.uint8),) * 2]) is None


def test_check_stereo(pairs):
    left, right = [p[0] for p in pairs], [p[1] for p in pairs]
    good = ego.check_stereo(TRUE, left, right)
    assert good.status == "ok" and good.median_px < 0.3 and good.matches >= 200
    # the lens is 0.5 degrees turned "up" against the file
    R = cv2.Rodrigues(np.array([np.radians(0.5), 0, 0]))[0]
    turned = TRUE._replace(T_C1_C0=geom.make(R, 0) @ TRUE.T_C1_C0)
    with pytest.raises(Stop) as e:
        ego.check_stereo(turned, left, right)
    assert e.value.code == "calibration_misfit"
    assert ego.check_stereo(TRUE, left[:4], right[:4]).status == "not checked"
    flat = [np.zeros((600, 960), np.uint8)] * 5
    assert ego.check_stereo(TRUE, flat, flat).status == "not checked"


def test_check_distance(monkeypatch):
    poses = lambda r, n=50: [CubePose("right", depth_ratio=r)] * n + [CubePose("right"), None]
    assert ego.check_distance(poses(0.02, 49)).status == "not checked"
    monkeypatch.setattr(limits, "DISTANCE_CONFIRMED", False)
    c = ego.check_distance(poses(0.02))
    assert c.status == "distance_unconfirmed" and c.red and "+2.00 %" in c.line
    monkeypatch.setattr(limits, "DISTANCE_CONFIRMED", True)
    assert not ego.check_distance(poses(0.004)).red
    assert ego.check_distance(poses(-0.007)).status == "red"
    for value in (0.012, -0.012):
        with pytest.raises(Stop) as e:
            ego.check_distance(poses(value))
        assert e.value.code == "distance_mismatch"


def test_check_eye_order():
    A = [geom.make(geom.exp_so3([0.1, 0.2, 0.3]), [0.1, 0, 0.5])] * 20
    seen = lambda x: [geom.make(np.eye(3), [x, 0, 0]) @ a for a in A]
    assert ego.check_eye_order(A, seen(-0.062)).x_mm == pytest.approx(-62)
    assert ego.check_eye_order(A[:19], seen(-0.06)[:19]).status == "not checked"
    assert ego.check_eye_order(A, [None] * 20).status == "not checked"
    for x, code in ((0.058, "eyes_swapped"), (-0.03, "calibration_misfit"), (0.0, "calibration_misfit")):
        with pytest.raises(Stop) as e:
            ego.check_eye_order(A, seen(x))
        assert e.value.code == code


# ---- real recordings, SPEC 8.2; which ones: tests/local_recordings.json -------------------------
def picked(session, wanted):
    got = list(session.frames(wanted[0], wanted[-1] + 1, wanted[1] - wanted[0]))
    return [g[2] for g in got], [g[3] for g in got]


@pytest.mark.parametrize("key", ["jumps_one", "jumps_two"])
def test_real_times(real_data, key):
    want, folder = real_data(key)
    stereo = load_stereo(folder / "stereo_calibration.bin")        # version 1, CRC checked
    assert stereo.size is None and stereo.serial == want["camera"]
    assert 0.05 < -stereo.T_C1_C0[0, 3] < 0.07
    session = ego.EgoSession(folder, stereo)
    assert session.pictures == want["pictures"] and session.picture_size == (1920, 1200)
    tm = session.timing
    assert tm.double_rows == want["double_rows"] and tm.gaps == want["gaps"]
    # the 10 pictures after each gap have no time, and the long stretch starts after them
    assert session.main_stretch == (want["gaps"][-1] + 10, want["pictures"] - 1)
    assert np.isnan(session.t_us[: session.main_stretch[0]]).all()


def test_real_late_start(real_data):
    want, folder = real_data("late_start")
    t = ego.read_timing(folder / "h265_frame_meta.csv")
    assert t.pictures == want["pictures"] and t.gaps == []
    assert int(np.sum(~np.isfinite(t.t_us))) == want["without_time"]
    assert t.seconds_before_first == pytest.approx(want["seconds_before_first"], abs=0.01)
    assert load_stereo(folder / "stereo_calibration.bin").size == (1920, 1200)


@pytest.mark.video
def test_real_misfit_and_eye_order(real_data):
    _, folder = real_data("jumps_two")
    session = ego.EgoSession(folder, load_stereo(folder / "stereo_calibration.bin"))
    left, right = picked(session, [60, 180, 300, 420, 540])
    assert ego.first_half_is_left(list(zip(left, right))) is True
    with pytest.raises(Stop) as e:
        ego.check_stereo(session.stereo, left, right)
    assert e.value.code == "calibration_misfit"
    print(e.value.text)


@pytest.mark.video
def test_real_old_cubes(real_data):
    _, folder = real_data("old_cubes")
    session = ego.EgoSession(folder, load_stereo(folder / "stereo_calibration.bin"))
    seen = [set(), set()]
    for _, _, left, right in session.frames(0, None, 20):
        for eye, img in enumerate((left, right)):
            seen[eye] |= set(find_markers(img).raw)
    assert set(range(6)) <= seen[0] and set(range(6)) <= seen[1], seen
    a = session.main_stretch[0]
    with pytest.raises(Stop) as e:
        ego.check_stereo(session.stereo, *picked(session, [a + 100 * k for k in range(1, 6)]))
    assert e.value.code == "calibration_misfit"
    print(e.value.text)


def test_real_five_pictures(real_data):
    """IDs: what the detector of SPEC 3.6 sees (a regression list, not an independent truth). Edge
    correction: the found markers are about 3 % too small (checks/corner_methods.txt)."""
    want, folder = real_data("five_pictures")
    growth = []
    for name, ids in want["ids"].items():
        gray = cv2.imread(str(folder / name), 0)
        corners, found, _ = make_detector().detectMarkers(gray)
        assert sorted(int(i) for i in found.ravel()) == ids
        assert len(ids) > len(set(ids))                    # each picture shows a repeated ID
        for c, i in zip(corners, found.ravel()):           # every one, also both of a repeated ID
            result = _measure_edges(gray, c[0].astype(float), _bits("DICT_4X4_50", int(i)))
            if result is not None:
                side = lambda q: np.mean(np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1))
                growth.append(100 * (side(result[0]) / side(c[0]) - 1))
    print(f"real pictures: side grows by {np.median(growth):.2f} % (median of {len(growth)} markers)")
    assert len(growth) >= 20 and 1.5 < np.median(growth) < 4.5
