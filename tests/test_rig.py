"""vb.rig: the frames file (direction and units proved with hand-calculated points), rig.json
checks, calibration files built by hand, and vb.stop."""
import json
import shutil
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from vb import geom
from vb.rig import load_rig, load_stereo
from vb.stop import Stop, run_main

ROOT = Path(__file__).resolve().parents[1]
RIGHT, LEFT = (20, 21, 22, 26, 29), (23, 24, 25, 27, 30)
# SPEC section 2, typed by hand: ID -> (outward normal, direction of the print's top edge, mm out)
# cube axes: x to the wearer's right, y to the fingertips, z up
FACES = {}
for back, top, lo, hi, under in ((21, 22, 20, 26, 29), (24, 25, 27, 23, 30)):
    FACES[back] = ((0, -1, 0), (0, 0, 1), 23.0)
    FACES[top] = ((0, 0, 1), (0, 1, 0), 22.6)
    FACES[lo] = ((-1, 0, 0), (0, 0, 1), 22.6)
    FACES[hi] = ((1, 0, 0), (0, 0, 1), 22.6)
    FACES[under] = ((0, 0, -1), (0, -1, 0), 22.6)


@pytest.fixture(scope="module")
def rig():
    return load_rig(ROOT / "rig.json")


def test_ids(rig):
    assert rig.ids("right") == list(RIGHT) and rig.ids("left") == list(LEFT)
    assert rig.hand_of(26) == "right" and rig.hand_of(27) == "left" and rig.hand_of(28) is None
    assert rig.side_m(30) == 0.038 and rig.size_measured("right") is False


def test_faces_by_hand(rig):
    for i, (normal, up, out) in FACES.items():
        T = rig.T_Q_M(rig.hand_of(i), i)
        assert np.allclose(T[:3, 3], 0.001 * out * np.array(normal), atol=2e-5), i
        assert np.allclose(T[:3, 2], normal, atol=1e-5), i
        assert np.allclose(T[:3, 1], up, atol=1e-5), i


def test_direction_of_frames_file(rig):
    # cube in base_link: tilted 20 degrees nose-down about x. A point 22.6 mm above the cube
    # centre must land at the top face, computed here with plain trigonometry.
    s, c = np.sin(np.radians(20)), np.cos(np.radians(20))
    p = rig.T_B_Q @ [0, 0, 0.0226, 1]
    assert np.allclose(1000 * p[:3], [0, -53.9983 + 22.6 * s, -3.6848 + 22.6 * c], atol=1e-2)
    assert np.allclose(1000 * p[:3], [0, -46.2691, 17.5524], atol=1e-2)   # "cube_top" in the file


def test_tracker_chain(rig):
    for hand, x in (("right", 0.071), ("left", -0.071)):
        T_B_G = rig.T_B_G_cad(hand)
        assert np.allclose(T_B_G[:3, 3], [x, 0.0154, 0.060], atol=1e-6)
        T_G_Q = rig.T_G_Q_cad(hand)
        d, a = geom.pose_error(T_B_G @ T_G_Q, rig.T_B_Q)   # two entries of the CAD file must agree
        assert d < 2e-5 and np.degrees(a) < 0.01


def write_rig(tmp_path, change):
    (tmp_path / "design").mkdir(exist_ok=True)
    for name in ("frames_V11.json", "frames_vive.json"):
        shutil.copy(ROOT / "design" / name, tmp_path / "design" / name)
    data = json.loads((ROOT / "rig.json").read_text())
    change(data)
    (tmp_path / "rig.json").write_text(json.dumps(data))
    return tmp_path / "rig.json"


def m(d, hand, i):
    return d[hand]["markers"][str(i)]


@pytest.mark.parametrize("change", [
    lambda d: d["left"]["markers"].update({"20": m(d, "left", 23)}),
    lambda d: d["right"]["markers"].update({"28": d["right"]["markers"].pop("29")}),
    lambda d: m(d, "right", 20).update(face="cube_nose"),
    lambda d: (m(d, "right", 20).update(face="cube_right"), m(d, "right", 26).update(face="cube_left")),
    lambda d: (d["right"].update(tracker_serial="A"), d["head"].update(tracker_serial="A")),
    lambda d: m(d, "right", 20).update(measured=True),
    lambda d: d.pop("frames_file"),
])
def test_bad_rig(tmp_path, change):
    with pytest.raises(Stop) as e:
        load_rig(write_rig(tmp_path, change))
    assert e.value.code == "rig_field"


def test_measured_kinds(tmp_path):
    def change(d):
        for i in RIGHT:
            m(d, "right", i)["measured"] = "caliper"
        m(d, "right", 22)["measured"] = "bars"
    assert load_rig(write_rig(tmp_path, change)).size_measured("right") == "bars"


def test_layout(tmp_path, rig):
    r = load_rig(ROOT / "rig.json")
    T = r.T_Q_M("right", 21)
    T[0, 3] += 0.001
    f = tmp_path / "cube_right.json"
    f.write_text(json.dumps({"hand": "right", "markers": {"21": {"T_Q_M": T.tolist()}}}))
    r.use_layout(f)
    assert np.allclose(r.T_Q_M("right", 21), T) and r.layout_source["right"] == str(f)
    assert np.allclose(r.T_Q_M("right", 22), rig.T_Q_M("right", 22))
    f.write_text(json.dumps({"hand": "left", "markers": {"21": {"T_Q_M": T.tolist()}}}))
    with pytest.raises(Stop):
        r.use_layout(f)


def calib_file(version, payload, serial=b"CAM-1"):
    head = b"ZXCZ" + struct.pack("<II", version, len(payload)) + serial.ljust(52, b"\0")
    return head + payload + struct.pack("<I", zlib.crc32(head + payload))


V1 = np.r_[[600, 0, 960, 0, 601, 600, 0, 0, 1], np.arange(8) / 100, [602, 0, 961, 0, 603, 599, 0, 0, 1],
           np.zeros(8), np.eye(3).ravel(), [-60.6, 0.2, -1.0], np.zeros(112 - 46)].astype("<f8").tobytes()


def yaml_text(T1):
    cam = lambda n: (f"cam{n}:\n  T_cam_imu:\n  - [1, 0, 0, 0.0{n}]\n  - [0, 1, 0, 0]\n  - [0, 0, 1, 0]\n"
                     f"  - [0, 0, 0, 1]\n  distortion_coeffs: [0.04, -0.02, 0.001, 0.002, 0.0]\n"
                     f"  intrinsics: [65{n}.5, 651.0, 940.0, 585.0]\n  resolution: [1920, 1200]\n")
    rows = "".join(f"  - [{', '.join(map(str, r))}]\n" for r in T1)
    return ("# text\n" + cam(0) + cam(1) + "  T_cn_cnm1:\n" + rows + "openrobot:\n  x: [1, 2, 3]\n").encode()


def test_stereo_files(tmp_path):
    p = tmp_path / "s.bin"
    p.write_bytes(calib_file(1, V1))
    s = load_stereo(p)
    assert s.size is None and s.serial == "CAM-1" and s.source == "factory" and s.T_C0_IMU is None
    assert np.allclose(s.T_C1_C0[:3, 3], [-0.0606, 0.0002, -0.001]) and s.K1[0, 0] == 602
    assert np.allclose(s.D0, np.arange(8) / 100)
    T1 = np.eye(4)
    T1[0, 3] = -0.0606
    p.write_bytes(calib_file(2, yaml_text(T1)))
    s = load_stereo(p)
    assert s.size == (1920, 1200) and s.K0[0, 0] == 650.5 and s.K1[0, 0] == 651.5
    assert len(s.D1) == 5 and np.allclose(s.T_C1_C0, T1) and s.T_C0_IMU[0, 3] == 0
    own = tmp_path / "head_camera_CAM-1.json"
    own.write_text(json.dumps({"K0": s.K0.tolist(), "D0": s.D0.tolist(), "K1": s.K1.tolist(),
                               "D1": s.D1.tolist(), "T_C1_C0": s.T_C1_C0.tolist(), "size": [1920, 1200],
                               "serial": "CAM-1", "source": "own5", "T_C0_IMU": None}))
    assert load_stereo(own).source == "own5"


@pytest.mark.parametrize("data,code", [
    (calib_file(1, V1)[:-1] + b"x", "crc"),
    (calib_file(1, V1)[:500], "crc"),
    (calib_file(3, V1), "version"),
    (b"nothing", "version"),
])
def test_bad_stereo(tmp_path, data, code):
    p = tmp_path / "s.bin"
    p.write_bytes(data)
    with pytest.raises(Stop) as e:
        load_stereo(p)
    assert e.value.code == code


def test_run_main(capsys):
    def fail():
        raise Stop("crc", "do this")
    assert run_main(fail) == 2
    assert capsys.readouterr().err.strip() == "STOP [crc]: do this"
    assert run_main(lambda: None) == 0
