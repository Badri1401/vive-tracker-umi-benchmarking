"""SPEC 8.7: break the code on purpose, one thing at a time. Each check passes on the real code and
must fail on the broken one."""
import json
import types

import cv2
import numpy as np
import pytest

import faultlib as F
import calib_offsets
import sync
from vb import cube_pose, ego, geom
from vb.rig import load_rig, load_stereo
from vb.stop import Stop


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    return F.good_takes(tmp_path_factory)


def check_picture_times(take):
    got = ego.EgoSession(take["session"], load_stereo(take["stereo"])).all_t_us
    want = json.loads(take["truth"].read_text())["pictures"]["t_written_us"]
    pairs = [(g, w) for g, w in zip(got, want) if w is not None and g is not None and np.isfinite(g)]
    assert len(pairs) > 100 and max(abs(g - w) for g, w in pairs) < 50


def check_offsets(good, out):
    code = calib_offsets.main(["--stage", "stand", "--fit", str(good["calib"]["take"]), "--test",
                               str(good["test"]["take"]), "--expected-fit", "30", "--expected-test", "20",
                               "--out", str(out)])
    assert code == 0
    got = json.loads(out.read_text())
    truth = json.loads(good["calib"]["truth"].read_text())
    for want, have in [(truth["T_W_C"], got["T_W_C"])] + [(truth["T_G_Q"][h], T) for h, T in got["T_G_Q"].items()]:
        m, rad = geom.pose_error(np.array(want), np.array(have))
        assert m < 0.0015 and np.degrees(rad) < 0.6


def check_corners(take):
    """Truth pose -> pixels of three faces in both eyes -> solve_cube must give the truth pose back."""
    rig, stereo = load_rig(take["rig"]), load_stereo(take["stereo"])
    truth = json.loads(take["truth"].read_text())["pictures"]["T_C_Q"]["right"]
    half = 0.019
    square = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])
    solved = 0
    for T_C_Q in np.array(truth)[::150]:
        eyes = []
        for K, D, T_cam in ((stereo.K0, stereo.D0, np.eye(4)), (stereo.K1, stereo.D1, stereo.T_C1_C0)):
            seen = {}
            for i in rig.ids("right"):
                T = T_cam @ T_C_Q @ rig.T_Q_M("right", i)
                if T[:3, 2] @ T[:3, 3] < -0.35 * np.linalg.norm(T[:3, 3]):       # the face looks at the lens
                    X = square @ T[:3, :3].T + T[:3, 3]
                    seen[i] = cv2.projectPoints(X, np.zeros(3), np.zeros(3), K, D)[0].reshape(4, 2)
            eyes.append(cube_pose.Found(corners=seen, raw=seen, how={i: "own" for i in seen}))
        if len(set(eyes[0].corners) & set(eyes[1].corners)) < 2:
            continue
        pose = cube_pose.solve_cube(rig, stereo, "right", *eyes)
        assert pose.T_C_Q is not None
        m, rad = geom.pose_error(T_C_Q, pose.T_C_Q)
        assert m < 0.001 and np.degrees(rad) < 0.4
        solved += 1
    assert solved >= 3


def test_exposure_left_out(good, monkeypatch):
    check_picture_times(good["calib"])
    real = ego._picture_time

    def start_of_exposure(rows):
        t = real(rows)
        return None if t is None else t - rows[0][2] / 2

    monkeypatch.setattr(ego, "_picture_time", start_of_exposure)
    with pytest.raises(AssertionError):
        check_picture_times(good["calib"])


def test_times_one_picture_off(good, monkeypatch):
    real = ego.read_timing

    def shifted(path):
        timing = real(path)
        return timing._replace(t_us=np.roll(timing.t_us, 1))

    monkeypatch.setattr(ego, "read_timing", shifted)
    with pytest.raises(AssertionError):
        check_picture_times(good["calib"])


def test_T_G_Q_inverted(good, tmp_path, monkeypatch):
    check_offsets(good, tmp_path / "ok.json")
    real = calib_offsets.joint_fit

    def inverted(*args, **kw):
        T_cam, G = real(*args, **kw)
        return T_cam, {h: geom.inv(T) for h, T in G.items()}

    monkeypatch.setattr(calib_offsets, "joint_fit", inverted)
    with pytest.raises(AssertionError):
        check_offsets(good, tmp_path / "broken.json")


def test_quaternion_w_first(good, tmp_path, monkeypatch):
    real = geom.R_from_quat
    monkeypatch.setattr(geom, "R_from_quat", lambda q: real(np.roll(np.asarray(q, float), -1)))
    with pytest.raises(AssertionError):
        check_offsets(good, tmp_path / "broken.json")


def test_z_up_wrong_sign(good, tmp_path, monkeypatch):
    monkeypatch.setattr(geom, "YUP_TO_ZUP", np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]))
    with pytest.raises(AssertionError):
        check_offsets(good, tmp_path / "broken.json")


def test_corner_order_turned(good, monkeypatch):
    check_corners(good["calib"])
    real = cube_pose.marker_corners
    monkeypatch.setattr(cube_pose, "marker_corners", lambda side: np.roll(real(side), 1, axis=0))
    with pytest.raises(AssertionError):
        check_corners(good["calib"])


def test_middle_burst_used_in_the_fit(tmp_path):
    """sync.py with its line fitted through all three bursts: the jump of the Vive delay moves it."""
    take = F.fake.build(tmp_path, "task", seconds=240, faults=("delay_jump",))
    source = (F.ROOT / "sync.py").read_text()
    mark = "    def pc_us(cam_s):\n"
    assert source.count(mark) == 1, "sync.py changed: put the mutation where the clock line is made"
    broken = types.ModuleType("sync_broken")
    broken.__file__ = str(F.ROOT / "sync.py")
    all_three = ("    tc = np.array([v[0] for v in fits.values()])\n"
                 "    off = np.array([offset_us(v[1].shift_s) for v in fits.values()])\n"
                 "    slope, zero = np.polyfit(tc, off, 1)\n"
                 "    b, a_us = 1.0 + slope / 1e6, t0_us + zero - (slope / 1e6) * 0.0\n\n")
    import sys
    sys.modules["sync_broken"] = broken          # dataclasses and NamedTuple look the module up
    exec(compile(source.replace(mark, all_three + mark), "sync_broken", "exec"), broken.__dict__)

    def check(module):
        module.main(["--take", str(take["take"]), "--stage", "stand", "--rig", str(take["rig"]), "--force"])
        got = json.loads((take["take"] / "sync.json").read_text())
        truth = json.loads(take["truth"].read_text())
        want = truth["line_through_start_end"]
        for burst in (truth["bursts"][0], truth["bursts"][-1]):
            t = sum(burst["t_ego_us"]) / 2
            error = ((got["a_us"] + got["b"] * (t - got["t0_ego_us"]))
                     - (want["a_us"] + want["b"] * (t - want["t0_ego_us"])))
            assert abs(error) < 100, f"{error / 1000:.2f} ms"

    check(sync)
    with pytest.raises(AssertionError):
        check(broken)


@pytest.mark.video
def test_eyes_exchanged(tmp_path, monkeypatch):
    import read_cube
    take = F.fake.build(tmp_path, "clip", output="video", seconds=4)
    argv = ["--session", str(take["session"]), "--rig", str(take["rig"]), "--stereo", str(take["stereo"]),
            "--layout", str(take["layout"]["right"]), "--out"]
    assert read_cube.main(argv + [str(tmp_path / "ok")]) in (0, None)
    real = ego.EgoSession.frames
    monkeypatch.setattr(ego.EgoSession, "frames",
                        lambda self, *a, **k: ((v, t, r, left) for v, t, left, r in real(self, *a, **k)))
    with pytest.raises(Stop) as stop:
        read_cube.main(argv + [str(tmp_path / "broken")])
    assert stop.value.code in ("eyes_swapped", "calibration_misfit")
    assert not (tmp_path / "broken" / "cube.csv").exists()
