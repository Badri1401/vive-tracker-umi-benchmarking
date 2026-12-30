"""make_urdf.py: read back and MuJoCo (SPEC 8, test 9)."""
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

import fake
import make_urdf
from test_calib_offsets import make
from vb import geom


def joint_pose(path, name):
    for j in ET.parse(path).getroot().findall("joint"):
        if j.find("child").get("link") == name:
            o = j.find("origin")
            return geom.make(Rotation.from_euler("xyz", np.array(o.get("rpy").split(), float)).as_matrix(),
                             np.array(o.get("xyz").split(), float)), j.find("parent").get("link")
    raise AssertionError(name)


def test_cad_only(tmp_path, capsys):
    assert make_urdf.main(["--out", str(tmp_path)]) == 0
    setup = fake.Setup(0)
    for hand, sign in (("right", 1), ("left", -1)):
        path = tmp_path / f"umi_v11_{hand}_vive.urdf"
        text = path.read_text()
        assert "CAD, not measured" in text
        T, parent = joint_pose(path, "vive_tracker")
        assert parent == "base_link" and np.allclose(T[:3, 3], [0.071 * sign, 0.0154, 0.060], atol=1e-6)
        assert f"Vive_Mount_{hand.upper()}_in_place.stl" in text
        assert f"Hand_Saddle_V11_{hand.capitalize()}Hand.stl" in text
        model = mujoco.MjModel.from_xml_path(str(path))
        assert model.nmesh >= 12 and model.stat.extent < 1.0      # metres, not millimetres
    assert not (tmp_path / "umi_head.urdf").exists()
    assert make_urdf.main(["--out", str(tmp_path)]) == 2 and "STOP [exists]" in capsys.readouterr().err


def test_measured_and_head(tmp_path):
    setup = fake.Setup(0)
    stand = fake.write_stand(tmp_path, setup)
    head = fake.write_head(tmp_path, setup)
    data = json.loads(head.read_text())
    data["inputs"]["stereo"]["path"] = str(tmp_path / "calib" / f"head_camera_{fake.CAMERA_SERIAL}.json")
    head.write_text(json.dumps(data))
    out = tmp_path / "out"
    assert make_urdf.main(["--calib", str(stand), "--out", str(out), "--rig", str(tmp_path / "rig.json")]) == 0
    for hand in ("right", "left"):
        T, _ = joint_pose(out / f"umi_v11_{hand}_vive.urdf", "vive_tracker")
        d, a = geom.pose_error(T, setup.T_B_Q @ geom.inv(setup.T_G_Q[hand]))
        assert d < 1e-5 and np.degrees(a) < 0.001
    path = out / "umi_head.urdf"
    for name, want in [("head_camera_left", setup.T_H_C),
                       ("head_camera_right", setup.T_H_C @ geom.inv(setup.T_C1_C0)),
                       ("head_imu", setup.T_H_C @ setup.T_C0_IMU)]:
        d, a = geom.pose_error(joint_pose(path, name)[0], want)
        assert d < 1e-5 and np.degrees(a) < 0.001, name
    assert "12 to 20 mm" in path.read_text()
    mujoco.MjModel.from_xml_path(str(path))
    stand.write_text(stand.read_text() + " ")      # stand.json made again after head.json
    assert make_urdf.main(["--calib", str(stand), "--out", str(tmp_path / "o2"),
                           "--rig", str(tmp_path / "rig.json")]) == 2
    assert not (tmp_path / "o2").exists()


def test_needs_nothing_outside_the_project(tmp_path):
    """The folder goes into its own repository: a copy of it alone must be able to make the URDFs."""
    project = Path(__file__).resolve().parents[1]
    copy = tmp_path / "alone" / "project"
    shutil.copytree(project, copy, ignore=shutil.ignore_patterns(
        ".venv", "__pycache__", ".pytest_cache", "takes", "sessions", "calib", "out", "demo_out"))
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    got = subprocess.run([sys.executable, str(copy / "make_urdf.py"), "--out", str(tmp_path / "urdf")],
                         cwd=copy, env=env, capture_output=True, text=True, timeout=120)
    assert got.returncode == 0, got.stderr
    assert (tmp_path / "urdf" / "meshes" / "Hand_Saddle_V11_LeftHand.stl").is_file()
    assert str(project) not in (copy / "make_urdf.py").read_text()
