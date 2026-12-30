"""SPEC 8.3, stand: the whole chain on made-up poses through the real command lines."""
import json

import numpy as np
import pytest

import faultlib as F
from vb import geom


def clock_error_ms(take) -> float:
    """Worst difference between the found clock line and the truth, at the start and end burst."""
    got = json.loads((take["take"] / "sync.json").read_text())
    truth = json.loads(take["truth"].read_text())
    want = truth["line_through_start_end"]
    worst = 0.0
    for burst in (truth["bursts"][0], truth["bursts"][-1]):
        t = sum(burst["t_ego_us"]) / 2
        worst = max(worst, abs((got["a_us"] + got["b"] * (t - got["t0_ego_us"]))
                               - (want["a_us"] + want["b"] * (t - want["t0_ego_us"]))) / 1000)
    return worst


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    g = F.good_takes(tmp_path_factory)
    out = tmp_path_factory.mktemp("chain")
    code, text = F.run("calib_offsets.py", "--stage", "stand", "--fit", g["calib"]["take"], "--test",
                       g["test"]["take"], "--expected-fit", 30, "--expected-test", 20, "--out", out / "stand.json")
    assert code == 0, text[-1500:]
    return g, out, json.loads((out / "stand.json").read_text())


def test_offsets_come_back(chain):
    g, _, stand = chain
    truth = json.loads(g["calib"]["truth"].read_text())
    pairs = {"T_W_C": (truth["T_W_C"], stand["T_W_C"])}
    pairs.update({f"T_G_Q {h}": (truth["T_G_Q"][h], T) for h, T in stand["T_G_Q"].items()})
    assert len(pairs) == 3
    for name, (want, got) in pairs.items():
        m, rad = geom.pose_error(np.array(want), np.array(got))
        print(f"{name}: {1000 * m:.2f} mm {np.degrees(rad):.2f} deg")
        assert m < 0.0015 and np.degrees(rad) < 0.6, name


def test_clock_and_test_poses(chain):
    g, _, stand = chain
    for name in ("calib", "test"):
        error = clock_error_ms(g[name])
        print(f"clock of {name}: {error:.2f} ms")
        assert error < 2.0
    assert stand["test"]["passed"] is True, stand["test"]


def test_report_and_urdf(chain):
    g, out, _ = chain
    code, text = F.run("compare.py", "--calib", out / "stand.json", "--take", g["bench"]["take"], "--out", out / "rep")
    assert code == 0, text[-1500:]
    assert (out / "rep" / "report.html").exists() and (out / "rep" / "poses.csv").exists()
    code, text = F.run("make_urdf.py", "--calib", out / "stand.json", "--out", out / "urdf",
                       "--rig", g["bench"]["rig"])
    assert code == 0 and len(list((out / "urdf").glob("*.urdf"))) == 2, text[-1500:]
