"""calib_offsets.py: planted faults in the poses (SPEC 6)."""
import numpy as np
import pytest

import calib_offsets as co
from test_calib_offsets import make, stop_of
from vb import geom
from vb.stop import Stop


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    root = tmp_path_factory.mktemp("good_faults")
    return {"root": root, "fit": [make(root, "poses30", 1, "right")], "test": [make(root, "test20", 3, "right")]}


def test_pose_count(tmp_path, capsys, good):
    extra = make(tmp_path, "poses30", 1, faults=("hold_extra",))
    assert stop_of(capsys, tmp_path, [extra], good["test"][:1]) == "pose_count"


@pytest.mark.parametrize("fault,code", [("one_axis", "turning"), ("tracker_90", "cad")])
def test_geometry_faults(tmp_path, capsys, fault, code):
    fit = make(tmp_path, "poses30", 1, faults=(fault,))
    test = make(tmp_path, "test20", 3, faults=(fault,))
    assert stop_of(capsys, tmp_path, [fit], [test]) == code


def test_wrong_pairing(tmp_path, capsys):
    fit = make(tmp_path, "poses30", 1, faults=("wrong_pairing",))
    test = make(tmp_path, "test20", 3)
    assert stop_of(capsys, tmp_path, [fit], [test]) in ("no_agreement", "uncertain", "cad")


def test_agreement_function():
    A = geom.make(np.eye(3), [0, 0, 0])
    co.check_agreement(A, geom.make(np.eye(3), [0.01, 0, 0]), "x")
    for B in (geom.make(np.eye(3), [0.03, 0, 0]), geom.make(geom.exp_so3([0.1, 0, 0]), [0, 0, 0])):
        with pytest.raises(Stop) as e:
            co.check_agreement(A, B, "x")
        assert e.value.code == "no_agreement"


def test_uncertain(tmp_path, capsys):
    fit = make(tmp_path, "poses30", 1, faults=("noise_4x",), stations=2, n_poses=20)
    test = make(tmp_path, "test20", 3)
    assert stop_of(capsys, tmp_path, [fit], [test], expected_fit=[20]) == "uncertain"
