"""calib_offsets.py: planted faults in the inputs (SPEC 6)."""
import pytest

from test_calib_offsets import make, stop_of, sync_json


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    root = tmp_path_factory.mktemp("good_inputs")
    return {"root": root, "fit": [make(root, "poses30", 1, "right")], "test": [make(root, "test20", 3, "right")]}


@pytest.mark.parametrize("fault,code", [("mixed_stereo", "mixed_inputs"), ("cad_layout", "mixed_inputs"),
                                        ("factory", "calibration_not_own"),
                                        ("no_board", "board_missing"), ("camera_moved", "camera_moved"),
                                        ("station_moved", "world_moved"), ("other_world", "world_moved")])
def test_input_faults(tmp_path, capsys, good, fault, code):
    bad = make(good["root"], "poses30", 21, faults=(fault,), name=f"bad_{fault}")
    assert stop_of(capsys, tmp_path, [good["fit"][0], bad], good["test"][:1]) == code


def test_serial_null(tmp_path, capsys):
    fit = make(tmp_path, "poses30", 1, faults=("serial_null",))
    test = make(tmp_path, "test20", 3)
    # fake.py names the special rig file only in what build() returns, so it is given by --rig
    assert stop_of(capsys, tmp_path, [fit], [test], extra=("--rig", str(fit["rig"]))) == "rig_field"


def test_reused_and_sync(tmp_path, capsys, good):
    one = good["fit"][0]
    assert stop_of(capsys, tmp_path, [one], [one], expected_test=[30]) == "reused"
    late = make(tmp_path, "poses30", 5, sync=False)
    sync_json(late, passed=False)
    assert stop_of(capsys, tmp_path, [late], good["test"][:1]) == "sync"
    stale = make(tmp_path, "poses30", 6, sync=False)
    sync_json(stale, inputs={"cube_csv": {"sha256": "0" * 64}})
    assert stop_of(capsys, tmp_path, [stale], good["test"][:1]) == "sync"
