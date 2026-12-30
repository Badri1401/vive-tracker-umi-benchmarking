"""Planted faults of SPEC 6 that calib_offsets.py must find. One faultless fit and test take, and one
faulty take in place of one of them."""
import json

import pytest

import faultlib as F
from test_calib_offsets import sync_json


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    return F.good_takes(tmp_path_factory)


def calibrate(good, out, fit=None, test=None, n_fit=30, n_test=20, rig=None):
    fit, test = fit or good["calib"]["take"], test or good["test"]["take"]
    return F.run("calib_offsets.py", "--stage", "stand", "--fit", fit, "--test", test, "--expected-fit", n_fit,
                 "--expected-test", n_test, "--out", out, *(["--rig", rig] if rig else []))


# row, fault, which take is faulty, codes
ROWS = [
    ("tracker frame turned by 90 deg", "tracker_90", "fit", ("cad",)),
    ("poses turned about one axis only", "one_axis", "fit", ("turning",)),
    ("take read with another stereo file", "mixed_stereo", "test", ("mixed_inputs",)),
    ("take read with CAD places, not the layout", "cad_layout", "test", ("mixed_inputs",)),
    ("factory calibration used for a take", "factory", "test", ("calibration_not_own",)),
    ("stand take without the board", "no_board", "fit", ("board_missing",)),
    ("camera stand moved between calibration takes", "camera_moved", "test", ("camera_moved",)),
    ("one hold too many", "hold_extra", "fit", ("pose_count",)),
]


@pytest.mark.parametrize("row,fault,part,codes", ROWS, ids=[r[1] for r in ROWS])
def test_stops(good, tmp_path, row, fault, part, codes):
    kind, seed = ("poses30", 1) if part == "fit" else ("test20", 2)
    take = F.synced(good["root"], kind, f"c_{fault}", seed=seed + 10, faults=(fault,))
    out = tmp_path / "stand.json"
    F.stops(row, "calib_offsets.py", codes, calibrate(good, out, **{part: take["take"]}), [out])


def test_same_recording_twice(good, tmp_path):
    out = tmp_path / "stand.json"
    result = calibrate(good, out, test=good["calib"]["take"], n_test=30)
    F.stops("same recording for fit and test", "calib_offsets.py", "reused", result, [out])


@pytest.fixture(scope="module")
def one_hand(good):
    """One take for each hand, as the guide records them."""
    return {"fit": F.synced(good["root"], "poses30", "c_right", seed=51, hands=("right",)),
            "test": F.synced(good["root"], "test20", "c_right_test", seed=52, hands=("right",))}


def test_serial_null(good, one_hand, tmp_path):
    rig = F.fake.build(good["root"], "still", name="c_null", faults=("serial_null",), seconds=8)["rig"]
    out = tmp_path / "stand.json"
    result = calibrate(good, out, fit=one_hand["fit"]["take"], test=one_hand["test"]["take"], rig=rig)
    F.stops("serial null in rig.json", "calib_offsets.py", "rig_field", result, [out])


def test_noise_four_times(good, one_hand, tmp_path):
    take = F.synced(good["root"], "poses30", "c_noise", seed=21, hands=("right",), faults=("noise_4x",),
                    stations=2, n_poses=20)
    out = tmp_path / "stand.json"
    result = calibrate(good, out, fit=take["take"], test=one_hand["test"]["take"], n_fit=20)
    F.stops("20 poses with 4 x the noise of 2 stations", "calib_offsets.py", "uncertain", result, [out])


def test_wrong_pairing(good, tmp_path):
    """sync.py already refuses such a take (no_match). To reach calib_offsets.py, sync.json is written
    from the truth."""
    take = F.fake.build(good["root"], "poses30", hands=F.BOTH, seed=11, name="c_pairing", faults=("wrong_pairing",))
    F.stops("cube and Vive poses paired in the wrong order", "sync.py", "no_match", F.sync(take),
            [take["take"] / "sync.json"])
    sync_json(take)
    out = tmp_path / "stand.json"
    F.stops("cube and Vive poses paired in the wrong order", "calib_offsets.py",
            ("no_agreement", "uncertain", "cad"), calibrate(good, out, fit=take["take"]), [out])


def test_broken_hold_is_one_pose(good, tmp_path):
    take = F.synced(good["root"], "poses30", "c_broken", seed=22, faults=("hold_broken",))
    out = tmp_path / "stand.json"
    F.passes("one hold broken in two", "calib_offsets.py", "one pose, passes",
             calibrate(good, out, fit=take["take"]), ["written"])


def test_output_exists(good, tmp_path):
    out = tmp_path / "stand.json"
    out.write_text("keep me")
    F.stops("output exists, no --force", "calib_offsets.py", "exists", calibrate(good, out))
    assert out.read_text() == "keep me"


def without_world(take, name):
    folder = F.copy_take(take, name)
    meta = json.loads((folder / "vive" / "vive.json").read_text())
    meta["universe_id"] = None
    (folder / "vive" / "vive.json").write_text(json.dumps(meta))
    stations = folder / "vive" / "stations.csv"
    stations.write_text(stations.read_text().splitlines()[0] + "\n")
    return folder


def test_world_missing_everywhere(good, tmp_path):
    fit, test = without_world(good["calib"], "c_noworld_fit"), without_world(good["test"], "c_noworld_test")
    out = tmp_path / "stand.json"
    F.passes("universe ID and stations missing in all logs", "calib_offsets.py", "red lines, no stop",
             calibrate(good, out, fit=fit, test=test),
             ["universe ID not checked", "stations not checked"])


def test_world_missing_in_one_log(good, tmp_path):
    test = without_world(good["test"], "c_noworld_one")
    out = tmp_path / "stand.json"
    F.stops("universe ID and stations missing in one log only", "calib_offsets.py", "world_moved",
            calibrate(good, out, test=test), [out])
