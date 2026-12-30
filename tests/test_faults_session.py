"""Planted faults of SPEC 6 on the recording and calibration files (read_cube.py) and on the Vive log
reader. The pictures of these takes are black, so only what stops before the marker reading is here."""
import json

import pytest

import faultlib as F
from vb.ego import EgoSession
from vb.rig import load_rig, load_stereo
from vb.vive_io import load_vive


def read(take, out, stereo=None):
    return F.run("read_cube.py", "--session", take["session"], "--rig", take["rig"], "--out", out,
                 "--stereo", stereo or take["stereo"], "--layout", "cad")


ROWS = [("only .srx files", "encrypted", "encrypted"), ("fewer pictures than rows", "fewer_pictures", "count"),
        ("damaged calibration file", "crc", "crc"), ("unknown calibration version", "version", "version"),
        ("stereo file of another camera", "other_camera", "serial"), ("video of another size", "video_size", "size")]


@pytest.mark.parametrize("row,fault,code", ROWS, ids=[r[1] for r in ROWS])
def test_read_cube_stops(tmp_path, row, fault, code):
    take = F.fake.build(tmp_path, "still", faults=(fault,), seconds=8)
    stereo = None
    if fault in ("crc", "version"):
        stereo = take["session"] / "stereo_calibration.bin"
    if fault == "other_camera":
        stereo = tmp_path / "calib" / "head_camera_ORS-OTHER9.json"
    out = tmp_path / "out"
    F.stops(row, "read_cube.py", code, read(take, out, stereo), [out / "cube.csv", out / "cube.json"])


def test_double_row(tmp_path):
    good = F.fake.build(tmp_path, "still", seconds=8, name="good")
    bad = F.fake.build(tmp_path, "still", seconds=8, name="double", faults=("double_row",))
    count = [len(EgoSession(t["session"], load_stereo(t["stereo"])).summary()["stretches"]) for t in (good, bad)]
    F.note("double timing row", "vb/ego.py", "new stretch", f"stretches {count[0]} -> {count[1]}")
    assert count[1] > count[0]


def test_vive_gaps(tmp_path):
    take = F.fake.build(tmp_path, "task", faults=("vive_gaps",), seconds=60)
    track = load_vive(take["take"] / "vive", load_rig(take["rig"]))["right"]
    got = (f"longest gap {track.longest_gap_s:.2f} s, pauses {track.pauses}, frozen runs "
           f"{track.frozen_runs}, not ok {int((~track.ok).sum())} samples")
    F.note("pause 200 ms, drop-outs, frozen pose", "vb/vive_io.py", "not ok and counted", got)
    assert track.longest_gap_s >= 0.19 and track.pauses and track.frozen_runs and (~track.ok).any()
