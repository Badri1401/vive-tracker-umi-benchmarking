"""Planted faults of SPEC 6 for the logger (log_vive.py --fake replays a scene instead of SteamVR)."""
import json

import pytest

import faultlib as F


def log(out, scene, *args, env=None):
    return F.run("log_vive.py", "--out", out, "--fake", scene, "--seconds", "3", *args, env=env)


def scene(tmp_path, keep=("tracker", "station"), **more):
    path = F.fake.replay_scene(tmp_path / "scene.json")
    data = json.loads(path.read_text())
    data["devices"] = [d for d in data["devices"] if d["class"] in keep]
    data.update(more)
    path.write_text(json.dumps(data))
    return path


@pytest.mark.parametrize("row,fault,code", [("PC clock steps of 15.6 ms", "clock_coarse", "clock"),
                                            ("replay with 150 polls/s", "polls_150", "polls")])
def test_replay(tmp_path, row, fault, code):
    out = tmp_path / "vive"
    path = F.fake.replay_scene(tmp_path / "s.json", fault)
    F.stops(row, "log_vive.py", code, log(out, path), [out / "vive.csv"] if code == "clock" else [])


@pytest.mark.parametrize("row,keep,more,code", [
    ("SteamVR not running", ("tracker", "station"), {"init_error": "InitError_Init_NoServerForBackgroundApp"},
     "no_steamvr"),
    ("no tracker", ("station",), {}, "no_tracker")])
def test_nothing_to_record(tmp_path, row, keep, more, code):
    out = tmp_path / "vive"
    F.stops(row, "log_vive.py", code, log(out, scene(tmp_path, keep, **more)), [out])


def test_no_station_no_valid_tracker(tmp_path):
    path = scene(tmp_path, ("tracker",))
    data = json.loads(path.read_text())
    for d in data["devices"]:
        d["valid"] = False
    path.write_text(json.dumps(data))
    out = tmp_path / "vive"
    F.stops("no station listed, no tracker valid", "log_vive.py", "no_station", log(out, path), [out])


def test_no_station_but_valid_tracker(tmp_path):
    out = tmp_path / "vive"
    F.passes("no station listed, a tracker valid", "log_vive.py", "warning only, stations_listed false",
             log(out, scene(tmp_path, ("tracker",))), ["no base station"])
    assert json.loads((out / "vive.json").read_text())["stations_listed"] is False


def test_no_openvr(tmp_path):
    (tmp_path / "block").mkdir()
    (tmp_path / "block" / "openvr.py").write_text("raise ImportError('No module named openvr')\n")
    out = tmp_path / "vive"
    result = F.run("log_vive.py", "--out", out, env={"PYTHONPATH": str(tmp_path / "block")})
    F.stops("no openvr", "log_vive.py", "openvr_missing", result, [out])


def test_damaged_replay_file(tmp_path):
    (tmp_path / "s.json").write_text("{ not json")
    out = tmp_path / "vive"
    F.stops("damaged replay file", "log_vive.py", "fake_file", log(out, tmp_path / "s.json"), [out])


def test_folder_cannot_be_made(tmp_path):
    (tmp_path / "file").write_text("x")
    out = tmp_path / "file" / "vive"
    F.stops("folder cannot be made", "log_vive.py", "out_dir", log(out, scene(tmp_path)))


def test_exists(tmp_path):
    out = tmp_path / "vive"
    out.mkdir()
    (out / "vive.csv").write_text("keep me")
    F.stops("output exists, no --force", "log_vive.py", "exists", log(out, scene(tmp_path)))
    assert (out / "vive.csv").read_text() == "keep me"


def test_serial_null(tmp_path):
    take = F.fake.build(tmp_path, "still", seconds=8, faults=("serial_null",))
    rig = json.loads(take["rig"].read_text())
    rig["left"]["tracker_serial"] = None
    take["rig"].write_text(json.dumps(rig))
    out = tmp_path / "vive"
    result = log(out, scene(tmp_path), "--rig", take["rig"])
    code, text = result
    F.note("serial null in rig.json", "log_vive.py", "rig_field", f"exit {code}, rig_field {'rig_field' in text}")
    assert "STOP [rig_field]" in text and code == 2, text[-800:]
