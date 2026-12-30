"""compare.py: planted faults of SPEC 6 that do not stop, and the report's red lines."""
import json
from pathlib import Path

import compare
import fake
from test_calib_offsets import make, sync_json
from test_compare import calib_and_task, run
from test_compare_stops import stop_of
from vb import limits


def test_no_middle_burst_and_reused(tmp_path, capsys):
    take = make(tmp_path, "task", 5, sync=False, faults=("no_middle_burst",))
    sync_json(take, passed=None, middle_error_ms=None)
    stand = fake.write_stand(tmp_path, fake.Setup(0))
    assert stop_of(capsys, tmp_path, stand, [take]) == "sync"
    used = make(tmp_path, "task", 6)
    fake.write_stand(tmp_path, fake.Setup(0), fit=[used])
    assert stop_of(capsys, tmp_path, stand, [used], name="o2") == "reused"


def test_refused_take_is_listed_and_others_are_used(tmp_path):
    stand, good = calib_and_task(tmp_path)
    bad = make(tmp_path, "task", 7, faults=("home_moved",), name="slipped")
    code, rows, page = run(tmp_path, stand, [good, bad])
    assert code == 1 and {r["take"] for r in rows} == {good["take"].name}
    assert "slipped was refused: STOP [home_moved]" in page
    code, rows, page = run(tmp_path, stand, [good, bad], name="o2", extra=("--leave-out", "slipped:it slipped"))
    assert code == 0 and "left out by hand: it slipped" in page


def test_red_lines(tmp_path):
    stand, take = calib_and_task(tmp_path, faults=("unmeasured",))
    code, rows, page = run(tmp_path, stand, [take], extra=("--rig", str(take["rig"])))
    assert code == 0
    assert "markers that are not measured" in page and "distance" in page
    stand2, moved = calib_and_task(tmp_path / "b", faults=("reference_shift",))
    code, _, page = run(tmp_path, stand2, [moved], name="o2")
    assert code == 0 and "camera stand or a station moved at" in page


def test_distance_unconfirmed_carries_the_value(tmp_path, monkeypatch):
    monkeypatch.setattr(limits, "DISTANCE_CONFIRMED", False)
    stand, take = calib_and_task(tmp_path)
    path = take["take"] / "cube.json"
    data = json.loads(path.read_text())
    data["distance"] = {"status": "distance_unconfirmed", "value": 0.0144, "red": True}
    path.write_text(json.dumps(data))
    code, _, page = run(tmp_path, stand, [take])
    assert code == 0 and "distance_unconfirmed, both eyes against marker size +1.44 %" in page


def test_delays(tmp_path):
    """A constant Vive delay is hidden by the clock match; a delay that grows with speed shows."""
    stand, constant = calib_and_task(tmp_path, faults=("delay_15ms",))
    code, rows, page = run(tmp_path, stand, [constant])
    assert code == 0 and not [d for d in compare.stats(rows)["delay"] if d["red"]]
    assert compare.FIXED[1].split(". ")[1] in page
    growing = make(tmp_path, "task", 8, faults=("delay_speed",))
    code, rows, page = run(tmp_path, stand, [growing], name="o2")
    assert code == 0 and "remaining delay in" in page
    every = [d for d in compare.stats(rows)["delay"] if d["part"] == "all"]
    assert every[0]["red"] and every[0]["ms"] > 3      # the cube is ahead, the Vive lags


def test_head_other_world_and_late_serial(tmp_path):
    take = make(tmp_path, "task", 15, stage="head")
    stand = fake.write_stand(tmp_path, fake.Setup(0))
    data = json.loads(stand.read_text())
    data["world"]["universe_id"] = 999999       # the stand's world must not matter on the head
    data["inputs"]["rig"]["head_tracker_serial"] = None
    stand.write_text(json.dumps(data))
    head = fake.write_head(tmp_path, fake.Setup(0))
    info = json.loads(head.read_text())
    info["world"] = json.loads((tmp_path / "calib" / "stand.json").read_text())["world"]
    info["world"]["universe_id"] = fake.Setup(0).universe_id
    head.write_text(json.dumps(info))
    code, rows, page = run(tmp_path, head, [take])
    assert code == 0, page
    assert compare.stats(rows)["all"]["share_10mm"] > 0.9


def test_stations_not_listed(tmp_path):
    stand, take = calib_and_task(tmp_path)
    stations = take["take"] / "vive" / "stations.csv"
    stations.write_text(stations.read_text().splitlines()[0] + "\n")
    data = json.loads(stand.read_text())
    data["world"]["stations"] = {}
    stand.write_text(json.dumps(data))
    code, _, page = run(tmp_path, stand, [take])
    assert code == 0 and "--stations N" in page and "only 0 stations: report only" in page
    code, _, page = run(tmp_path, stand, [take], name="o2", extra=("--stations", "2"))
    assert code == 0 and "typed by hand: 2, SteamVR listed none" in page and "report only" not in page
