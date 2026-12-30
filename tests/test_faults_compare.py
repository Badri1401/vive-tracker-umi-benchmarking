"""Planted faults of SPEC 6 that compare.py must find (or, for some rows, must not stop on). stand.json
is written from the truth of the made-up set-up, so only the benchmark take is under test."""
import csv
import json

import pytest

import faultlib as F
from vb import limits


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    g = F.good_takes(tmp_path_factory)
    g["stand"] = F.fake.write_stand(g["root"], F.fake.Setup(0), fit=[g["calib"]], test=[g["test"]])
    return g


def compare(good, take, out):
    return F.run("compare.py", "--calib", good["stand"], "--take", take, "--out", out)


def results(out):
    return [out / "report.html", out / "poses.csv"]


ROWS = [
    ("take read with another stereo file", "mixed_stereo", "mixed_inputs"),
    ("take read with CAD places, not the layout", "cad_layout", "mixed_inputs"),
    ("factory calibration used for a take", "factory", "calibration_not_own"),
    ("station moved 5 mm since the calibration", "station_moved", "world_moved"),
    ("camera stand moved 5 mm", "camera_moved", "camera_moved"),
    ("home moved 6 mm at the end", "home_moved", "home_moved"),
    ("no home at the end", "no_end_home", "home_missing"),
]


@pytest.mark.parametrize("row,fault,code", ROWS, ids=[r[1] for r in ROWS])
def test_stops(good, tmp_path, row, fault, code):
    take = F.synced(good["root"], "home", f"p_{fault}", seed=31, seconds=30, faults=(fault,))
    out = tmp_path / "out"
    F.stops(row, "compare.py", code, compare(good, take["take"], out), results(out))


def test_station_pushed(good):
    """sync.py is the first script that reads the log, so it stops there."""
    take = F.fake.build(good["root"], "home", hands=F.BOTH, seed=35, seconds=30, name="p_pushed",
                        faults=("station_pushed",))
    F.stops("station pushed 20 mm in the middle of a log", "sync.py", "world_moved", F.sync(take),
            [take["take"] / "sync.json"])


def test_calibration_take_again(good, tmp_path):
    out = tmp_path / "out"
    F.stops("a calibration recording used as benchmark", "compare.py", "reused",
            compare(good, good["calib"]["take"], out), results(out))


def test_no_middle_burst(good, tmp_path):
    take = F.fake.build(good["root"], "home", hands=F.BOTH, seed=32, seconds=30, name="p_nomid",
                        faults=("no_middle_burst",))
    F.sync(take)
    out = tmp_path / "out"
    F.stops("middle burst missing", "compare.py", "sync", compare(good, take["take"], out), results(out))


def test_report_and_exists(good, tmp_path):
    out = tmp_path / "out"
    code, text = compare(good, good["bench"]["take"], out)
    assert code == 0, text[-1500:]
    before = (out / "report.html").read_bytes()
    F.stops("output exists, no --force", "compare.py", "exists", compare(good, good["bench"]["take"], out))
    assert (out / "report.html").read_bytes() == before


def test_constant_delay_is_not_found(good, tmp_path):
    take = F.synced(good["root"], "home", "p_delay", seed=33, seconds=30, faults=("delay_15ms",))
    out = tmp_path / "out"
    code, text = compare(good, take["take"], out)
    page = (out / "report.html").read_text() if code == 0 else ""
    said = "A constant delay between the systems is removed by this and is unknown" in page
    F.note("constant Vive delay 15 ms", "compare.py", "not found, fixed sentence", f"exit {code}, sentence {said}")
    assert code == 0 and said and not [x for x in text.splitlines() if x.startswith("RED") and "remaining delay in" in x]


def red_lines(good, tmp_path, take):
    code, text = compare(good, take, tmp_path / "out")
    assert code == 0, text[-1500:]
    return "\n".join(x for x in text.splitlines() if x.startswith("RED"))


@pytest.mark.parametrize("row,fault,words", [
    ("delay that grows with speed", "delay_speed", "remaining delay in"),
    ("unmeasured markers", "unmeasured", "markers that are not measured"),
    ("reference tracker shifts 5 mm in a take", "reference_shift", "(reference tracker"),
])
def test_red_line(good, tmp_path, row, fault, words):
    """The words are those of the red line itself: a take's name holds the fault's name."""
    take = F.synced(good["root"], "task", f"p_{fault}", seed=34, seconds=60, faults=(fault,))
    extra = ["--rig", take["rig"]] if fault == "unmeasured" else []      # the rig.json with measured: false
    code, text = F.run("compare.py", "--calib", good["stand"], "--take", take["take"], "--out", tmp_path / "out",
                       *extra)
    assert code == 0, text[-1500:]
    found = [x for x in text.splitlines() if x.startswith("RED") and words in x]
    F.note(row, "compare.py", "red line", (found or ["WRONG: no red line"])[0][:110])
    assert found, text[-1500:]


def test_distance_unconfirmed(good, tmp_path):
    """cube.json as read_cube.py writes it with DISTANCE_CONFIRMED still False. compare.py runs as its own
    program, so after the switch in vb/limits.py the line has its other name; the value must still be there."""
    words = "distance check, both eyes" if limits.DISTANCE_CONFIRMED else "distance_unconfirmed"
    folder = F.copy_take(good["bench"], "p_unconfirmed")
    info = json.loads((folder / "cube.json").read_text())
    info["distance"] = {"status": "distance_unconfirmed", "value": 0.014, "red": True, "line": "x"}
    (folder / "cube.json").write_text(json.dumps(info))
    lines = red_lines(good, tmp_path, folder)
    found = [x for x in lines.splitlines() if words in x]
    F.note("DISTANCE_CONFIRMED False, lens off: in compare", "compare.py", "red line with the value",
           (found or ["WRONG: none"])[0][:110])
    assert found and "1.4" in found[0], lines
