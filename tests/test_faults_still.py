"""Planted faults of SPEC 6 for check_still.py, and the good takes that must pass."""
import pytest

import faultlib as F


def check(take, *args):
    return F.run("check_still.py", *args, "--rig", take["rig"])


def ruler(tmp_path, direction, faults=(), name="r"):
    take = F.fake.build(tmp_path, "ruler", direction=direction, faults=faults, name=name, stations=4)
    return check(take, "--ruler", take["take"] / "vive", "--cube", take["take"] / "cube.csv", "--marks",
                 "0,100,200,300", "--direction", "away" if "ruler_45" in faults else direction)


@pytest.mark.parametrize("direction", ["across", "away"])
def test_good_ruler(tmp_path, direction):
    F.passes(f"good ruler take, {direction}", "check_still.py", "passes", ruler(tmp_path, direction), ["passed"])


@pytest.mark.parametrize("row,fault,direction,code", [
    ("ruler at 45 deg to the viewing axis", "ruler_45", "away", "ruler_direction"),
    ("one ruler stop missing", "ruler_missing_stop", "across", "ruler_count")])
def test_ruler_stops(tmp_path, row, fault, direction, code):
    F.stops(row, "check_still.py", code, ruler(tmp_path, direction, (fault,)))


@pytest.mark.parametrize("row,fault,direction", [("marker 40 mm: ruler", "marker_40mm", "across"),
                                                 ("focal length 1 % off: ruler away", "focal_1pct", "away")])
def test_slope_fails(tmp_path, row, fault, direction):
    code, text = ruler(tmp_path, direction, (fault,))
    words = [x.strip() for x in text.splitlines() if "slope" in x.lower() or "STOP" in x]
    F.note(row, "check_still.py", "slope fails", f"exit {code}: {(words or ['nothing'])[-1][:100]}")
    assert code == 1, text[-1500:]


@pytest.mark.parametrize("faults,expected", [((), "passed"), (("refit_5",), "refit_count")])
def test_refit(tmp_path, faults, expected):
    take = F.fake.build(tmp_path, "refit", faults=faults)
    control = F.fake.build(tmp_path, "still", seconds=60, name="control")
    result = check(take, "--refit", take["take"] / "vive", "--control", control["take"] / "vive")
    if faults:
        F.stops("5 refit stretches", "check_still.py", expected, result)
    else:
        F.passes("good refit", "check_still.py", "passes", result, ["passed"])


@pytest.mark.parametrize("faults,expected", [((), "passed"), (("placements_9",), "placement_count")])
def test_placements(tmp_path, faults, expected):
    take = F.fake.build(tmp_path, "placements", faults=faults)
    out = tmp_path / "out"
    result = check(take, "--placements", take["take"] / "vive", "--out", out)
    if faults:
        F.stops("9 placements", "check_still.py", expected, result, [out / "home.json"])
    else:
        F.passes("good placements, gripper elsewhere before and after", "check_still.py", "passes", result)
        assert (out / "home.json").exists()


@pytest.mark.parametrize("faults,expected", [((), "passed"), (("axes_order",), "axes")])
def test_axes(tmp_path, faults, expected):
    take = F.fake.build(tmp_path, "axes", faults=faults)
    result = check(take, "--axes", take["take"])
    if faults:
        F.stops("pushes in the wrong order", "check_still.py", expected, result)
    else:
        F.passes("good axes take", "check_still.py", "passes", result, ["passed"])


def test_bar_delay(tmp_path):
    take = F.fake.build(tmp_path, "bar", seconds=30, faults=("bar_delay",))
    out = tmp_path / "out"
    F.stops("two trackers on the bar 10 ms apart", "check_still.py", "tracker_delay",
            check(take, "--bar", take["take"] / "vive", "--out", out), [out / "bar.json"])


def test_knock(tmp_path):
    take = F.fake.build(tmp_path, "still", faults=("knock",))
    F.passes("knock test: one station 20 mm aside", "check_still.py", "says a station moved",
             check(take, "--knock", take["take"] / "vive"), ["a station moved"])


@pytest.mark.video
def test_lasers(tmp_path):
    """Bright spots with the stations on: the test must show the two brightness values apart."""
    on = F.fake.build(tmp_path, "clip", output="video", seconds=4, faults=("laser_spots",), name="on")
    off = F.fake.build(tmp_path, "clip", output="video", seconds=4, name="off")
    code, text = check(on, "--lasers", on["session"], off["session"])
    lines = [x.strip() for x in text.splitlines() if x.strip().startswith("stations")]
    F.note("laser spots with the stations on", "check_still.py", "both measured", f"exit {code}: {' // '.join(lines)}")
    assert len(lines) == 2, text[-1500:]
