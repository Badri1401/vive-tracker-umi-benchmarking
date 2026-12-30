"""check_still.py --home, --axes and --lasers."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_still  # noqa: E402
import compare  # noqa: E402
import fake  # noqa: E402
import sync  # noqa: E402
from vb import home  # noqa: E402
from vb.rig import load_rig  # noqa: E402
from vb.vive_io import load_vive  # noqa: E402
from test_check_still import log, run  # noqa: E402


def matched(tmp_path, capsys, **kw):
    take = fake.build(tmp_path, "home", **kw)
    assert sync.main(["--take", str(take["take"]), "--stage", "stand", "--rig", str(take["rig"])]) == 0
    capsys.readouterr()
    return take


def test_home(tmp_path, capsys):
    take = matched(tmp_path, capsys)
    calib = take["calib"]           # home.json of the fake: 3 x the scatter of 10 placements
    code, text = run(capsys, take, "--home", take["take"], out=calib)
    assert code == 0 and "right Vive" in text and "right cube" in text, text


def test_home_gives_the_number_of_compare(tmp_path, capsys):
    """--home and compare.py: the same bursts, the same functions, the same limit."""
    take = matched(tmp_path, capsys)
    _, text = run(capsys, take, "--home", take["take"], out=take["calib"])
    match = json.loads((take["take"] / "sync.json").read_text())
    bursts = sorted((b["start_pc_us"], b["end_pc_us"]) for b in match["bursts"])
    track = load_vive(take["take"] / "vive", load_rig(take["rig"]))["right"]
    d, angle = home.home_shift(track, home.find_home(track, bursts[0][0], bursts[-1][1]))
    assert f"right Vive: home at the end against the start {1000 * d:.3f} mm {np.degrees(angle):.3f} deg" in text
    pos_m, deg = compare.home_limits(take["calib"] / "stand.json")
    mm, mine_deg, _ = check_still.home_limit(take["calib"])
    assert (mm / 1000, mine_deg) == pytest.approx((pos_m, deg))
    empty = tmp_path / "empty"
    empty.mkdir()
    mm, mine_deg, _ = check_still.home_limit(empty)
    assert (mm / 1000, mine_deg) == pytest.approx(compare.home_limits(empty / "stand.json"))


def test_home_moved(tmp_path, capsys):
    take = matched(tmp_path, capsys, faults=("home_moved",))
    code, text = run(capsys, take, "--home", take["take"], out=take["calib"])
    assert code == 1 and "MOVED" in text


def test_home_missing(tmp_path, capsys):
    take = matched(tmp_path, capsys, faults=("no_end_home",))
    code, text = run(capsys, take, "--home", take["take"], out=take["calib"])
    assert code == 2 and "STOP [home_missing]" in text


@pytest.mark.parametrize("faults,code,word", [((), 0, "axes test: passed"), (("axes_order",), 2, "STOP [axes]")])
def test_axes(tmp_path, capsys, faults, code, word):
    take = fake.build(tmp_path, "axes", faults=faults)
    got, text = run(capsys, take, "--axes", take["take"])
    assert got == code and word in text, text[-600:]


@pytest.mark.video
def test_lasers(tmp_path, capsys):
    """A drawn clip with the cubes (stations "on") against a black recording ("off")."""
    on = fake.build(tmp_path, "clip", output="video", seconds=4)
    off = fake.build(tmp_path, "still", seconds=20)
    code, text = run(capsys, on, "--lasers", on["session"], off["session"])
    assert code == 0, text
    lines = [x for x in text.splitlines() if x.startswith("stations")]
    assert "100.0 %" in lines[0] and " 0.0 %" in lines[1]
