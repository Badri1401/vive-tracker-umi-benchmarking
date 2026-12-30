"""check_still.py on made-up logs of tests/fake.py: good takes pass, the planted faults of SPEC 6 do not."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_still  # noqa: E402
import fake  # noqa: E402
from vb import geom  # noqa: E402


def run(capsys, take, *args, out=None):
    code = check_still.main([*map(str, args), "--rig", str(take["rig"]), *(["--out", str(out)] if out else [])])
    text = capsys.readouterr()
    return code, text.out + text.err


def log(take):
    return take["take"] / "vive"


def test_stretches_of_a_known_movement():
    t = np.arange(0, 12, 1 / 250)
    x = np.interp(t, [0, 4, 5, 9, 10, 12], [0, 0, 0.1, 0.1, 0.1, 0.1])   # still 4 s, move 1 s, still 7 s
    T = np.array([geom.make(np.eye(3), [v, 0, 0]) for v in x])
    T[(t > 7) & (t < 7.1)] = np.nan                                      # a short drop-out does not split
    got = check_still.still_stretches(t, T, 1.0)
    assert len(got) == 2
    # vb/home.py needs both windows inside the log: a run starts 0.375 s after it and ends as much before
    assert 0.37 < got[0].t0 < 0.4 and 3.2 < got[0].t1 < 4.0 and 5.0 < got[1].t0 < 5.8 and 11.55 < got[1].t1 < 11.65
    assert abs(got[1].T[0, 3] - 0.1) < 1e-6
    T[(t > 7) & (t < 8)] = np.nan                                        # 1 s missing does split
    assert len(check_still.still_stretches(t, T, 1.0)) == 3


def shift_second_half(path: Path, metres: float, device: int = 0):
    lines = path.read_text().splitlines()
    half = len(lines) // 2
    for i in range(half, len(lines)):
        v = lines[i].split(",")
        if int(v[3]) == device:
            v[11] = f"{float(v[11]) + metres:.9f}"      # column m03 = x
            lines[i] = ",".join(v)
    path.write_text("\n".join(lines) + "\n")


def test_still(tmp_path, capsys):
    take = fake.build(tmp_path, "still", seconds=70)
    code, text = run(capsys, take, "--still", log(take))
    assert code == 0 and "still test: passed" in text and "only 7" in text
    shift_second_half(log(take) / "vive.csv", 0.0008)
    code, text = run(capsys, take, "--still", log(take))
    assert code == 1 and "TOO MUCH" in text


def test_knock(tmp_path, capsys):
    pushed = fake.build(tmp_path, "still", seconds=60, faults=("station_pushed",))
    code, text = run(capsys, pushed, "--knock", log(pushed))
    assert code == 0 and "a station moved" in text
    quiet = fake.build(tmp_path, "still", seconds=60, name="quiet")
    code, text = run(capsys, quiet, "--knock", log(quiet))
    assert code == 1 and "does not report" in text


def ruler(capsys, take, direction):
    return run(capsys, take, "--ruler", log(take), "--cube", take["take"] / "cube.csv", "--marks",
               "0,100,200,300", "--direction", direction)


@pytest.mark.parametrize("direction", ["across", "away"])
def test_ruler_good(tmp_path, capsys, direction):
    code, text = ruler(capsys, fake.build(tmp_path, "ruler", direction=direction), direction)
    assert code == 0 and "ruler test: passed" in text


@pytest.mark.parametrize("fault,direction,code,word", [
    ("ruler_45", "away", 2, "STOP [ruler_direction]"), ("ruler_45", "across", 2, "STOP [ruler_direction]"),
    ("ruler_missing_stop", "across", 2, "STOP [ruler_count]"),
    ("marker_40mm", "across", 1, "slope fails"), ("focal_1pct", "away", 1, "slope fails")])
def test_ruler_faults(tmp_path, capsys, fault, direction, code, word):
    take = fake.build(tmp_path, "ruler", direction=direction, faults=(fault,))
    got, text = ruler(capsys, take, direction)
    assert got == code and word in text, text[-600:]


def test_refit(tmp_path, capsys):
    control = fake.build(tmp_path, "still", seconds=60)
    good = fake.build(tmp_path, "refit")
    code, text = run(capsys, good, "--refit", log(good), "--control", log(control))
    assert code == 0 and "refit test (right): passed" in text
    five = fake.build(tmp_path, "refit", faults=("refit_5",))
    code, text = run(capsys, five, "--refit", log(five), "--control", log(control))
    assert code == 2 and "STOP [refit_count]" in text


def test_placements(tmp_path, capsys):
    good = fake.build(tmp_path, "placements")
    out = tmp_path / "out"
    code, text = run(capsys, good, "--placements", log(good), out=out)
    assert code == 0, text
    home = json.loads((out / "home.json").read_text())
    assert 1.0 <= home["limit_mm"] <= 3.0 and 0.3 <= home["limit_deg"] <= 1.0 and home["placements"] == 10
    code, text = run(capsys, good, "--placements", log(good), out=out)
    assert code == 2 and "STOP [exists]" in text
    nine = fake.build(tmp_path, "placements", faults=("placements_9",))
    code, text = run(capsys, nine, "--placements", log(nine), out=tmp_path / "out9")
    assert code == 2 and "STOP [placement_count]" in text and not (tmp_path / "out9" / "home.json").exists()
