"""sync.py with planted faults that give a result, and the leftovers of a stop (SPEC section 6)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake  # noqa: E402
import sync  # noqa: E402
from test_sync import check_take  # noqa: E402


def stops(tmp_path, capsys, kind, code, stage="stand", **kw):
    take = fake.build(tmp_path, kind, stage=stage, **kw)
    got = sync.main(["--take", str(take["take"]), "--stage", stage, "--rig", str(take["rig"])])
    err = capsys.readouterr().err
    assert got == 2 and any(f"STOP [{c}]" in err for c in code.split("|")), err[-600:]
    assert not (take["take"] / "sync.json").exists()


def test_no_middle_burst(tmp_path):
    take = fake.build(tmp_path, "poses30", faults=("no_middle_burst",))
    code, r = check_take(take, "stand")
    assert code == 1 and r["passed"] is None and r["middle_error_ms"] is None


def test_three_equal_bursts(tmp_path):
    take = fake.build(tmp_path, "poses30", faults=("equal_bursts",))
    code, r = check_take(take, "stand")          # the right offset (checked inside), not a wrong one
    assert code == 0


# SPEC 6 asks for the line within 0.1 ms: reached without noise; with the noise of SPEC 6 about 0.2 ms.
# The take is 240 s long: in a 90 s take a 10 ms jump is above the drift limit and stops with "drift".
@pytest.mark.parametrize("noise,limit_ms", [(0.0, 0.1), (1.0, 0.5)])
def test_delay_jump(tmp_path, noise, limit_ms):
    take = fake.build(tmp_path, "task", seconds=240, faults=("delay_jump",), noise=noise)
    code, r = check_take(take, "stand", limit_ms=limit_ms)
    assert code == 1 and r["passed"] is False and r["middle_error_ms"] > 3


def test_delay_jump_short_take_stops(tmp_path, capsys):
    stops(tmp_path, capsys, "task", "drift", faults=("delay_jump",))


def test_stop_removes_an_old_result(tmp_path, capsys):
    take = fake.build(tmp_path, "poses30", faults=("vive_other_take",))
    old = take["take"] / "sync.json"
    old.write_text(json.dumps({"passed": True}))
    assert sync.main(["--take", str(take["take"]), "--stage", "stand", "--rig", str(take["rig"]), "--force"]) == 2
    assert not old.exists()
