"""sync.py with the planted faults of SPEC section 6 (made-up takes of tests/fake.py)."""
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


@pytest.mark.parametrize("fault,code", [("gap_start", "burst"), ("gap_middle", "burst"),
                                        ("vive_late", "log_short|no_match"), ("vive_other_take", "no_match")])
def test_stop(tmp_path, capsys, fault, code):
    stops(tmp_path, capsys, "poses30", code, faults=(fault,))


@pytest.mark.parametrize("hands", [("right",), ("right", "left")], ids=["one hand", "two hands"])
def test_serials_swapped(tmp_path, capsys, hands):
    stops(tmp_path, capsys, "poses30", "serials_swapped", hands=hands, faults=("serials_swapped",))


def test_head_without_head_tracker(tmp_path, capsys):
    stops(tmp_path, capsys, "poses30", "role_missing", stage="head", faults=("no_head_tracker",))


def test_drift(tmp_path, capsys):
    stops(tmp_path, capsys, "task", "drift", faults=("drift_150",))
