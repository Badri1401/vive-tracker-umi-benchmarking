"""Planted faults of SPEC 6 that sync.py must find."""
import json

import pytest

import faultlib as F

# row of SPEC 6, fake fault, kind of take, codes
ROWS = [
    ("flag-3 rows, hole, start burst inside", "gap_start", "task", ("burst",)),
    ("hole in the middle, one picture off afterwards", "gap_middle", "task", ("burst",)),
    ("Vive log starts 15 s late", "vive_late", "task", ("log_short", "no_match")),
    ("Vive log of another take", "vive_other_take", "task", ("no_match",)),
    ("serials exchanged", "serials_swapped", "task", ("serials_swapped",)),
    ("drift 150 ppm, 5 min", "drift_150", "task", ("drift",)),
]


@pytest.mark.parametrize("row,fault,kind,codes", ROWS, ids=[r[1] for r in ROWS])
def test_sync_stops(tmp_path, row, fault, kind, codes):
    take = F.fake.build(tmp_path, kind, hands=F.BOTH, faults=(fault,))
    F.stops(row, "sync.py", codes, F.sync(take), [take["take"] / "sync.json"])


def test_head_log_without_head_tracker(tmp_path):
    take = F.fake.build(tmp_path, "home", stage="head", hands=F.BOTH, faults=("no_head_tracker",), seconds=40)
    F.stops("head log without the head tracker", "sync.py", "role_missing", F.sync(take, "head"),
            [take["take"] / "sync.json"])


def result_of(take):
    return json.loads((take["take"] / "sync.json").read_text())


def clock_errors_ms(take):
    """(start, end) error of the found clock line against the line a perfect match would find."""
    got, truth = result_of(take), json.loads(take["truth"].read_text())
    want = truth["line_through_start_end"]
    out = []
    for burst in (truth["bursts"][0], truth["bursts"][-1]):
        t = sum(burst["t_ego_us"]) / 2
        out.append(((got["a_us"] + got["b"] * (t - got["t0_ego_us"]))
                    - (want["a_us"] + want["b"] * (t - want["t0_ego_us"]))) / 1000)
    return out


def test_no_middle_burst(tmp_path):
    take = F.fake.build(tmp_path, "task", hands=F.BOTH, faults=("no_middle_burst",))
    code, text = F.sync(take)
    assert code == 1, text[-800:]
    passed = result_of(take)["passed"]
    F.note("middle burst missing", "sync.py", "passed null", f"passed {passed}")
    assert passed is None


def test_delay_jump(tmp_path):
    """240 s: in a 90 s take a 10 ms jump is above the drift limit and stops with "drift"."""
    take = F.fake.build(tmp_path, "task", hands=F.BOTH, faults=("delay_jump",), seconds=240)
    code, text = F.sync(take)
    assert code == 1, text[-800:]
    passed, errors = result_of(take)["passed"], clock_errors_ms(take)
    F.note("Vive delay jumps 10 ms before the middle", "sync.py", "passed false, line within 0.1 ms",
           f"passed {passed}, line off {errors[0]:+.3f} / {errors[1]:+.3f} ms")
    assert passed is False and max(map(abs, errors)) < 0.1, text[-800:]


@pytest.mark.xfail(strict=True, reason="found: a short take where both hands mostly twist together hides a swap")
def test_serials_swapped_in_a_short_take(tmp_path):
    take = F.fake.build(tmp_path, "home", hands=F.BOTH, faults=("serials_swapped",), seconds=40)
    F.stops("serials exchanged, 40 s take", "sync.py", "serials_swapped", F.sync(take))


@pytest.mark.parametrize("seed", [0, 1])
def test_three_equal_bursts(tmp_path, seed):
    """Right offset or a stop; never a wrong offset."""
    take = F.fake.build(tmp_path, "poses30", hands=F.BOTH, faults=("equal_bursts",), seed=seed, n_poses=8)
    code, text = F.sync(take)
    if code == 2:
        F.stops("three equal bursts, still poses", "sync.py", "no_match", (code, text), [take["take"] / "sync.json"])
        return
    errors = clock_errors_ms(take)
    F.note("three equal bursts, still poses", "sync.py", "right offset or no_match",
           f"offset off {errors[0]:+.2f} / {errors[1]:+.2f} ms")
    assert code == 0 and max(map(abs, errors)) < 2.0, text[-800:]
