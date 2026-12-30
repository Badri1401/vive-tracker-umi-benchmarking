"""sync.py: the coarse match on the ten kinds of take of checks/sim_sync.py, the fine match, the
bursts, and whole good takes of tests/fake.py. Planted faults are in test_sync_faults.py."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "checks"))
sys.path.insert(0, str(ROOT / "tests"))
import fake  # noqa: E402
import sim_sync  # noqa: E402
import sync  # noqa: E402
from vb.stop import Stop  # noqa: E402

# name, good take?, how checks/sim_sync.py makes it, takes it accepts of 100 there (sim_sync.txt)
L, H, E, T = 180, sim_sync.human, sim_sync.equal, sim_sync.take
EDGES = [w for c, _ in E(180) for w in ((c - 1.55, c - .75), (c + .75, c + 1.55))]
KINDS = [
    ("task, normal speed", True, lambda: T(L, H(L), "normal")),
    ("task, slow", True, lambda: T(L, H(L), "slow")),
    ("30 still poses", True, lambda: T(150, E(150), "poses")),
    ("three equal bursts", True, lambda: T(L, E(L), "none")),
    ("start burst not seen", True, lambda: T(L, H(L), "slow", lost=[(0, 12)])),
    ("late 15 s, poses", False, lambda: T(150, E(150), "poses", cut=35)),
    ("late 15 s, slow", False, lambda: T(L, H(L), "slow", cut=35)),
    ("other take, poses", False, lambda: T(150, H(150), "poses", other=True)),
    ("other take, slow", False, lambda: T(L, H(L), "slow", other=True)),
    ("burst edges not seen", False, lambda: T(L, E(L), "none", lost=EDGES)),
]


@pytest.mark.parametrize("name,good,make", KINDS, ids=[k[0] for k in KINDS])
def test_coarse_never_accepts_a_wrong_offset(name, good, make):
    sim_sync.rng = np.random.default_rng(0)
    accepted = wrong = 0
    for _ in range(100):
        a, b, true = make()
        try:
            res = sync.coarse_match(a, b)
        except Stop as stop:
            assert stop.code == "log_short"
            continue
        accepted += res.ok
        wrong += res.ok and abs(res.shift_s - true) > 0.05
    print(f"{name}: accepted {accepted}, wrong {wrong}")
    assert wrong == 0
    assert accepted == (100 if good else 0)      # as good as checks/sim_sync.txt


def test_log_shorter_than_camera():
    with pytest.raises(Stop) as e:
        sync.coarse_match(np.ones(200), np.ones(100))
    assert e.value.code == "log_short"


def turning(t):
    return Rotation.from_rotvec(np.stack([0.5 * np.sin(2 * np.pi * 2 * t), 0.2 * np.sin(5 * t), 0.1 * t], 1))


def signal(t, shift, gap):
    T = np.tile(np.eye(4), (len(t), 1, 1))
    T[:, :3, :3] = turning(t - shift).as_matrix()
    return sync.Signal(t, T, gap)


def test_fine_match_finds_a_planted_shift():
    cube = signal(np.arange(0, 6, 1 / 30), 0.0, 0.07)
    vive = signal(np.arange(-1, 8, 1 / 250), 1.2345, 0.012)
    t0, t1 = sync.picture_windows(cube, sync.Group(1.0, 3.5))
    fit = sync.fine_match(cube, vive, t0, t1, 1.21)
    assert abs(fit.shift_s - 1.2345) <= 0.0004 and fit.match > 0.99 and not fit.at_edge
    assert sync.fine_match(cube, vive, t0, t1, 1.17).at_edge      # truth outside +-50 ms


def test_find_and_pick_bursts():
    grid = np.arange(0, 100, 0.01)
    speed = np.zeros_like(grid)
    for c in (10, 50, 90):
        near = np.abs(grid - c) < 1.25
        speed[near] = np.radians(300) * np.abs(np.cos(2 * np.pi * 2 * (grid[near] - c)))
    groups = sync.find_bursts(grid, speed)
    assert [round(g.mid) for g in groups] == [10, 50, 90]
    assert set(sync.pick_bursts(groups, 100.0)) == {"start", "middle", "end"}
    assert set(sync.pick_bursts([groups[0], groups[2]], 100.0)) == {"start", "end"}
    for bad in ([groups[0]], groups[:2]):          # one group; end burst not done
        with pytest.raises(Stop) as e:
            sync.pick_bursts(bad, 100.0)
        assert e.value.code == "burst"
    with pytest.raises(Stop):                      # end burst after the camera stopped
        sync.pick_bursts(groups, 89.0)


def check_take(take, stage, limit_ms=0.5, extra=()):
    """Run sync.main; the line against the truth at the start and end burst."""
    code = sync.main(["--take", str(take["take"]), "--stage", stage, "--rig", str(take["rig"]), "--force", *extra])
    r = json.loads((take["take"] / "sync.json").read_text())
    line = json.loads(take["truth"].read_text())["line_through_start_end"]
    for b in r["bursts"]:
        if b["name"] != "middle":
            t = b["t_ego_us"]
            got = r["a_us"] + r["b"] * (t - r["t0_ego_us"])
            want = line["a_us"] + line["b"] * (t - line["t0_ego_us"])
            assert abs(got - want) / 1000 < limit_ms
            assert abs(got - t - b["offset_us"]) < 100        # the line goes through this burst (0.1 ms)
    return code, r


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    return fake.build(tmp_path_factory.mktemp("good"), "poses30", stage="stand", seed=0)


def test_good_stand_take(good):
    code, r = check_take(good, "stand")
    assert code == 0 and r["passed"] is True and r["hands"] == ["right"]
    assert [b["name"] for b in r["bursts"]] == ["start", "middle", "end"]
    assert abs(r["drift_ppm"] - 50) < 15 and r["coarse_match"] > 0.8
    assert set(r["inputs"]) >= {"cube_csv", "rig", "vive_csv", "vive_json", "stations_csv"}


def test_output_exists(good, capsys):
    if not (good["take"] / "sync.json").exists():
        check_take(good, "stand")
    assert sync.main(["--take", str(good["take"]), "--stage", "stand", "--rig", str(good["rig"])]) == 2
    assert "STOP [exists]" in capsys.readouterr().err


def test_bursts_by_hand(good):
    code, r = check_take(good, "stand")
    times = [(b["t_ego_us"] - r["t0_ego_us"]) / 1e6 for b in r["bursts"]]
    code, again = check_take(good, "stand", extra=("--bursts", *(f"{t:.1f}" for t in times)))
    assert code == 0 and again["bursts_by_hand"] == [round(t, 1) for t in times]


def test_head_take(tmp_path):
    take = fake.build(tmp_path, "poses30", stage="head", seed=0)
    code, r = check_take(take, "head")
    assert code == 0 and r["passed"] is True and r["stage"] == "head"


def test_two_hands(tmp_path):
    take = fake.build(tmp_path, "poses30", hands=("right", "left"), seed=0)
    code, r = check_take(take, "stand")
    assert code == 0 and r["passed"] is True
