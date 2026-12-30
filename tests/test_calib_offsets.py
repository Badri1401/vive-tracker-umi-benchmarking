"""calib_offsets.py on made-up takes (tests/fake.py): the whole fit, then one planted fault for
each stop. sync.json is written from the known truth, so sync.py is not tested here."""
import json
from pathlib import Path

import numpy as np
import pytest

import calib_offsets as co
import fake
from vb import geom


def sync_json(take: dict, **over) -> None:
    """sync.json as sync.py writes it, from the truth of the made-up take."""
    truth = json.loads(Path(take["truth"]).read_text())
    line = truth["line_through_start_end"] or truth["clock"]
    pc = lambda t: line["a_us"] + line["b"] * (t - line["t0_ego_us"])
    data = {"a_us": line["a_us"], "b": line["b"], "t0_ego_us": line["t0_ego_us"], "passed": True,
            "middle_error_ms": 0.3,
            "bursts": [{"start_pc_us": pc(b["t_ego_us"][0]), "end_pc_us": pc(b["t_ego_us"][1])}
                       for b in truth["bursts"]]}
    data.update(over)
    Path(take["take"], "sync.json").write_text(json.dumps(data))


def make(root, kind, seed, hand="right", sync=True, **kw) -> dict:
    name = kw.pop("name", f"{kind}_{hand}_{seed}_" + "_".join(sorted(kw.get("faults", ()))))
    take = fake.build(root, kind, seed=seed, hands=(hand,), name=name, **kw)
    if sync:
        sync_json(take)
    return take


def run(tmp_path, fit, test, expected_fit=None, expected_test=None, stage="stand", extra=()):
    """(exit code, result or None)"""
    out = tmp_path / f"{stage}_out.json"
    argv = ["--stage", stage, "--fit", *[str(t["take"]) for t in fit], "--test", *[str(t["take"]) for t in test],
            "--expected-fit", *map(str, expected_fit or [30] * len(fit)),
            "--expected-test", *map(str, expected_test or [20] * len(test)), "--out", str(out), "--force", *extra]
    code = co.main(argv)
    return code, json.loads(out.read_text()) if out.exists() else None


def stop_of(capsys, tmp_path, fit, test, **kw) -> str:
    code, result = run(tmp_path, fit, test, **kw)
    assert code == 2 and result is None, "a stop writes no result"
    err = capsys.readouterr().err
    return err[err.rindex("STOP [") + 6:].split("]")[0]


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    root = tmp_path_factory.mktemp("good")
    return {"root": root,
            "fit": [make(root, "poses30", 1, "right"), make(root, "poses30", 2, "left")],
            "test": [make(root, "test20", 3, "right"), make(root, "test20", 4, "left")]}


def test_whole_chain_stand(good, tmp_path):
    code, r = run(tmp_path, good["fit"], good["test"])
    assert code == 0 and r["test"]["passed"] is True
    truth = json.loads(Path(good["fit"][0]["truth"]).read_text())
    for name, got, want in [("T_W_C", r["T_W_C"], truth["T_W_C"]),
                            *[(h, r["T_G_Q"][h], truth["T_G_Q"][h]) for h in ("right", "left")]]:
        d, a = geom.pose_error(np.array(got), np.array(want))
        assert d < 0.0015 and np.degrees(a) < 0.6, (name, d, a)
    # the same order of size as checks/sim_calibration.txt, 4 stations: median 0.7 mm 0.4 deg
    assert r["test"]["median_mm"] < 1.0 and r["test"]["median_deg"] < 0.6
    assert r["test"]["poses"] == 40 and r["stations"] == 4
    assert any("distance" in line for line in r["red_lines"])
    assert co.main(["--stage", "stand", "--fit", "x", "--test", "y", "--expected-fit", "1",
                    "--expected-test", "1", "--out", str(tmp_path / "stand_out.json")]) == 2   # exists


def test_hold_broken_is_one_pose_and_skip(tmp_path):
    take = make(tmp_path, "poses30", 1, faults=("hold_broken",))
    t = co.load_take(take["take"])
    poses = co.still_poses(*co.relative_track(t, "right", "stand"), (t.bursts[0][1], t.bursts[-1][0]),
                           "stand", t.bursts)
    assert len(poses) == 30
    usable, lost, skipped = co.take_poses(t, "right", "stand", 30, [], False)
    assert len(usable) + len(lost) == 30
    # a test take keeps its stretches unless there are more than announced
    first = usable[0][2]
    assert co.take_poses(t, "right", "stand", 30, [first], True)[2] == []
    assert len(co.take_poses(t, "right", "stand", 29, [first], True)[2]) == 1


def test_judge_limits():
    mm, deg = np.full(20, 1.0), np.full(20, 0.3)
    usable = [("a", 20, 20)]
    assert co.judge(mm, deg, "stand", 4, usable)["passed"] is True
    assert co.judge(np.r_[mm[:-1], 11.0], deg, "stand", 4, usable)["passed"] is False      # none above 10 mm
    assert co.judge(mm * 2.1, deg, "stand", 4, usable)["passed"] is False                  # median
    assert co.judge(mm[:17], deg[:17], "stand", 4, [("a", 17, 20)])["passed"] is False     # 90 % usable
    assert co.judge(mm * 6, deg, "head", 2, usable)["passed"] is None                      # report only
    assert co.judge(mm * 3, deg, "head", 4, usable)["passed"] is True
    assert co.judge(mm, deg, "stand", 1, usable)["passed"] is None


def test_a_bad_hand_cannot_hide():
    T_cam, I = np.eye(4), np.eye(4)
    A = np.array([geom.make(np.eye(3), [0, 0, 0.5])] * 20)
    off = np.array([geom.make(np.eye(3), [0.003, 0, 0.5])] * 20)        # 3 mm: above the 2 mm median
    many = np.concatenate([A] * 3)
    test = {"right": (many, many), "left": (off, A)}
    usable = [("r", 60, 60, "right"), ("l", 20, 20, "left")]
    v = co.judge_hands(test, ["right", "left"], T_cam, {"right": I, "left": I}, I, "stand", 4, usable)
    assert v["median_mm"] == 0 and v["hands"]["right"]["passed"] is True
    assert v["hands"]["left"]["passed"] is False and v["passed"] is False
    assert any(w.startswith("left hand") for w in v["why"])
    untested = co.judge_hands({"right": test["right"]}, ["right", "left"], T_cam, {"right": I}, I, "stand", 4,
                              usable[:1])
    assert untested["passed"] is False


def test_typed_station_number(tmp_path):
    """Used only when the log lists no station; listed stations win."""
    listed = make(tmp_path, "test20", 3)
    silent = make(tmp_path, "test20", 4)
    stations = silent["take"] / "vive" / "stations.csv"
    stations.write_text(stations.read_text().splitlines()[0] + "\n")
    assert co.stations_of([listed["take"]], 2) == (4, [])
    count, red = co.stations_of([listed["take"], silent["take"]], 2)
    assert count == 2 and red == ["number of stations typed by hand: 2, SteamVR listed none"]
    count, red = co.stations_of([silent["take"]], None)
    assert count == 0 and "--stations N" in red[0]
    assert co.judge(np.ones(20), np.ones(20) / 3, "stand", count, [("a", 20, 20)])["passed"] is None


def test_head_in_another_world_with_late_serial(tmp_path):
    """The stand world does not matter on the head, and the head serial may be filled in later."""
    fit = make(tmp_path, "poses30", 11, stage="head", faults=("other_world",))
    test = make(tmp_path, "test20", 13, stage="head", faults=("other_world",))
    fake.write_stand(tmp_path, fake.Setup(0))
    stand = tmp_path / "calib" / "stand.json"
    data = json.loads(stand.read_text())
    data["inputs"]["rig"]["head_tracker_serial"] = None
    stand.write_text(json.dumps(data))
    code, r = run(tmp_path, [fit], [test], stage="head", extra=("--stand", str(stand)))
    assert code == 0 and r["test"]["passed"] is True, r and r["test"]
    truth = json.loads(Path(fit["truth"]).read_text())
    d, a = geom.pose_error(np.array(r["T_H_C"]), np.array(truth["T_H_C"]))
    assert d < 0.0025 and np.degrees(a) < 0.6, (d, a)


def test_red_lines_without_universe(tmp_path, good):
    takes = []
    for k, t in enumerate(good["fit"] + good["test"]):
        import shutil
        copy = dict(t, take=Path(shutil.copytree(t["take"], tmp_path / f"t{k}")))
        meta = copy["take"] / "vive" / "vive.json"
        data = json.loads(meta.read_text())
        data["universe_id"] = None
        meta.write_text(json.dumps(data))
        takes.append(copy)
    code, r = run(tmp_path, takes[:2], takes[2:])
    assert code == 0 and "universe ID not checked" in r["red_lines"]


def test_no_valid_gripper_and_head_pose_is_a_lost_pose():
    """Head stage with a head tracker that is never valid: a lost pose, not a traceback."""
    from types import SimpleNamespace as N
    t = np.arange(100) * 4000.0
    T = np.tile(np.eye(4), (100, 1, 1))
    gripper = N(t_us=t, T_W_X=T, ok=np.ones(100, bool))
    head = N(t_us=t, T_W_X=np.full_like(T, np.nan), ok=np.zeros(100, bool))
    take = N(vive={"right": gripper, "head": head}, t_pc=lambda x: x,
             cube={"right": {"t_us": t[::8], "status": np.full(13, "ok"), "T": T[:13]}})
    assert not co.relative_track(take, "right", "head")[2].any()
    assert co.averaged_pose(take, "right", "head", [(0.0, t[-1])]) == (None, None, 0)
