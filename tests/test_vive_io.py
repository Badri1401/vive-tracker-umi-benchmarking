"""vb.vive_io on small hand-written logs."""
import json
from pathlib import Path

import numpy as np
import pytest

from vb import geom, limits
from vb.rig import load_rig
from vb.stop import Stop
from vb.vive_io import COLUMNS, load_vive, reference_motion, same_world

ROOT = Path(__file__).resolve().parents[1]
DEVICES = ["R", "L", "H", "REF", "S1", "S2"]
T_S = {4: [1.0, 2.0, 1.5], 5: [-1.5, 2.0, -1.0]}     # stations, y-up world


def rig_with_serials():
    rig = load_rig(ROOT / "rig.json")
    rig.serials = {"right": "R", "left": "L", "head": "H", "reference": "REF"}
    return rig


def row(poll, t_ns, dev, pos, call_us=30, valid=1, result=200):
    M = np.c_[np.eye(3), pos].ravel()
    return [poll, t_ns, call_us, dev, 1, valid, result, 1, *M, 0, 0, 0, 0, 0, 0]


def write_log(folder, rows, stations, universe=7):
    folder.mkdir(exist_ok=True)
    for name, data in (("vive.csv", rows), ("stations.csv", stations)):
        text = ",".join(COLUMNS) + "\n" + "".join(",".join(repr(float(v)) if i != 1 else str(int(v))
                                                           for i, v in enumerate(r)) + "\n" for r in data)
        (folder / name).write_text(text)
    (folder / "vive.json").write_text(json.dumps({
        "devices": [{"dev": i, "serial": s} for i, s in enumerate(DEVICES)],
        "universe_id": universe, "zero_pose": None, "clock": "monotonic_raw", "clock_step_ns": 50}))
    return folder


def stations(seconds=20, push=None):
    out = []
    for k in range(seconds):
        for dev, p in T_S.items():
            moved = np.array(p, float)
            if push and dev == 4 and k >= push[0]:
                moved[0] += push[1]
            out.append(row(k, k * 10**9, dev, moved))
    return out


def moving(dev, seconds=12.0, speed=0.1, t0=0.0):
    """Tracker moving along x of the Vive world, 250 polls/s."""
    return [row(k, int((t0 + k * 0.004) * 1e9), dev, [speed * k * 0.004, 1.0, 0.5])
            for k in range(int(seconds * 250))]


def test_load_and_axes(tmp_path):
    v = load_vive(write_log(tmp_path / "log", moving(0), stations()), rig_with_serials())
    tr = v["right"]
    assert tr.ok.all() and len(tr.t_us) == 3000 and tr.t_us[1] == 4000
    # y-up (x, 1.0, 0.5) is z-up (x, -0.5, 1.0); the tracker's own y axis becomes world z
    assert np.allclose(tr.T_W_X[250, :3, 3], [0.1, -0.5, 1.0])
    assert np.allclose(tr.T_W_X[250, :3, 1], [0, 0, 1])
    assert np.allclose(v.stations["S1"][:3, 3], [1.0, -1.5, 2.0])
    assert v.universe_id == 7 and v.clock_name == "monotonic_raw" and "left" not in v
    for role, code in (("left", "role_missing"),):
        with pytest.raises(Stop) as e:
            v[role]
        assert e.value.code == code


def test_null_serial(tmp_path):
    log = write_log(tmp_path / "log", moving(0, 1), stations())
    with pytest.raises(Stop) as e:
        load_vive(log, load_rig(ROOT / "rig.json"))
    assert e.value.code == "rig_field"
    rig = rig_with_serials()
    rig.serials["head"] = None
    with pytest.raises(Stop) as e:
        load_vive(log, rig)["head"]
    assert e.value.code == "rig_field"
    with pytest.raises(Stop) as e:
        load_vive(write_log(tmp_path / "other", moving(2, 1), stations()), rig_with_serials())
    assert e.value.code == "role_missing"


def test_faults_are_not_ok_and_counted(tmp_path):
    rows = moving(0)
    rows = rows[:500] + rows[550:]                          # 200 ms polling pause
    rows[100][5] = 0                                        # drop-out
    rows[101][6] = 101                                      # wrong tracking result
    rows[200][2] = 2500                                     # slow call
    for k in range(1000, 1030):                             # 120 ms frozen while moving at 100 mm/s
        rows[k][8:20] = rows[1000][8:20]
    with pytest.warns(UserWarning):
        v = load_vive(write_log(tmp_path / "log", rows, stations()), rig_with_serials())
    tr = v["right"]
    assert tr.dropped_slow == 1 and len(tr.t_us) == len(rows) - 1
    assert tr.pauses == 1 and tr.longest_gap_s == pytest.approx(0.204)
    assert not tr.ok[100] and not tr.ok[101] and np.isnan(tr.T_W_X[100]).all()
    assert tr.frozen_runs == 1 and tr.frozen_not_ok == 29 and (~tr.ok).sum() == 31
    _, good = geom.interp_poses(tr.t_us, tr.T_W_X, tr.ok, [tr.t_us[498] + 100000],
                                limits.VIVE_MAX_GAP_S * 1e6)
    assert tr.t_us[499] - tr.t_us[498] == 204000 and not good[0]


def test_frozen_but_still_stays_ok(tmp_path):
    rows = moving(0, 4, speed=0.0)
    with pytest.warns(UserWarning):
        tr = load_vive(write_log(tmp_path / "log", rows, stations()), rig_with_serials())["right"]
    assert tr.frozen_runs == 1 and tr.frozen_not_ok == 0 and tr.ok.all()


def test_station_pushed(tmp_path):
    log = write_log(tmp_path / "log", moving(0, 1), stations(push=(10, 0.020)))
    with pytest.raises(Stop) as e:
        load_vive(log, rig_with_serials())
    assert e.value.code == "world_moved" and "S1" in e.value.text and "20.0 mm" in e.value.text


def test_same_world(tmp_path):
    rig = rig_with_serials()
    load = lambda name, st, u=7: load_vive(write_log(tmp_path / name, moving(0, 1), st, u), rig)
    a = load("a", stations())
    assert same_world(a, load("b", stations())) == []
    assert same_world(a, a.world()) == []
    for name, other in (("c", load("c", stations(push=(0, 0.005)))), ("d", load("d", stations(), 8))):
        with pytest.raises(Stop) as e:
            same_world(a, other)
        assert e.value.code == "world_moved", name


NO_STATIONS = "stations not checked, only home, board and reference tracker protect this take"


@pytest.mark.parametrize("rows", [[], [row(0, 0, 4, T_S[4], valid=0), row(1, 10**9, 5, T_S[5], result=101)]],
                         ids=["header only", "never a valid pose"])
def test_world_not_known(tmp_path, rows):
    rig = rig_with_serials()
    load = lambda name, st, u: load_vive(write_log(tmp_path / name, moving(0, 1), st, u), rig)
    a, b = load("a", rows, None), load("b", rows, None)
    assert a.stations == {} and a.universe_id is None
    assert same_world(a, b) == ["universe ID not checked", NO_STATIONS]
    assert same_world(load("c", rows, 7), load("d", rows, 7)) == [NO_STATIONS]
    full = load("e", stations(), None)
    assert same_world(full, load("f", stations(), None)) == ["universe ID not checked"]
    # known in one log only: stop
    for one, other in ((a, load("g", rows, 7)), (a, full), (full, a)):
        with pytest.raises(Stop) as e:
            same_world(one, other)
        assert e.value.code == "world_moved"


def test_no_common_station(tmp_path):
    a = {"universe_id": 7, "stations": {"S1": np.eye(4).tolist()}}
    with pytest.raises(Stop) as e:
        same_world(a, {"universe_id": 7, "stations": {"S2": np.eye(4).tolist()}})
    assert e.value.code == "world_moved" and "both" in e.value.text


def test_reference(tmp_path):
    rig = rig_with_serials()
    ref = [row(k, k * 4 * 10**6, 3, [0.5 + (0.005 if k * 0.004 >= 6 else 0), 1, 0]) for k in range(2500)]
    with pytest.warns(UserWarning):
        v = load_vive(write_log(tmp_path / "log", moving(0, 10) + ref, stations()), rig)
    r = reference_motion(v)
    assert r.red and r.shift_m == pytest.approx(0.005) and r.first_red_s == 6 and r.turn_rad < 1e-6
    v = load_vive(write_log(tmp_path / "none", moving(0, 1), stations()), rig)
    assert reference_motion(v) is None
