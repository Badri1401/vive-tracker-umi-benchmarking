"""calib_camera.py (SPEC 5.2). Fast tests: board corners projected with a known camera. One test
marked `video`: two drawn recordings (tests/fake.py) through the command line."""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

import calib_camera as cc
from vb import geom, limits
from vb.rig import Stereo, load_stereo
from vb.stop import Stop

ROOT = Path(__file__).resolve().parents[1]
SIZE = (1920, 1200)
SPEC = cc.Board("A4", 8, 6, 30.0, 22.0, "DICT_5X5_100", False)
OBJ = cc.corner_points(cc.board_of(SPEC))
K0 = np.array([[651.6, 0, 940.7], [0, 651.1, 585.8], [0, 0, 1.0]])
K1 = np.array([[649.6, 0, 948.4], [0, 649.4, 625.4], [0, 0, 1.0]])
D0 = np.array([0.0459, -0.0253, -0.00068, 0.00278, 0.0])
D1 = np.array([0.0397, -0.0216, -0.00055, 0.00336, 0.0])
D8 = np.array([0.55, 0.08, -0.0006, 0.0028, 0.004, 0.50, 0.14, 0.01])     # a lens 5 numbers cannot follow
T10 = geom.make(geom.exp_so3([-0.0026, -0.0322, -0.0011]), [-0.0606, 0.00017, -0.00105])
TRUE = Stereo(K0, D0, K1, D1, T10, SIZE, "cam7", "factory", None)
FACTORY = TRUE._replace(K0=K0 + [[2, 0, 3], [0, 2, -3], [0, 0, 0]])


def make_views(n, seed, stereo=TRUE, first=0, noise=0.08, allowed=lambda px: True):
    """n still pictures of the board, aimed in turn at the 12 cells. `allowed` can refuse a place."""
    r = np.random.default_rng(seed)
    centre = OBJ.mean(0)
    views, k = [], 0
    while len(views) < n:
        cell = (k + k // 12) % 12
        k += 1
        u = (cell % 4 + 0.5) * SIZE[0] / 4 + {0: -90, 3: 90}.get(cell % 4, 0) + r.uniform(-60, 60)
        v = (cell // 4 + 0.5) * SIZE[1] / 3 + {0: -60, 2: 60}.get(cell // 4, 0) + r.uniform(-40, 40)
        ray = cv2.undistortPoints(np.array([[[u, v]]], float), stereo.K0, stereo.D0)[0, 0]
        R = geom.exp_so3(np.radians(r.uniform([-35, -35, -20], [35, 35, 20])))
        z = r.uniform(0.28, 0.5)
        t = np.array([ray[0] * z, ray[1] * z, z]) - R @ centre
        eyes, ok = [None, None], True
        for eye, (K, D, T) in enumerate(((stereo.K0, stereo.D0, np.eye(4)),
                                         (stereo.K1, stereo.D1, stereo.T_C1_C0))):
            X = (OBJ @ R.T + t) @ T[:3, :3].T + T[:3, 3]
            ideal = X[:, :2] / X[:, 2:]
            px = cv2.projectPoints(X, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
            px = px + r.normal(0, noise, px.shape)
            # beyond a radius of about 1.8 this lens model folds back into the picture
            inside = ((X[:, 2] > 0.1) & (np.hypot(*ideal.T) < 1.7) & (px > 4).all(1)
                      & (px < np.array(SIZE) - 4).all(1))
            ids = np.flatnonzero(inside)
            if cc.usable(ids, SPEC.squares_x):
                ok &= bool(allowed(px[ids]))
                eyes[eye] = (ids, px[ids])
        if ok and (eyes[0] is not None or eyes[1] is not None):
            views.append(cc.View(first + len(views), eyes, 1.0, R))
    return views


def run(fit=None, test=None, spec=SPEC, factory=FACTORY, check_mm=180.0):
    fit = make_views(62, 1) if fit is None else fit
    test = make_views(62, 2) + make_views(62, 3, first=62) if test is None else test
    return cc.calibrate(spec, factory, SIZE, fit, test, 62, check_mm)


def stops(code, **kw):
    with pytest.raises(Stop) as stop:
        run(**kw)
    assert stop.value.code == code, stop.value.text
    return stop.value.text


@pytest.fixture(scope="module")
def good():
    return run()


def test_good_recordings_give_the_known_camera(good):
    assert good["passed"] and good["source"] in ("own5", "own8") and good["serial"] == "cam7"
    for K, true in ((good["K0"], K0), (good["K1"], K1)):
        assert np.abs(np.array(K) - true).max() < 1.0
    m, rad = geom.pose_error(np.array(good["T_C1_C0"]), T10)
    off = np.abs(np.array(good["T_C1_C0"])[:3, 3] - T10[:3, 3])
    # along the view (z) the pair is weak: 0.1 % focal difference between the eyes = 0.4 mm at 0.4 m
    assert off[0] < 0.0002 and off[1] < 0.0003 and off[2] < 0.001 and np.degrees(rad) < 0.05
    n = good["numbers"]
    assert n["test_second_half"]["rms_px"] < 0.15 and n["test_second_half"]["worst_cell_px"] < 0.1
    assert n["factory_second_half"]["rms_px"] > n["test_second_half"]["rms_px"]
    assert abs(n["length_mm"] - 180) < 0.3
    assert n["pictures"]["fit"] <= limits.CALIB_MAX_PICTURES
    assert good["red_lines"] == []


def test_file_is_readable_by_the_library(good, tmp_path):
    p = tmp_path / "head_camera_cam7.json"
    cc.write_json(p, good)
    st = load_stereo(p)
    assert st.size == SIZE and st.serial == "cam7" and st.source == good["source"]
    assert len(st.D0) in (5, 8) and st.T_C1_C0[0, 3] < -0.05


def test_the_halves_do_different_jobs(monkeypatch):
    calls = []
    real = cc.judge
    monkeypatch.setattr(cc, "judge", lambda views, *a: (calls.append([v.picture for v in views]), real(views, *a))[1])
    fits = []
    real_fit = cc.fit_lens
    monkeypatch.setattr(cc, "fit_lens", lambda views, *a: (fits.append([v.sharp for v in views]), real_fit(views, *a))[1])
    fit = make_views(62, 1)
    test = make_views(62, 2) + make_views(62, 3, first=62)
    for v in test:
        v.sharp = 2.0                       # marks pictures of the test recording
    run(fit=fit, test=test)
    five, eight, own, old = calls
    assert five == eight and max(five) < 62          # first half chooses
    assert own == old and min(own) >= 62             # second half reports, factory too
    assert len(fits) == 6
    assert all(set(f) == {1.0} for f in fits[:4])    # the calibration never sees the test recording
    assert all(set(f) == {2.0} for f in fits[4:])    # the second one sees only the test recording


def test_eight_numbers_only_when_better(good):
    c = good["numbers"]["choice_first_half_rms_px"]
    assert good["source"] == "own5" and not c["8"] < 0.95 * c["5"]
    lens = TRUE._replace(D0=D8, D1=D8)
    r = run(fit=make_views(62, 1, lens), test=make_views(62, 2, lens) + make_views(62, 3, lens, first=62),
            factory=lens)
    c = r["numbers"]["choice_first_half_rms_px"]
    assert r["source"] == "own8" and c["8"] < 0.95 * c["5"] and len(r["D0"]) == 8


def no_top_left(px):
    return not ((px[:, 0] < SIZE[0] / 4 + 5) & (px[:, 1] < SIZE[1] / 3 + 5)).any()


def test_coverage_corner_missing_in_fit():
    text = stops("coverage", fit=make_views(62, 1, allowed=no_top_left))
    assert "--fit" in text and "!" in text


def test_coverage_corner_missing_in_second_half_of_test():
    test = make_views(62, 2) + make_views(62, 3, first=62, allowed=no_top_left)
    assert "second half" in stops("coverage", test=test)


def test_coverage_corner_missing_in_first_half_only_is_fine():
    assert run(test=make_views(62, 2, allowed=no_top_left) + make_views(62, 3, first=62))["passed"]


def test_coverage_60_pictures_from_12_places():
    base = make_views(12, 1)
    r = np.random.default_rng(0)
    again = [cc.View(i, [None if e is None else (e[0], e[1] + r.normal(0, 0.3, e[1].shape))
                         for e in base[i % 12].eyes], 1.0, base[i % 12].R) for i in range(60)]
    assert len(cc.places(again)) == 12
    stops("coverage", fit=again)


def test_coverage_too_few_places_alone():
    """all cells filled, only the number of places is too small (test recording: second fit)"""
    fit = make_views(45, 1)
    assert "different places" in stops("coverage", fit=fit)


def test_square_typed_one_percent_wrong():
    stops("scale", spec=SPEC._replace(square_mm=30.3, marker_mm=22.22))


def test_baseline_far_from_factory():
    far = FACTORY._replace(T_C1_C0=geom.make(T10[:3, :3], T10[:3, 3] * 1.03))
    assert "apart" in stops("scale", factory=far)
    near = FACTORY._replace(T_C1_C0=geom.make(T10[:3, :3], T10[:3, 3] * (1 + 0.0009 / 0.0606)))
    assert run(factory=near)["red_lines"]


def test_lens_centre_10_px_off_in_the_test_clip_only():
    moved = TRUE._replace(K0=K0 + [[0, 0, 10], [0, 0, 10], [0, 0, 0]], K1=K1 + [[0, 0, 10], [0, 0, 10], [0, 0, 0]])
    test = make_views(62, 2, moved) + make_views(62, 3, moved, first=62)
    assert "centre" in stops("lens_unstable", test=test)


def test_halves_exchanged():
    swap = lambda views: [cc.View(v.picture, v.eyes[::-1], v.sharp, v.R) for v in views]
    stops("eyes_swapped", fit=swap(make_views(62, 1)), test=swap(make_views(62, 2) + make_views(62, 3, first=62)))


@pytest.mark.parametrize("name", ["BOARD_RMS_PX", "BOARD_CELL_PX"])
def test_above_a_board_limit_is_not_passed(monkeypatch, name):
    """noise large enough to pass 0.5 px stops as lens_unstable first, so the limit is lowered"""
    monkeypatch.setattr(limits, name, 0.01)
    r = run()
    assert not r["passed"]


def test_new_place_needs_30_px_or_5_degrees():
    a = make_views(1, 4)[0]
    shifted = lambda d: cc.View(1, [None if e is None else (e[0], e[1] + [d, 0]) for e in a.eyes], 1.0, a.R)
    turned = lambda deg: cc.View(1, a.eyes, 1.0, a.R @ geom.exp_so3([0, 0, np.radians(deg)]))
    assert cc.same_place(a, shifted(29)) and not cc.same_place(a, shifted(31))
    assert cc.same_place(a, turned(4.5)) and not cc.same_place(a, turned(5.5))


def test_choose_keeps_the_rare_cells():
    common = make_views(80, 5, allowed=no_top_left)
    rare = make_views(200, 6, first=80)
    rare = [v for v in rare if v.eyes[0] is not None and not no_top_left(v.eyes[0][1])
            and v.eyes[1] is not None and not no_top_left(v.eyes[1][1])][:5]
    chosen = cc.choose(common + rare, SIZE, 60)
    corners, pictures = cc.cell_counts(chosen, SIZE)
    assert len(chosen) == 60 and (pictures[:, 0] >= 3).all() and (corners[:, 0] >= 20).all()


def test_motion_of_the_corners():
    r = np.random.default_rng(1)
    img = cv2.GaussianBlur(r.integers(0, 255, (400, 600)).astype(np.uint8), (0, 0), 2)
    pts = np.array([[x, y] for x in range(100, 500, 60) for y in range(80, 320, 60)], float)
    for dx in (0.0, 0.3, 0.8, 4.0):
        before = cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, 0]]), (600, 400), flags=cv2.INTER_CUBIC)
        assert abs(cc.motion_px(img, before, pts) - dx) < 0.1


def args(**kw):
    a = dict(board="A4", square_mm="30", marker_mm="22", check_mm="180", fit="a", test="b", out="c")
    a.update(kw)
    return [x for k, v in a.items() for x in ("--" + k.replace("_", "-"), v)]


def test_command_line():
    assert cc.parse(args())[1] == SPEC
    lab = cc.parse(args(board="lab", squares_x="10", squares_y="7", dictionary="DICT_4X4_50", legacy="yes"))[1]
    assert lab == cc.Board("lab", 10, 7, 30.0, 22.0, "DICT_4X4_50", True)
    for bad in (args(board="lab"), args(squares_x="8"), args(marker_mm="31")):
        with pytest.raises(SystemExit):
            cc.parse(bad)
    help_text = subprocess.run([str(ROOT / ".venv/bin/python"), str(ROOT / "calib_camera.py"), "--help"],
                               capture_output=True, text=True, check=True).stdout
    for option in ("--board", "--square-mm", "--marker-mm", "--check-mm", "--fit", "--test", "--out", "Example"):
        assert option in help_text


# ------------------------------------------------------------------ drawn recordings
def command(rec_fit, rec_test, out, *more, square=30.0):
    return subprocess.run([str(ROOT / ".venv/bin/python"), str(ROOT / "calib_camera.py"), "--board", "A4",
                           "--square-mm", str(square), "--marker-mm", "22.0", "--check-mm", "180.0",
                           "--fit", str(rec_fit), "--test", str(rec_test), "--out", str(out), *more],
                          capture_output=True, text=True)


def drawn_places(setup, seed, n):
    """board places (T_C_Board in cam0) from the same generator as the fast tests"""
    lens = Stereo(setup.K0, setup.D0, setup.K1, setup.D1, setup.T_C1_C0, SIZE, "x", "factory", None)
    out = []
    for v in make_views(n, seed, lens, noise=0.0):
        ids, px = v.eyes[0] if v.eyes[0] is not None else v.eyes[1]
        K, D = (setup.K0, setup.D0) if v.eyes[0] is not None else (setup.K1, setup.D1)
        ok, rvec, tvec = cv2.solvePnP(OBJ[ids], px, K, D)
        rvec, tvec = cv2.solvePnPRefineLM(OBJ[ids], px, K, D, rvec, tvec)
        T = geom.make(cv2.Rodrigues(rvec)[0], tvec.ravel())
        out.append(T if v.eyes[0] is not None else geom.inv(setup.T_C1_C0) @ T)
    return out


@pytest.mark.video
def test_drawn_recordings_through_the_command_line(tmp_path, monkeypatch):
    import copy

    import fake
    real_setup = fake.Setup

    def setup_without_fold(seed=0):
        """the made-up lens of tests/fake.py folds back before the picture corners and then draws
        a mirrored copy there; a weaker k2 keeps it valid over the whole picture"""
        s = real_setup(seed)
        s.D0, s.D1 = s.D0.copy(), s.D1.copy()
        s.D0[1] = s.D1[1] = -0.012
        return s

    monkeypatch.setattr(fake, "Setup", setup_without_fold)
    setup = fake.Setup(0)
    # tests/fake.py draws the pictures; the board places are ours (see drawn_places)
    monkeypatch.setattr(fake, "board_places",
                        lambda s, plan, name: drawn_places(s, *{"fit": (11, 72), "test": (12, 90)}[plan["part"]]))
    wrong = copy.copy(setup)                  # the factory file the calibration starts from is off
    wrong.K0, wrong.K1 = setup.K0.copy(), setup.K1.copy()
    for K in (wrong.K0, wrong.K1):
        K += [[8, 0, 8], [0, 8, -8], [0, 0, 0]]
    takes = {}
    for seed, part in ((1, "fit"), (2, "test")):
        takes[part] = fake.build(tmp_path, "board", part=part, board="A4", seed=seed, name=part)
        (takes[part]["session"] / "stereo_calibration.bin").write_bytes(
            fake.calibration_bytes(wrong, fake.CAMERA_SERIAL))
    fit, test = takes["fit"], takes["test"]

    out = tmp_path / "result"
    done = command(fit["session"], test["session"], out)
    print(done.stdout)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    result = json.loads((out / f"head_camera_{fake.CAMERA_SERIAL}.json").read_text())
    assert result["passed"]
    for key, true in (("K0", setup.K0), ("K1", setup.K1)):
        off = np.array(result[key]) - true
        print(key, "fx fy off", off[0, 0].round(3), off[1, 1].round(3), "cx cy off", off[0, 2].round(3),
              off[1, 2].round(3))
        assert abs(off[0, 2]) < 1.0 and abs(off[1, 2]) < 1.0
        assert abs(off[0, 0]) < 2.0 and abs(off[1, 1]) < 2.0
    d = np.array(result["T_C1_C0"])[:3, 3] - setup.T_C1_C0[:3, 3]
    print("second eye off, mm", (1000 * d).round(3), "rms", result["numbers"]["test_second_half"]["rms_px"])
    assert np.abs(d[:2]).max() < 0.0003 and abs(d[2]) < 0.001
    assert json.loads((out / "board.json").read_text()) == {
        "board": "A4", "square_mm": 30.0, "marker_mm": 22.0, "squares_x": 8, "squares_y": 6,
        "dictionary": "DICT_5X5_100", "legacy": False}
    assert len(result["inputs"]["fit"]["sha256"]) == 64
    assert result["inputs"]["fit"]["sha256"] != result["inputs"]["test"]["sha256"]

    again = command(fit["session"], test["session"], out)
    assert again.returncode == 2 and "STOP [exists]" in again.stderr
    same = command(fit["session"], fit["session"], tmp_path / "r2")
    assert same.returncode == 2 and "STOP [reused]" in same.stderr and not (tmp_path / "r2").exists()


def test_cells_with_few_corners_are_not_judged(monkeypatch):
    """a cell with 2 corners and 1 px error does not fail; a filled cell with 0.4 px does"""
    def view(n_corners, u):
        px = np.column_stack([np.linspace(u, u + 50, n_corners), np.full(n_corners, 100.0)])
        return cc.View(0, [(np.arange(n_corners), px), None])

    views = [view(2, 100.0), view(30, 1000.0), view(30, 1500.0)]        # cells 0, 2, 3
    wrong = {0: 1.0, 1: 0.0, 2: 0.0}
    number = {id(v): k for k, v in enumerate(views)}
    monkeypatch.setattr(cc, "pose_errors", lambda v, *a: [np.tile([wrong[number[id(v)]], 0.0],
                                                                  (len(v.eyes[0][0]), 1)), None])
    r = cc.judge(views, OBJ, TRUE, SIZE)
    assert r["cell_corners"][0][:4] == [2, 0, 30, 30] and r["cell_mean_px"][0][0] == pytest.approx(1.0)
    assert r["worst_cell_px"] == 0.0 and r["rms_px"] < limits.BOARD_RMS_PX and cc.passes(r)
    wrong[1] = 0.4
    r = cc.judge(views, OBJ, TRUE, SIZE)
    assert r["worst_cell_px"] == pytest.approx(0.4) and r["rms_px"] < limits.BOARD_RMS_PX and not cc.passes(r)
    assert not cc.passes(cc.judge(views[:1], OBJ, TRUE, SIZE))       # nothing to judge: not passed


@pytest.mark.parametrize("passed", [True, False])
def test_a_failed_calibration_gets_another_name(good, tmp_path, monkeypatch, capsys, passed):
    """main() with the slow parts replaced: what is written under which name"""
    class Session:
        def __init__(self, folder, stereo):
            self.folder, self.video = Path(folder), Path(folder) / "video.h265"
            self.picture_size, self.main_stretch, self.pictures = SIZE, (0, 9), 10

    for name in ("fit", "test"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "video.h265").write_bytes(name.encode())
        (folder / cc.ego.TIMING).write_text("x")
        (folder / "stereo_calibration.bin").write_bytes(b"x")
    monkeypatch.setattr(cc, "load_stereo", lambda p: FACTORY)
    monkeypatch.setattr(cc.ego, "EgoSession", Session)
    monkeypatch.setattr(cc, "read_clip", lambda *a: [])
    monkeypatch.setattr(cc, "calibrate", lambda *a: dict(good, passed=passed))
    out = tmp_path / "out"
    argv = args(fit=str(tmp_path / "fit"), test=str(tmp_path / "test"), out=str(out))
    assert cc.main(argv) == (0 if passed else 1)
    names = sorted(p.name for p in out.iterdir())
    last = capsys.readouterr().out.strip().splitlines()[-1]
    if passed:
        assert names == ["board.json", "head_camera_cam7.json"]
    else:
        assert names == ["head_camera_cam7_FAILED.json"]
        assert "record both clips again" in last and "corners" in last and "flat" in last
    with pytest.raises(Stop) as stop:
        cc.main(argv)
    assert stop.value.code == "exists"
