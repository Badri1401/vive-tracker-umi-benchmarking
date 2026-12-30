"""read_cube.py on drawn recordings with known truth, and the planted faults of SPEC 6 that
belong to it. The pictures are drawn with the primitives of tests/fake.py (which imports nothing
from vb/). A few still poses, each repeated with new noise: fast, and enough for the counts."""
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

import fake
import read_cube
from vb import cube_pose, limits
from vb.stop import Stop

pytestmark = pytest.mark.video

SETUP = fake.Setup(0)
BAD_START = 4          # pictures with flag-3 rows before the first pose


def cube_poses(n: int, seed: int = 7) -> list:
    """n pictures of both grippers: {hand: T_C0_Q}, two or more markers in both eyes."""
    r = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        pose = {}
        for hand in ("right", "left"):
            p, rv = fake.random_pose(r, SETUP, hand)
            pose[hand] = fake.make(Rot.from_rotvec(rv).as_matrix() @ SETUP.R_nat, p)
        out.append(pose)
    return out


def record(root: Path, poses: list, repeat: int, faults=(), blur: float = 0.9, board: bool = False,
           drawn_ids=None) -> Path:
    """A decrypted session folder. drawn_ids: {hand: {marker id: id that is printed}}."""
    faults = set(faults)
    fake.write_calib(root, SETUP)
    session = root / "session-decrypted"
    session.mkdir()
    lenses, eyes = fake.camera_model(SETUP, faults)
    T_C_W = [T @ fake.inv(SETUP.T_W_C) for T in eyes]
    base = [fake.background(lenses[e], T_C_W[e], SETUP.seed, SETUP.table_z) for e in (0, 1)]
    if board:
        outline, sample = fake.board_sample("A3")
        for e in (0, 1):
            fake.paint(base[e], lenses[e], T_C_W[e] @ SETUP.T_W_Board, outline, sample, scale=3)
    side = 0.040 if "marker_40mm" in faults else 0.038
    r = np.random.default_rng(3)
    writer = fake.VideoWriter(session / "video.h265", (3840, 1200), f"{sorted(faults)} {len(poses)} {board}")
    pictures = []
    for pose in poses:
        clean = []
        for e in (0, 1):
            img = base[e].copy()
            for hand in sorted(pose, key=lambda h: -pose[h][2, 3]):  # far first
                for i, T_Q_M in SETUP.T_Q_M[hand].items():
                    T = eyes[e] @ pose[hand] @ T_Q_M
                    if -(T[:3, 2] @ T[:3, 3]) / np.linalg.norm(T[:3, 3]) < 0.05:
                        continue
                    printed = (drawn_ids or {}).get(hand, {}).get(i, i)
                    outline, sample = fake.marker_sample(printed, side)
                    fake.paint(img, lenses[e], T, outline, sample)
            clean.append(img)
        for _ in range(repeat):
            halves = [fake.finish(clean[e], r, blur, faults) for e in (0, 1)]
            if "halves_swapped" in faults:
                halves = halves[::-1]
            writer.write(np.hstack(halves))
            v = len(pictures)
            pts = 300_000_000 + int(round(v * fake.PERIOD * 1e6))
            pictures.append([dict(cap=v, tau=v * fake.PERIOD, pts=[pts, pts + 20], exp=[1000, 1000],
                                  flags=3 if v < BAD_START else 31, shift_us=0.0)])
    writer.close()
    fake.write_timing(session / "h265_frame_meta.csv", pictures, {})
    (session / "stereo_calibration.bin").write_bytes(fake.calibration_bytes(SETUP, fake.CAMERA_SERIAL))
    return session


def argv(root: Path, out: Path, *more, session=None, layout=True, stereo=None) -> list:
    calib = root / "calib"
    args = ["--session", str(session or root / "session-decrypted"), "--rig", str(root / "rig.json"),
            "--stereo", str(stereo or calib / f"head_camera_{fake.CAMERA_SERIAL}.json"), "--out", str(out),
            "--workers", "1"]
    args += ["--layout", str(calib / "cube_right.json"), str(calib / "cube_left.json")] if layout else \
            ["--layout", "cad"]
    return args + list(more)


def rows_of(out: Path) -> list:
    with open(out / "cube.csv", newline="") as f:
        return list(csv.DictReader(f))


def errors(rows: list, poses: list, repeat: int) -> tuple:
    """(mm, deg) of the rows with status ok against the truth."""
    mm, deg = [], []
    for row in rows:
        if row["status"] != "ok":
            continue
        T = poses[int(row["video_frame"]) // repeat][row["hand"]]
        p = np.array([float(row[k]) for k in ("x", "y", "z")])
        R = Rot.from_quat([float(row[k]) for k in ("qx", "qy", "qz", "qw")]).as_matrix()
        mm.append(1000 * np.linalg.norm(p - T[:3, 3]))
        deg.append(np.degrees(np.linalg.norm(Rot.from_matrix(T[:3, :3].T @ R).as_rotvec())))
    return np.array(mm), np.array(deg)


# many distinct poses: the accuracy of a cube pose varies from pose to pose far more than from
# picture to picture
GOOD_POSES = cube_poses(16)
REPEAT = 4             # 64 pictures


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    root = tmp_path_factory.mktemp("good")
    record(root, GOOD_POSES, REPEAT, board=True, blur=0.8)
    return root


def recording(tmp_path_factory, name, **kw) -> Path:
    root = tmp_path_factory.mktemp(name)
    record(root, GOOD_POSES, REPEAT, **kw)
    return root


@pytest.fixture
def confirmed(monkeypatch):
    monkeypatch.setattr(limits, "DISTANCE_CONFIRMED", True)


# ------------------------------------------------------------------ a good recording
@pytest.fixture(scope="module")
def good_run(good, tmp_path_factory):
    """read_cube.py once on the good recording, with the distance limits confirmed."""
    out = tmp_path_factory.mktemp("good_out") / "take"
    before = limits.DISTANCE_CONFIRMED
    limits.DISTANCE_CONFIRMED = True
    try:
        read_cube.main(argv(good, out, "--board", "A3", "--square-mm", "45", "--marker-mm", "33",
                            "--overlay", "2"))
    finally:
        limits.DISTANCE_CONFIRMED = before
    return out


def test_good_take_accuracy(good_run):
    """The limits of SPEC 8.4 for blur 0.8 px."""
    rows = rows_of(good_run)
    mm, deg = errors(rows, GOOD_POSES, REPEAT)
    print(f"ok rows {len(mm)}, median {np.median(mm):.2f} mm {np.median(deg):.2f} deg, "
          f"max {mm.max():.2f} mm {deg.max():.2f} deg")
    assert len(mm) > 0.9 * (len(rows) - 2 * BAD_START)
    assert np.median(mm) < 1.0 and np.median(deg) < 0.4


def test_good_take(good, good_run, confirmed):
    out = good_run
    rows = rows_of(out)
    assert list(rows[0]) == read_cube.CSV_COLUMNS.split(",")
    assert len(rows) == 2 * len(GOOD_POSES) * REPEAT
    assert [r["status"] for r in rows[:2 * BAD_START]] == ["no_time"] * 2 * BAD_START
    assert all(r["x"] == "" and r["t_us"] == "" for r in rows[:2 * BAD_START])
    info = json.loads((out / "cube.json").read_text())
    assert info["eye_order"] == "ok" and abs(info["eye_order_x_mm"] + 60) < 2
    assert info["epipolar_status"] == "ok" and info["epipolar_miss_px"] < 1.0
    assert info["distance"]["status"] == "ok" and abs(info["distance"]["value"]) < 0.005
    assert info["layout_source"] == "layout" and info["inputs"]["stereo"]["passed"] is True
    assert info["inputs"]["video"]["sha256"] == read_cube.sha256(good / "session-decrypted" / "video.h265")
    assert info["ego"]["main_stretch"][0] == BAD_START
    assert sum(info["counts"]["right"].values()) == len(GOOD_POSES) * REPEAT
    # counts and edge shifts of cube.json fit the other numbers
    for hand in ("right", "left"):
        seen = [r["status"] for r in rows if r["hand"] == hand]
        assert info["counts"][hand] == {s: seen.count(s) for s in set(seen)}
    edges = info["edge_shift"]
    drawn = {str(i) for h in SETUP.T_Q_M for i in SETUP.T_Q_M[h]}
    assert edges and set(edges) <= drawn
    for i, e in edges.items():
        assert e["own"] + e["median"] + e["none"] <= 2 * (len(rows) // 2 - BAD_START)
        assert (e["shift_px"] is None) == (e["own"] == 0)
        if e["own"]:
            assert -1.0 < e["shift_px"] < 3.0 and -3.0 < e["shift_percent"] < 8.0
    print("edge shift", {i: (e["own"], e["median"], e["none"], None if e["shift_px"] is None
                             else round(e["shift_px"], 2)) for i, e in edges.items()})
    truth = SETUP.T_C_Board()
    for end in ("start", "end"):
        T = np.array(info["board"][end]["T_C_Board"])
        d = fake.inv(truth) @ T
        off = 1000 * np.linalg.norm(d[:3, 3]), np.degrees(np.linalg.norm(Rot.from_matrix(d[:3, :3]).as_rotvec()))
        print(f"board {end}: {off[0]:.2f} mm {off[1]:.3f} deg, {info['board'][end]['corners']} corners")
        assert off[0] < 1.0 and off[1] < 0.15
    assert len(list((out / "overlay").glob("*.jpg"))) == 2

    # exists: nothing is overwritten without --force, and --force works
    out = shutil.copytree(out, good / "again", dirs_exist_ok=True)
    before = (out / "cube.csv").read_bytes()
    with pytest.raises(Stop) as stop:
        read_cube.main(argv(good, out))
    assert stop.value.code == "exists" and (out / "cube.csv").read_bytes() == before

    # no help from the reference: the same bytes with a Vive folder next to the output
    (out / "vive").mkdir()
    (out / "vive" / "vive.csv").write_text("rubbish")
    read_cube.main(argv(good, out, "--force"))
    assert (out / "cube.csv").read_bytes() == before


def test_left_eye_only(good, tmp_path):
    out = tmp_path / "take"
    read_cube.main(argv(good, out, "--eyes", "left", layout=False))
    info = json.loads((out / "cube.json").read_text())
    assert info["eye_order"] == "not checked" and info["distance"]["status"] == "not checked"
    assert info["layout_source"] == "cad" and info["inputs"]["layout"] == {"right": "cad", "left": "cad"}
    assert {r["n_eyes"] for r in rows_of(out) if r["status"] == "ok"} == {"1"}


def test_find_only_needs_no_calibration(good, tmp_path, capsys):
    read_cube.main(["--session", str(good / "session-decrypted"), "--rig", str(good / "rig.json"),
                    "--out", str(tmp_path), "--find-only", "--workers", "1"])
    found = json.loads((tmp_path / "find.json").read_text())
    drawn = {str(i) for hand in SETUP.T_Q_M for i in SETUP.T_Q_M[hand]}
    both = {i for i, c in found["ids"].items() if c["both"] >= REPEAT}
    assert both and both <= drawn
    assert not (tmp_path / "cube.csv").exists()
    assert "unknown IDs" in capsys.readouterr().out


def test_out_inside_the_session_is_refused(good):
    with pytest.raises(SystemExit):
        read_cube.main(argv(good, good / "session-decrypted" / "out"))
    assert not (good / "session-decrypted" / "out").exists()


def test_two_layouts_of_one_hand(good, tmp_path):
    args = argv(good, tmp_path / "t")
    args[args.index(str(good / "calib" / "cube_left.json"))] = str(good / "calib" / "cube_right.json")
    with pytest.raises(Stop) as stop:
        read_cube.main(args)
    assert stop.value.code == "rig_field"


def test_version_1_calibration(good, tmp_path):
    import struct
    import zlib
    d = np.r_[SETUP.K0.ravel(), SETUP.D0, np.zeros(3), SETUP.K1.ravel(), SETUP.D1, np.zeros(3),
              np.eye(3).ravel(), [-60.0, 0, 0]]
    d = np.r_[d, np.zeros(112 - len(d))]
    body = (b"ZXCZ" + struct.pack("<II", 1, 896) + fake.CAMERA_SERIAL.encode().ljust(52, b"\0") + d.tobytes())
    (tmp_path / "v1.bin").write_bytes(body + struct.pack("<I", zlib.crc32(body)))
    with pytest.raises(Stop) as stop:
        read_cube.main(argv(good, tmp_path / "t", stereo=tmp_path / "v1.bin"))
    assert stop.value.code == "size" and not (tmp_path / "t").exists()


# ------------------------------------------------------------------ planted faults
def stopped(root: Path, out: Path, *codes):
    with pytest.raises(Stop) as stop:
        read_cube.main(argv(root, out))
    print(stop.value)
    assert stop.value.code in codes, stop.value
    assert not (out / "cube.csv").exists() and not (out / "cube.json").exists()
    return stop.value.code


def test_halves_exchanged(tmp_path_factory, tmp_path):
    stopped(recording(tmp_path_factory, "swapped", faults=("halves_swapped",)), tmp_path,
            "eyes_swapped", "calibration_misfit")


def test_lens_turned_up(tmp_path_factory, tmp_path):
    stopped(recording(tmp_path_factory, "up", faults=("lens_up",)), tmp_path, "calibration_misfit")


@pytest.mark.parametrize("fault", ["lens_side_plus", "lens_side_minus"])
def test_lens_turned_sideways(tmp_path_factory, tmp_path, monkeypatch, fault):
    root = recording(tmp_path_factory, fault, faults=(fault,))
    # not confirmed yet: no stop, a red line in the result
    monkeypatch.setattr(limits, "DISTANCE_CONFIRMED", False)
    read_cube.main(argv(root, tmp_path / "a"))
    distance = json.loads((tmp_path / "a" / "cube.json").read_text())["distance"]
    print(distance["line"])
    assert distance["status"] == "distance_unconfirmed" and distance["red"]
    assert abs(distance["value"]) > limits.DISTANCE_STOP_SHARE
    # confirmed: stop, and an earlier result of this take does not stay
    monkeypatch.setattr(limits, "DISTANCE_CONFIRMED", True)
    with pytest.raises(Stop) as stop:
        read_cube.main(argv(root, tmp_path / "a", "--force"))
    assert stop.value.code == "distance_mismatch"
    assert not (tmp_path / "a" / "cube.csv").exists() and not (tmp_path / "a" / "cube.json").exists()
    failed = json.loads((tmp_path / "a" / "cube_failed.json").read_text())
    assert failed["code"] == "distance_mismatch" and failed["counts"]


def test_marker_of_40_mm(tmp_path_factory, tmp_path, confirmed):
    stopped(recording(tmp_path_factory, "big", faults=("marker_40mm",)), tmp_path, "distance_mismatch")


def test_over_exposed(tmp_path_factory, tmp_path, confirmed):
    root = recording(tmp_path_factory, "bright", faults=("overexposed",))
    read_cube.main(argv(root, tmp_path))
    mm, deg = errors(rows_of(tmp_path), GOOD_POSES, REPEAT)
    print(f"over-exposed: median {np.median(mm):.2f} mm {np.median(deg):.2f} deg, {len(mm)} rows")
    assert len(mm) and np.median(mm) < 2.0


def test_same_id_on_both_cubes(tmp_path_factory, tmp_path):
    back = {hand: {face: i for i, face in SETUP.faces[hand].items()} for hand in ("right", "left")}
    # both cubes in front: the left one carries the ID of the right one, in every picture
    poses = []
    for k in range(3):
        pose = {}
        for hand, x in (("right", 0.09), ("left", -0.09)):
            p = np.array([x, 0.02 * k, 0.45])
            rv = fake.facing_rv(SETUP, hand, (back[hand]["cube_back"], back[hand]["cube_top"]), p)
            pose[hand] = fake.make(Rot.from_rotvec(rv).as_matrix() @ SETUP.R_nat, p)
        poses.append(pose)
    root = tmp_path_factory.mktemp("twice")
    record(root, poses, REPEAT, drawn_ids={"left": {back["left"]["cube_back"]: back["right"]["cube_back"]}})
    stopped(root, tmp_path, "duplicate_id")
    failed = json.loads((tmp_path / "cube_failed.json").read_text())
    assert str(back["right"]["cube_back"]) in failed["duplicates"]
    assert failed["counts"]["right"]["duplicate_id"] > limits.DUPLICATE_MAX_PICTURES


def test_neither_script_imports_vive_io():
    import subprocess
    import sys
    code = "import sys, read_cube, cube_layout; assert 'vb.vive_io' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(read_cube.__file__).parent)


def test_edge_shift_numbers():
    """Median of the measured shifts only; the others are counted."""
    edges = {}
    for px, how in ((0.2, "own"), (0.4, "own"), (0.9, "own"), (0.4, "median"), (0.0, "none")):
        read_cube.count_edges(edges, cube_pose.Found(how={21: how}, shift_px={21: px},
                                                     shift_percent={21: 10 * px}))
    read_cube.count_edges(edges, cube_pose.Found(how={22: "none"}, shift_px={22: 0.0}, shift_percent={22: 0.0}))
    report = read_cube.edge_report(edges)
    assert report["21"] == {"own": 3, "median": 1, "none": 1, "shift_px": 0.4, "shift_percent": 4.0}
    assert report["22"] == {"own": 0, "median": 0, "none": 1, "shift_px": None, "shift_percent": None}


# ------------------------------------------------------------------ worker processes
def test_two_workers_give_the_same_bytes(good, tmp_path):
    board = ["--board", "A3", "--square-mm", "45", "--marker-mm", "33"]
    for n in (1, 2):
        read_cube.main(argv(good, tmp_path / str(n), *board, "--workers", str(n)))
        read_cube.main(["--session", str(good / "session-decrypted"), "--rig", str(good / "rig.json"),
                        "--out", str(tmp_path / str(n)), "--find-only", "--workers", str(n)])
    for name in ("cube.csv", "cube.json", "find.json"):
        assert (tmp_path / "1" / name).read_bytes() == (tmp_path / "2" / name).read_bytes(), name


def test_two_workers_give_the_same_layout_pictures(good):
    import cube_layout
    from vb.rig import load_rig, load_stereo
    stereo = load_stereo(good / "calib" / f"head_camera_{fake.CAMERA_SERIAL}.json")
    session = read_cube.ego.EgoSession(good / "session-decrypted", stereo)
    rig = load_rig(good / "rig.json")
    one, two = (cube_layout.collect(session, rig, "right", n) for n in (1, 2))
    assert one[0] and one[1:] == two[1:] and len(one[0]) == len(two[0])
    for a, b in zip(one[0], two[0]):
        assert a["video_frame"] == b["video_frame"]
        for x, y in zip(a["eyes"], b["eyes"]):
            assert sorted(x) == sorted(y) and all(np.array_equal(x[i], y[i]) for i in x)


def _double_or_stop(context, value):
    if value == context:
        raise Stop("count", "planted stop in a worker")
    if value == -context:
        raise ValueError("planted error in a worker")
    return 2 * value


def test_order_stop_and_error_of_workers():
    import multiprocessing

    def items(values):
        return ((v, None if v % 5 == 0 else (v,)) for v in values)

    got = list(read_cube.in_order(_double_or_stop, 1000, items(range(1, 40)), 2))
    assert got == [(v, None if v % 5 == 0 else 2 * v) for v in range(1, 40)]
    with pytest.raises(Stop) as stop:
        list(read_cube.in_order(_double_or_stop, 7, items(range(1, 40)), 2))
    assert stop.value.code == "count" and "planted" in stop.value.text
    with pytest.raises(ValueError, match="planted"):
        list(read_cube.in_order(_double_or_stop, -7, items(range(1, 40)), 2))
    assert not multiprocessing.active_children()


def test_workers_read_only_a_short_way_ahead():
    taken = []

    def items():
        for v in range(1, 200):
            taken.append(v)
            yield v, (v,)

    results = read_cube.in_order(_double_or_stop, 1000, items(), 2)
    next(results)
    assert len(taken) <= read_cube.BATCH * 4
    results.close()


@pytest.mark.parametrize("how", ["ctrl_c", "killed"])
def test_no_process_stays(good, tmp_path, how):
    import os
    import signal
    import subprocess
    import sys
    import time
    args = argv(good, tmp_path / "t", "--workers", "2")
    proc = subprocess.Popen([sys.executable, str(Path(read_cube.__file__)), *args], start_new_session=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    seen = b""
    while b"reading the cubes" not in seen:
        chunk = proc.stderr.read1(4096)
        assert chunk, seen.decode(errors="replace")
        seen += chunk
    time.sleep(1.5)  # the workers are starting or at work
    if how == "ctrl_c":
        os.killpg(proc.pid, signal.SIGINT)  # as a terminal does: the whole group
    else:
        proc.kill()                          # only the main process, without any chance to tidy up
    proc.communicate(timeout=60)
    assert proc.returncode != 0 and not (tmp_path / "t" / "cube.csv").exists()

    def group_alive():
        for p in Path("/proc").glob("[0-9]*/stat"):
            try:
                fields = p.read_text().rsplit(")", 1)[1].split()
            except OSError:
                continue
            if int(fields[2]) == proc.pid and fields[0] != "Z":
                return True
        return False

    end = time.time() + 15
    while group_alive() and time.time() < end:
        time.sleep(0.2)
    assert not group_alive()
