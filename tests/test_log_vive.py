"""Tests of log_vive.py with small hand-made fake device files (SPEC 5.5, 4.0, 4.2, 6)."""
import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import log_vive  # noqa: E402

SCRIPT = str(ROOT / "log_vive.py")
COLUMNS = (["poll", "t_pc_ns", "call_us", "dev", "connected", "valid", "result", "activity"]
           + [f"m{r}{c}" for r in range(3) for c in range(4)]
           + ["vx", "vy", "vz", "wx", "wy", "wz"])


def tracker(serial, x=0.1, **more):
    return {"serial": serial, "class": "tracker", "model": "VIVE Tracker 3.0", "pos": [x, 1.0, 0.0],
            **more}


def station(serial="LHB-1", **more):
    return {"serial": serial, "class": "station", "model": "Valve SR", "pos": [1.0, 2.0, 1.0], **more}


def scene(tmp_path, devices=None, **more):
    """Write a fake device file and return its path."""
    data = {"universe_id": 12345, "wait_s": 0.2, "list_s": 0.2,
            "devices": devices if devices is not None
            else [tracker("LHR-R"), tracker("LHR-L", 0.3), station()], **more}
    path = tmp_path / "scene.json"
    path.write_text(json.dumps(data))
    return str(path)


def rig(tmp_path, right="LHR-R", left="LHR-L", head=None, reference=None):
    data = {name: {"tracker_serial": value} for name, value in
            (("right", right), ("left", left), ("head", head), ("reference", reference))}
    path = tmp_path / "rig.json"
    path.write_text(json.dumps(data))
    return str(path)


def run(*args, env=None):
    return subprocess.run([sys.executable, SCRIPT, *args], capture_output=True, text=True,
                          timeout=40, env=env)


def read_log(out):
    """Check every line is whole and return (rows, station rows, vive.json)."""
    tables = []
    for name in ("vive.csv", "stations.csv"):
        text = (Path(out) / name).read_text()
        assert text.endswith("\n"), f"{name} ends in the middle of a line"
        lines = list(csv.reader(text.splitlines()))
        assert lines[0] == COLUMNS
        assert all(len(line) == len(COLUMNS) for line in lines[1:])
        tables.append([dict(zip(COLUMNS, map(float, line))) for line in lines[1:]])
    info = json.loads((Path(out) / "vive.json").read_text())
    assert not list(Path(out).glob("*.tmp"))
    return tables[0], tables[1], info


def start_logger(*args):
    """Start a recording and wait until vive.csv is on disk, that is, after the 2 s rate check."""
    process = subprocess.Popen([sys.executable, SCRIPT, *args], stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
    out = Path(args[args.index("--out") + 1])
    end = time.time() + 15
    while not (out / "vive.json").exists():
        assert process.poll() is None and time.time() < end, "the logger did not start writing"
        time.sleep(0.05)
    return process


def assert_stop(result, code):
    assert result.returncode == 2, result.stdout + result.stderr
    assert f"STOP [{code}]: " in result.stderr, result.stderr


# ---------------------------------------------------------------- one good recording

@pytest.fixture(scope="module")
def good(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("good")
    out = tmp / "takes" / "calib_right" / "vive"  # none of the parents exists (SPEC 4.0)
    result = run("--fake", scene(tmp), "--rig", rig(tmp), "--out", str(out), "--seconds", "3")
    assert result.returncode == 0, result.stdout + result.stderr
    return result, out, read_log(out)


def test_rows_and_rate(good):
    _, _, (rows, station_rows, info) = good
    polls = sorted({r["poll"] for r in rows})
    assert polls == list(range(len(polls)))
    assert 700 <= len(polls) <= 752               # 3 s at 250/s
    assert len(rows) == 2 * len(polls)            # one row per tracker and poll
    assert {r["dev"] for r in rows} == {0, 1}
    assert len(station_rows) == 3                 # once a second
    assert {r["dev"] for r in station_rows} == {2}
    assert 240 <= info["rate_reached_hz"] <= 251
    for dev in (0, 1):
        times = [r["t_pc_ns"] for r in rows if r["dev"] == dev]
        assert all(b > a for a, b in zip(times, times[1:]))
    assert all(r["valid"] == 1 and r["result"] == 200 and r["connected"] == 1 for r in rows)
    assert rows[0]["m13"] == 1.0 and abs(rows[0]["m03"] - 0.1) < 2e-4


def test_time_is_on_the_raw_clock(tmp_path):
    before = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    assert log_vive.main(["--fake", scene(tmp_path), "--out", str(tmp_path / "v"),
                          "--seconds", "0.6"]) == 0
    after = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    rows = read_log(tmp_path / "v")[0]
    assert all(before < r["t_pc_ns"] < after for r in rows)


def test_vive_json(good):
    _, _, (_, _, info) = good
    assert info["clock"] == "CLOCK_MONOTONIC_RAW"
    assert 0 < info["clock_step_ns"] <= 100_000
    assert info["universe_id"] == 12345
    assert info["prediction_s"] == 0.0 and info["rate_asked_hz"] == 250.0
    assert info["ended"] == "seconds"
    assert abs(info["started_unix_ms"] / 1000 - time.time()) < 120
    assert [d["dev"] for d in info["devices"]] == [0, 1, 2]
    assert [d["role"] for d in info["devices"]] == ["right", "left", None]
    assert [d["class"] for d in info["devices"]] == ["tracker", "tracker", "station"]
    assert len(info["zero_pose"]) == 3 and len(info["zero_pose"][0]) == 4
    assert [c["state"] for c in info["chaperone"]] == [1]
    assert info["steamvr_version"] == "fake" and info["longest_pause_ms"] > 0


def test_folder_and_summary_printed(good):
    result, out, _ = good
    lines = result.stdout.strip().splitlines()
    assert lines[0] == f"Folder: {out}"
    assert lines[-1].startswith(f"Folder: {out} | 3.0 s, 250 polls/s, valid: right LHR-R 100.0%, "
                                "left LHR-L 100.0%")
    assert lines[-1].endswith("stations moved: no")
    assert "right 100%" in result.stderr          # the live line names the roles


def test_the_reader_of_vb_accepts_the_log(good):
    """The colleague's vb.vive_io is the program that reads these files."""
    vive_io = pytest.importorskip("vb.vive_io")
    _, out, (rows, _, _) = good

    class Rig:
        serials = {"right": "LHR-R", "left": "LHR-L", "head": None, "reference": None}

    vive = vive_io.load_vive(out, Rig())
    assert vive.bad_lines == 0
    assert len(vive["right"].t_us) == len(rows) // 2
    assert vive["right"].ok.all() and vive["left"].ok.all()
    assert vive.universe_id == 12345 and vive.zero_pose is not None
    assert list(vive.stations) == ["LHB-1"]


# ---------------------------------------------------------------- ends of a recording

@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_ctrl_c_leaves_complete_files(tmp_path, signum):
    out = tmp_path / "vive"
    process = start_logger("--fake", scene(tmp_path), "--out", str(out))
    time.sleep(0.4)
    process.send_signal(signum)
    stdout, stderr = process.communicate(timeout=10)
    assert process.returncode == 0, stderr
    rows, _, info = read_log(out)
    assert info["ended"] == "ctrl_c"
    assert len(rows) >= 2 * 500
    assert "polls/s, valid:" in stdout


def test_files_grow_while_recording(tmp_path):
    out = tmp_path / "vive"
    process = start_logger("--fake", scene(tmp_path), "--out", str(out))
    first = (out / "vive.csv").stat().st_size
    time.sleep(1.5)
    second = (out / "vive.csv").stat().st_size
    process.kill()  # power cut: what was flushed must still be readable
    process.communicate(timeout=10)
    assert second > first > 0
    assert json.loads((out / "vive.json").read_text())["ended"] is None


def test_steamvr_quit_leaves_complete_files(tmp_path):
    out = tmp_path / "vive"
    result = run("--fake", scene(tmp_path, quit_s=2.6), "--out", str(out))
    assert result.returncode == 0, result.stderr
    rows, _, info = read_log(out)
    assert info["ended"] == "steamvr_quit" and len(rows) > 1000
    assert "SteamVR is closing" in result.stderr


def test_quit_is_acknowledged(tmp_path, monkeypatch):
    made = []
    real = log_vive.fake_api
    monkeypatch.setattr(log_vive, "fake_api", lambda path: made.append(real(path)) or made[0])
    assert log_vive.main(["--fake", scene(tmp_path, quit_s=0.8), "--out", str(tmp_path / "v")]) == 0
    assert made[0].vr.quit_acknowledged


def test_crash_keeps_the_rows(tmp_path, monkeypatch):
    calls = []

    def activity(self, index):
        calls.append(1)
        if len(calls) > 300:
            raise RuntimeError("driver gone")
        return 1

    monkeypatch.setattr(log_vive.FakeSystem, "getTrackedDeviceActivityLevel", activity)
    with pytest.raises(RuntimeError, match="driver gone"):
        log_vive.main(["--fake", scene(tmp_path), "--out", str(tmp_path / "v")])
    rows, station_rows, info = read_log(tmp_path / "v")
    assert len(rows) + len(station_rows) == 300 and info["ended"] == "error"


# ---------------------------------------------------------------- planted faults of SPEC 6

def test_clock_steps_of_15_6_ms(tmp_path):
    out = tmp_path / "takes" / "a" / "vive"
    assert_stop(run("--fake", scene(tmp_path, clock_step_ms=15.6), "--out", str(out)), "clock")
    assert not out.exists()


def test_clock_just_over_and_under_the_limit(tmp_path):
    over = run("--fake", scene(tmp_path, clock_step_ms=0.2), "--out", str(tmp_path / "a"))
    assert_stop(over, "clock")
    under = run("--fake", scene(tmp_path, clock_step_ms=0.05), "--out", str(tmp_path / "b"),
                "--seconds", "0.6")
    assert under.returncode == 0, under.stderr


@pytest.mark.parametrize("seconds", [[], ["--seconds", "1"]])
def test_150_polls_per_second(tmp_path, seconds):
    out = tmp_path / "vive"
    result = run("--fake", scene(tmp_path, call_ms=6.6), "--out", str(out), *seconds)
    assert_stop(result, "polls")
    assert not out.exists()


def test_polls_stop_with_force_keeps_the_old_log(tmp_path):
    out = tmp_path / "vive"
    out.mkdir()
    (out / "vive.csv").write_text("old\n")
    result = run("--fake", scene(tmp_path, call_ms=6.6), "--out", str(out), "--force")
    assert_stop(result, "polls")
    assert (out / "vive.csv").read_text() == "old\n"


@pytest.mark.parametrize("right,left", [(None, "LHR-L"), ("LHR-R", None), (None, None)])
def test_serial_null_in_rig(tmp_path, right, left):
    out = tmp_path / "vive"
    result = run("--fake", scene(tmp_path), "--rig", rig(tmp_path, right, left), "--out", str(out))
    assert_stop(result, "rig_field")
    assert ("right.tracker_serial" in result.stderr) == (right is None)
    assert ("left.tracker_serial" in result.stderr) == (left is None)
    assert not out.exists()


@pytest.mark.parametrize("text", ["not json", "[1, 2]", '{"right": 5}'])
def test_broken_rig_file(tmp_path, text):
    path = tmp_path / "rig.json"
    path.write_text(text)
    assert_stop(run("--fake", scene(tmp_path), "--rig", str(path), "--out", str(tmp_path / "v")),
                "rig_field")


def test_same_serial_twice_in_rig(tmp_path):
    result = run("--fake", scene(tmp_path), "--rig", rig(tmp_path, "LHR-R", "LHR-R"),
                 "--out", str(tmp_path / "v"))
    assert_stop(result, "rig_field")


@pytest.mark.parametrize("name", ["vive.csv", "stations.csv", "vive.json"])
def test_output_exists(tmp_path, name):
    out = tmp_path / "vive"
    out.mkdir()
    (out / name).write_text("keep me")
    assert_stop(run("--fake", scene(tmp_path), "--out", str(out), "--seconds", "0.5"), "exists")
    assert (out / name).read_text() == "keep me"
    assert sorted(p.name for p in out.iterdir()) == [name]
    again = run("--fake", scene(tmp_path), "--out", str(out), "--seconds", "0.5", "--force")
    assert again.returncode == 0, again.stderr
    read_log(out)


def test_folder_without_a_log_is_used(tmp_path):
    """Only a log blocks: a note or an empty folder does not (SPEC 4.0)."""
    out = tmp_path / "vive"
    out.mkdir()
    (out / "note.txt").write_text("right hand")
    result = run("--fake", scene(tmp_path), "--out", str(out), "--seconds", "0.5")
    assert result.returncode == 0, result.stderr


def test_out_is_a_file(tmp_path):
    path = tmp_path / "file"
    path.write_text("x")
    assert_stop(run("--fake", scene(tmp_path), "--out", str(path)), "exists")


# ---------------------------------------------------------------- beginner problems

@pytest.mark.parametrize("devices,code", [
    ([station()], "no_tracker"), ([], "no_tracker"),
    ([tracker("LHR-R", valid=False)], "no_station"),
    ([tracker("LHR-R", result=201), tracker("LHR-L", valid=False)], "no_station")])
def test_nothing_to_record(tmp_path, devices, code):
    out = tmp_path / "vive"
    assert_stop(run("--fake", scene(tmp_path, devices), "--out", str(out)), code)
    assert not out.exists()


@pytest.mark.parametrize("error,code,words", [
    ("InitError_Init_NoServerForBackgroundApp", "no_steamvr", "SteamVR is not running"),
    ("InitError_Init_HmdNotFound", "no_steamvr", "requireHmd"),
    ("InitError_Init_PathRegistryNotFound", "no_steamvr", "not found"),
    ("InitError_Init_Retry", "no_steamvr", "InitError_Init_Retry")])
def test_steamvr_start_errors(tmp_path, error, code, words):
    result = run("--fake", scene(tmp_path, init_error=error), "--out", str(tmp_path / "vive"))
    assert_stop(result, code)
    assert words in result.stderr
    assert not (tmp_path / "vive").exists()


def without_openvr(tmp_path):
    """An environment in which `import openvr` fails."""
    block = tmp_path / "block"
    block.mkdir()
    (block / "openvr.py").write_text("raise ImportError('No module named openvr')\n")
    return {**os.environ, "PYTHONPATH": str(block)}


def test_without_openvr(tmp_path):
    env = without_openvr(tmp_path)
    helped = run("--help", env=env)
    assert helped.returncode == 0 and "Example:" in helped.stdout
    fake = run("--fake", scene(tmp_path), "--out", str(tmp_path / "v"), "--seconds", "0.5", env=env)
    assert fake.returncode == 0, fake.stderr
    real = run("--out", str(tmp_path / "w"), env=env)
    assert_stop(real, "openvr_missing")
    assert "pip install openvr==2.12.1401" in real.stderr
    assert_stop(run("--list", env=env), "openvr_missing")


def test_only_standard_library_and_openvr():
    """The file is copied alone to the Vive PC."""
    import ast
    tree = ast.parse(Path(SCRIPT).read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            names.add(node.module.split(".")[0])
    assert names - set(sys.stdlib_module_names) == {"openvr"}


def test_late_and_lost_tracker(tmp_path):
    devices = [tracker("LHR-R", appear_s=0.0, gone_s=1.0), tracker("LHR-L", 0.3, appear_s=0.6),
               station()]
    out = tmp_path / "v"
    result = run("--fake", scene(tmp_path, devices), "--out", str(out), "--seconds", "2.4")
    assert result.returncode == 0, result.stderr
    rows, _, info = read_log(out)
    number = {d["serial"]: d["dev"] for d in info["devices"]}  # the station came before LHR-L
    right = [r for r in rows if r["dev"] == number["LHR-R"]]
    left = [r for r in rows if r["dev"] == number["LHR-L"]]
    assert right[0]["connected"] == 1 and right[-1]["connected"] == 0 and right[-1]["valid"] == 0
    assert 0 < len(left) < len(right) and left[-1]["valid"] == 1
    assert [d["serial"] for d in info["devices"] if d["class"] == "tracker"] == ["LHR-R", "LHR-L"]
    share = result.stdout.split("valid: ")[1]
    assert "LHR-R 100.0%" not in share and "LHR-L 100.0%" not in share  # over all polls


def test_reconnect_keeps_the_dev_number():
    """A serial that comes back in another slot keeps its number; a new one gets a new number."""
    api = make_api([])
    devices, poses = log_vive.Devices(api, {}), api.new_poses()

    def poll(*present):
        api.vr.devices = list(present)
        api.vr.getDeviceToAbsoluteTrackingPose(2, 0.0, poses)
        devices.update(poses)

    poll(tracker("A"), station("S"))
    poll(tracker("B"), station("S"))       # B sits in the slot A had, without a gap
    devices.read_again()                   # the recorder does this once a second
    poll(tracker("B"), station("S"))
    assert [d["serial"] for d in devices.list] == ["A", "S", "B"]
    assert devices.pose_of(0, poses) is None and devices.pose_of(2, poses) is poses[0]
    poll({**tracker("B"), "gone_s": 0}, station("S"), tracker("A"))
    poll(tracker("B"), station("S"), tracker("A"))
    seen = {d["serial"]: d["dev"] for d in devices.list}
    assert seen == {"A": 0, "S": 1, "B": 2} and len(seen) == len(devices.list)
    assert devices.pose_of(0, poses) is poses[2]


def make_api(devices):
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        return log_vive.fake_api(scene(Path(folder), devices))


def test_bad_pose_is_written_but_not_valid(tmp_path):
    devices = [tracker("LHR-R", valid=False), tracker("LHR-L", result=201), station()]
    out = tmp_path / "v"
    assert log_vive.main(["--fake", scene(tmp_path, devices), "--out", str(out),
                          "--seconds", "0.5"]) == 0
    rows = read_log(out)[0]
    assert rows and all(r["connected"] == 1 and r["valid"] == 0 for r in rows)
    assert {r["result"] for r in rows} == {200, 201}


def test_stations_moved_in_line_and_summary(tmp_path):
    result = run("--fake", scene(tmp_path, chaperone=[[0.5, 101], [1.5, 1]]), "--out",
                 str(tmp_path / "v"), "--seconds", "2.5")
    assert "| stations moved" in result.stderr
    assert result.stdout.strip().endswith("stations moved: yes")  # it went back, still reported
    assert [c["state"] for c in read_log(tmp_path / "v")[2]["chaperone"]] == [1, 101, 1]


def test_no_universe_id(tmp_path):
    path = scene(tmp_path)
    data = json.loads(Path(path).read_text())
    del data["universe_id"]
    Path(path).write_text(json.dumps(data))
    result = run("--fake", path, "--out", str(tmp_path / "v"), "--seconds", "0.5")
    assert result.returncode == 0 and "no universe ID" in result.stderr
    assert read_log(tmp_path / "v")[2]["universe_id"] is None


def test_list(tmp_path):
    result = run("--fake", scene(tmp_path), "--list", "--rig", rig(tmp_path, "LHR-R", None))
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0].split() == ["serial", "class", "model", "valid", "now", "in", "rig.json"]
    assert any(l.startswith("LHR-R") and "yes" in l and "right.tracker_serial" in l for l in lines)
    assert any(l.startswith("LHR-L") and "not filled in yet" in l for l in lines)
    assert any(l.startswith("LHB-1") and "station" in l for l in lines)
    for serial in ("LHR-R", "LHR-L"):
        assert result.stdout.count(f'"tracker_serial":"{serial}"') == 4
        for role in log_vive.ROLES:
            assert f'in "{role}":' in result.stdout


# ---------------------------------------------------------------- against the openvr package

def test_constants_match_the_package():
    openvr = pytest.importorskip("openvr")
    for name, value in vars(log_vive.FakeConstants).items():
        if not name.startswith("_"):
            assert getattr(openvr, name) == value, name


def test_every_openvr_name_exists():
    openvr = pytest.importorskip("openvr")
    for name in ("init", "shutdown", "VRChaperone", "TrackedDevicePose_t", "VREvent_t",
                 "OpenVRError", "VRApplication_Background"):
        assert hasattr(openvr, name), name
    assert issubclass(openvr.error_code.TrackedPropertyError, Exception)
    for name in ("InitError_Init_NoServerForBackgroundApp", "InitError_Init_HmdNotFound",
                 "InitError_Init_InstallationNotFound", "InitError_Init_PathRegistryNotFound"):
        assert hasattr(openvr.error_code, name), name
    for name in ("getDeviceToAbsoluteTrackingPose", "getTrackedDeviceClass", "pollNextEvent",
                 "getStringTrackedDeviceProperty", "getUint64TrackedDeviceProperty",
                 "getTrackedDeviceActivityLevel", "acknowledgeQuit_Exiting", "getRuntimeVersion",
                 "getRawZeroPoseToStandingAbsoluteTrackingPose"):
        assert hasattr(openvr.IVRSystem, name), name
    assert hasattr(openvr.IVRChaperone, "getCalibrationState")


def test_recording_with_the_real_ctypes_structures(tmp_path, monkeypatch):
    """The fake device calls fill openvr's own pose and event structures."""
    openvr = pytest.importorskip("openvr")

    class CtypesSystem(log_vive.FakeSystem):
        def getDeviceToAbsoluteTrackingPose(self, origin, predicted_s, poses):
            plain = self.plain_new()
            super().getDeviceToAbsoluteTrackingPose(origin, predicted_s, plain)
            for src, dst in zip(plain, poses):
                for name in ("bDeviceIsConnected", "bPoseIsValid", "eTrackingResult"):
                    setattr(dst, name, getattr(src, name))
                for r in range(3):
                    dst.vVelocity.v[r] = src.vVelocity.v[r]
                    for c in range(4):
                        dst.mDeviceToAbsoluteTracking.m[r][c] = src.mDeviceToAbsoluteTracking.m[r][c]

    real = log_vive.fake_api

    def api_with_real_structures(path):
        api = real(path)
        api.vr.__class__ = CtypesSystem
        api.vr.plain_new = api.new_poses
        api.new_poses = lambda: (openvr.TrackedDevicePose_t * openvr.k_unMaxTrackedDeviceCount)()
        api.new_event = openvr.VREvent_t
        return api

    monkeypatch.setattr(log_vive, "fake_api", api_with_real_structures)
    out = tmp_path / "v"
    assert log_vive.main(["--fake", scene(tmp_path, quit_s=0.7), "--out", str(out)]) == 0
    rows, station_rows, info = read_log(out)
    assert info["ended"] == "steamvr_quit" and station_rows
    assert rows[0]["valid"] == 1 and rows[0]["m13"] == 1.0 and abs(rows[0]["m03"] - 0.1) < 2e-4


def test_real_openvr_without_steamvr(tmp_path):
    """The real package on a PC without SteamVR ends with a clear message."""
    pytest.importorskip("openvr")
    env = {**os.environ, "HOME": str(tmp_path), "XDG_CONFIG_HOME": str(tmp_path / "config")}
    env.pop("VR_OVERRIDE", None)
    result = run("--out", str(tmp_path / "takes" / "x" / "vive"), env=env)
    assert_stop(result, "no_steamvr")
    assert not (tmp_path / "takes" / "x" / "vive").exists()


# ---------------------------------------------------------------- stations not listed

NO_STATION = "SteamVR lists no base station"


def test_no_station_listed_but_valid_records(tmp_path):
    out = tmp_path / "v"
    result = run("--fake", scene(tmp_path, [tracker("LHR-R"), tracker("LHR-L", valid=False)]),
                 "--rig", rig(tmp_path), "--out", str(out), "--seconds", "2.5")
    assert result.returncode == 0, result.stderr
    assert result.stderr.count(NO_STATION) == 2  # at the start and at the end
    assert result.stderr.index(NO_STATION) < result.stderr.index("Recording.")
    assert result.stderr.rindex(NO_STATION) > result.stderr.index("Stopped:")
    rows, station_rows, info = read_log(out)
    assert rows and not station_rows and info["stations_listed"] is False
    vive_io = pytest.importorskip("vb.vive_io")

    class Rig:
        serials = {"right": "LHR-R", "left": "LHR-L", "head": None, "reference": None}

    assert vive_io.load_vive(out, Rig()).stations == {}


def test_station_shows_up_later(tmp_path):
    out = tmp_path / "v"
    result = run("--fake", scene(tmp_path, [tracker("LHR-R"), station(appear_s=1.0)]),
                 "--out", str(out), "--seconds", "2.5")
    assert result.returncode == 0, result.stderr
    assert result.stderr.count(NO_STATION) == 1  # only at the start
    _, station_rows, info = read_log(out)
    assert station_rows and info["stations_listed"] is True


def test_stations_listed_true(good):
    result, _, (_, _, info) = good
    assert info["stations_listed"] is True and NO_STATION not in result.stderr


def test_list_without_station(tmp_path):
    ok = run("--fake", scene(tmp_path, [tracker("LHR-R")]), "--list")
    assert ok.returncode == 0, ok.stderr
    assert NO_STATION in ok.stderr and '"tracker_serial":"LHR-R"' in ok.stdout
    bad = run("--fake", scene(tmp_path, [tracker("LHR-R", valid=False)]), "--list")
    assert_stop(bad, "no_station")
    assert "LHR-R" in bad.stdout  # the table comes first


# ---------------------------------------------------------------- every tracker lost

LOST = "NO TRACKER HAS BEEN VALID"


def record_lost(tmp_path, spans, other=None):
    devices = [tracker("A", invalid_s=spans), tracker("B", invalid_s=spans if other is None else other),
               station()]
    out = tmp_path / "v"
    result = run("--fake", scene(tmp_path, devices, lost_warn_s=0.5), "--out", str(out),
                 "--seconds", "3")
    assert result.returncode == 0, result.stderr
    assert read_log(out)[2]["ended"] == "seconds"  # it kept recording
    return result


def test_lost_warns_once(tmp_path):
    result = record_lost(tmp_path, [[0.8, 99]])
    assert result.stderr.count(LOST) == 1


def test_lost_twice_warns_twice(tmp_path):
    assert record_lost(tmp_path, [[0.6, 1.4], [1.8, 2.6]]).stderr.count(LOST) == 2


@pytest.mark.parametrize("spans,other", [
    ([[1.0, 1.3]], None),      # shorter than the limit
    ([[0.8, 99]], []),         # one tracker stays valid
    ([[0.0, 99]], None)])      # never valid: nothing was lost
def test_no_lost_warning(tmp_path, spans, other):
    assert LOST not in record_lost(tmp_path, spans, other).stderr


def test_lost_limit_is_10_s(tmp_path):
    assert log_vive.LOST_WARN_S == 10.0
    assert make_api([]).lost_warn_s == 10.0
