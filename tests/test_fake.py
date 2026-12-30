"""Tests of the generator of made-up takes, tests/fake.py. Imports nothing from vb/."""
from __future__ import annotations

import ast
import csv
import json
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake  # noqa: E402

LOCAL = Path(__file__).resolve().parent / "local_recordings.json"      # not in the repository


def real_session(key):
    """a decrypted real session named in tests/local_recordings.json, else the test is skipped"""
    paths = json.loads(LOCAL.read_text()) if LOCAL.exists() else {}
    if key not in paths or not Path(paths[key]).exists():
        pytest.skip(f"no real recording: put its folder into {LOCAL.name} under '{key}'")
    return Path(paths[key])


def table(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def truth_of(take):
    return json.loads(Path(take["truth"]).read_text())


def vive_poses(take, role):
    """t_pc_us, T_W_X (z-up), valid: read back from the files the way SPEC 3.5 and 4.2 say"""
    info = json.loads((take["take"] / "vive/vive.json").read_text())
    dev = [d["dev"] for d in info["devices"] if d["serial"] == fake.SERIALS[role]][0]
    a = np.loadtxt(take["take"] / "vive/vive.csv", delimiter=",", skiprows=1)
    a = a[a[:, 3] == dev]
    M = np.tile(np.eye(4), (len(a), 1, 1))
    M[:, :3, :] = a[:, 8:20].reshape(-1, 3, 4)
    return a[:, 1] / 1000, fake.make(fake.YUP_TO_ZUP) @ M, a[:, 5] > 0


def cube_poses(take, hand):
    rows = [r for r in table(take["take"] / "cube.csv") if r["hand"] == hand]
    T = np.tile(np.eye(4), (len(rows), 1, 1))
    have = np.array([r["x"] != "" for r in rows])
    for i in np.flatnonzero(have):
        r = rows[i]
        T[i, :3, :3] = Rot.from_quat([float(r[k]) for k in ("qx", "qy", "qz", "qw")]).as_matrix()
        T[i, :3, 3] = [float(r[k]) for k in "xyz"]
    t = np.array([float(r["t_us"]) if r["t_us"] else np.nan for r in rows])
    return t, T, have, rows


def hold_pictures(take, t_us):
    """for each hold of the truth: the picture numbers well inside it"""
    tr = truth_of(take)
    tau = (t_us - tr["clock"]["t0_ego_us"]) / 1e6
    return [np.flatnonzero((tau > s["t0"] + 0.05) & (tau < s["t1"] - 0.05))
            for s in tr["segments"] if s["label"] == "hold"]


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return tmp_path_factory.mktemp("fake")


@pytest.fixture(scope="module")
def clean(root):
    """noise-free takes, stand and head, both hands"""
    return {stage: fake.build(root / "clean" / stage, "poses30", stage=stage, hands=("right", "left"),
                              seed=3, noise=0.0, name="t") for stage in ("stand", "head")}


# ------------------------------------------------------------------ same files as the real ones
def test_imports_nothing_from_vb():
    for f in ("fake.py", "test_fake.py"):
        for node in ast.walk(ast.parse((Path(__file__).parent / f).read_text())):
            names = [a.name for a in node.names] if isinstance(node, (ast.Import, ast.ImportFrom)) else []
            if isinstance(node, ast.ImportFrom):
                names.append(node.module or "")
            assert not any(n == "vb" or n.startswith("vb.") for n in names)


def test_timing_columns_as_real(clean):
    real = (real_session("timing_session") / "h265_frame_meta.csv").open().readline().strip()
    made = (clean["stand"]["session"] / "h265_frame_meta.csv").open().readline().strip()
    assert made == real == fake.TIMING_COLUMNS
    rows = table(clean["stand"]["session"] / "h265_frame_meta.csv")
    assert [r["side"] for r in rows[:2]] == ["left", "right"]
    assert rows[0]["valid_flags"] == "31" and rows[0]["frame_pts_us"] == rows[0]["exposure_start_pts_us"]


def test_calibration_and_meta_as_real(clean):
    session = real_session("calibration_v2_session")
    real = (session / "stereo_calibration.bin").read_bytes()
    made = (clean["stand"]["session"] / "stereo_calibration.bin").read_bytes()
    for blob in (real, made):
        magic, version, n = blob[:4], *struct.unpack("<II", blob[4:12])
        assert magic == b"ZXCZ" and version == 2 and len(blob) == 64 + n + 4
        assert zlib.crc32(blob[:-4]) == struct.unpack("<I", blob[-4:])[0]
    keys = lambda b: {l.split(":")[0].strip() for l in b[64:-4].decode().splitlines() if ":" in l}
    assert {"cam0", "cam1", "intrinsics", "distortion_coeffs", "resolution", "T_cam_imu", "T_cn_cnm1"} <= keys(made)
    assert keys(made) <= keys(real)
    meta_real = json.loads((session / "meta.json").read_text())
    meta = json.loads((clean["stand"]["session"] / "meta.json").read_text())
    assert set(meta) <= set(meta_real) and set(meta["video"]) <= set(meta_real["video"])


def test_take_folder_layout_and_counts(clean):
    take = clean["stand"]
    assert sorted(p.name for p in take["take"].iterdir()) == ["cube.csv", "cube.json", "vive"]
    assert sorted(p.name for p in (take["take"] / "vive").iterdir()) == ["stations.csv", "vive.csv", "vive.json"]
    assert (take["take"] / "cube.csv").open().readline().strip() == fake.CUBE_COLUMNS
    assert (take["take"] / "vive/vive.csv").open().readline().strip() == fake.VIVE_COLUMNS
    last = int(table(take["session"] / "h265_frame_meta.csv")[-1]["video_frame"])
    probe = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-show_entries",
                            "stream=nb_read_packets,width,height", "-of", "csv=p=0",
                            str(take["session"] / "video.h265")], capture_output=True, text=True, check=True)
    assert [int(x) for x in probe.stdout.strip().split(",")[:3]] == [3840, 1200, last + 1]


def test_sha256_links(root):
    r = root / "links"
    take = fake.build(r, "poses30", n_poses=4, name="a")
    stand = fake.write_stand(r, fake.Setup(0), fit=[take])
    head = fake.write_head(r, fake.Setup(0))
    cube = json.loads((take["take"] / "cube.json").read_text())
    for entry in (cube["inputs"]["video"], cube["inputs"]["timing"], cube["inputs"]["stereo"],
                  cube["inputs"]["layout"]["right"], cube["inputs"]["rig"]):
        assert fake.sha256(entry["path"]) == entry["sha256"]
    s = json.loads(stand.read_text())
    assert s["inputs"]["stereo"]["sha256"] == cube["inputs"]["stereo"]["sha256"]
    assert s["inputs"]["layout"]["right"]["sha256"] == cube["inputs"]["layout"]["right"]["sha256"]
    assert s["inputs"]["fit"][0]["sha256"] == cube["inputs"]["video"]["sha256"]
    assert json.loads(head.read_text())["stand_json"]["sha256"] == fake.sha256(stand)


# ------------------------------------------------------------------ truth closes
@pytest.mark.parametrize("stage", ["stand", "head"])
def test_truth_closes(clean, stage):
    """files of the noise-free take put back through T_W_G T_G_Q = T_W_C T_C_Q"""
    take, tr = clean[stage], truth_of(clean[stage])
    clock = tr["clock"]
    worst = 0.0
    for hand in ("right", "left"):
        t_us, T_C_Q, have, _ = cube_poses(take, hand)
        t_pc, T_W_G, _ = vive_poses(take, hand)
        if stage == "head":
            t_head, T_W_H, _ = vive_poses(take, "head")
        n = 0
        for pictures in hold_pictures(take, t_us):
            for i in pictures[::7]:
                if not have[i]:
                    continue
                at = clock["a_us"] + clock["b"] * (t_us[i] - clock["t0_ego_us"])
                k = np.argmin(np.abs(t_pc - at))
                T_W_C = (np.array(tr["T_W_C"]) if stage == "stand"
                         else T_W_H[np.argmin(np.abs(t_head - at))] @ np.array(tr["T_H_C"]))
                diff = T_W_G[k] @ np.array(tr["T_G_Q"][hand]) - T_W_C @ T_C_Q[i]
                worst = max(worst, np.abs(diff).max())
                n += 1
        assert n > 100
    assert worst < 1e-6, worst


def test_offsets_are_as_planned(clean):
    tr, setup = truth_of(clean["stand"]), fake.Setup(0)
    assert tr["clock"]["offset_s"] == pytest.approx(5000, abs=1e-6)
    assert (tr["clock"]["b"] - 1) * 1e6 == pytest.approx(50, abs=1e-6)
    for hand in ("right", "left"):
        d = fake.inv(setup.T_G_Q_cad[hand]) @ np.array(tr["T_G_Q"][hand])
        assert 0 < np.linalg.norm(d[:3, 3]) <= 2e-3 and 0 < Rot.from_matrix(d[:3, :3]).magnitude() <= np.radians(1.5)
        for i, T in setup.T_Q_M[hand].items():
            d = fake.inv(setup.T_Q_M_cad[hand][i]) @ T
            assert np.linalg.norm(d[:3, 3]) <= 0.5e-3 and abs(d[2, 3]) < 1e-12
            assert Rot.from_matrix(d[:3, :3]).magnitude() <= np.radians(0.7) and d[2, 2] == pytest.approx(1)


def test_cad_frames_agree():
    """T_B_Q @ T_Q_G from the marker cube must be the tracker pose in the base that the CAD file gives"""
    cad = json.loads(fake.VIVE_CAD_FILE.read_text())["V11"]
    setup = fake.Setup(0)
    for hand in ("right", "left"):
        want = fake.from_mm(cad[hand + "_gripper"]["tracker_in_base"])
        assert np.abs(setup.T_B_Q @ fake.inv(setup.T_G_Q_cad[hand]) - want).max() < 1e-4


# ------------------------------------------------------------------ the noise
@pytest.mark.parametrize("stations", [2, 4])
def test_noise_size_and_no_averaging(root, stations):
    kw = dict(hands=("right", "left"), seed=11, stations=stations, name="t", reference=False)
    a = fake.build(root / f"noisy{stations}", "poses30", **kw)
    b = fake.build(root / f"exact{stations}", "poses30", noise=0.0, **kw)
    t_us = cube_poses(b, "right")[0]
    clock = truth_of(b)["clock"]
    means, shake, drift = [], [], []
    for hand in ("right", "left"):
        t_pc, T, _ = vive_poses(a, hand)
        _, T0, _ = vive_poses(b, hand)
        E = fake.inv(T0) @ T                                    # error in the tracker frame
        err = np.hstack([E[:, :3, 3], Rot.from_matrix(E[:, :3, :3]).as_rotvec()])
        for p in hold_pictures(b, t_us):
            lo, hi = (clock["a_us"] + clock["b"] * (t_us[i] - clock["t0_ego_us"]) for i in (p[0], p[-1]))
            e = err[(t_pc >= lo) & (t_pc <= hi)]
            assert len(e) > 400                                 # 2 s at 250/s, less the margins
            means.append(e.mean(0))
            shake.append(np.diff(e, axis=0) / np.sqrt(2))
            drift.append(e[: len(e) // 2].mean(0) - e[len(e) // 2 :].mean(0))
    means, shake, drift = np.array(means), np.vstack(shake), np.array(drift)
    pos, ang = fake.STILL_ERROR[stations]
    want_still = np.array([pos] * 3 + [np.radians(ang)] * 3)
    want_shake = np.array([fake.SHAKE[0]] * 3 + [np.radians(fake.SHAKE[1])] * 3)
    still = np.sqrt((means**2).mean(0))
    print("still/SPEC per axis", np.round(still / want_still, 2), "shake/SPEC", np.round(shake.std(0) / want_shake, 3))
    assert np.all(np.abs(still / want_still - 1) < 0.3)         # 60 holds per axis: about 9 % scatter
    assert abs(np.mean((still / want_still) ** 2) ** 0.5 - 1) < 0.15
    assert np.all(np.abs(shake.std(0) / want_shake - 1) < 0.05)
    # averaging 2 s removes the shaking only: the two halves of a hold have the same error
    assert np.all(np.sqrt((drift**2).mean(0)) < 0.2 * want_shake)


def test_cube_noise_is_of_the_size_of_0_2_px(root, clean):
    a = fake.build(root / "cubenoise", "poses30", hands=("right", "left"), seed=3, name="t")
    _, T, have, rows = cube_poses(a, "right")
    _, T0, have0, _ = cube_poses(clean["stand"], "right")
    ok = have & have0 & np.array([r["status"] == "ok" for r in rows])
    d = np.linalg.norm(T[ok, :3, 3] - T0[ok, :3, 3], axis=1) * 1000
    rms = np.array([float(r["rms_px"]) for r, k in zip(rows, ok) if k])
    print("cube position error mm: median %.3f, 95 %% %.3f; rms_px median %.3f" % (
        np.median(d), np.percentile(d, 95), np.median(rms)))
    assert 0.02 < np.median(d) < 2.0 and 0.14 < np.median(rms) < 0.24


def test_same_seed_same_bytes(root):
    a, b = (fake.build(root / f"same{k}", "poses30", n_poses=4, seed=5, name="t") for k in (1, 2))
    for f in ("take/cube.csv", "take/vive/vive.csv", "take/vive/stations.csv", "take/vive/vive.json",
              "session/h265_frame_meta.csv", "session/video.h265", "session/stereo_calibration.bin"):
        key, _, rest = f.partition("/")
        assert (a[key] / rest).read_bytes() == (b[key] / rest).read_bytes(), f
    c = fake.build(root / "same3", "poses30", n_poses=4, seed=6, name="t")
    assert (a["take"] / "cube.csv").read_bytes() != (c["take"] / "cube.csv").read_bytes()


def test_poses_take_is_fast(root):
    start = time.time()
    fake.build(root / "speed", "poses30", hands=("right", "left"), stage="head", seed=2)
    took = time.time() - start
    print(f"poses30, both hands, head: {took:.1f} s")
    assert took < 10


def test_the_remaining_kinds_build(root):
    # the other kinds are built by the fault tests below; the board has its own video test
    for kind in ("test20", "home", "layout", "clip"):
        secs = {"still": 6.0, "bar": 10.0, "layout": 16.0, "clip": 4.0, "task": 45.0, "home": 45.0}.get(kind)
        take = fake.build(root / "kinds", kind, seconds=secs, n_poses=4)
        assert (take["take"] / "vive/vive.csv").stat().st_size > 1000


# ------------------------------------------------------------------ the planted faults
_made = {}


def quick(root, fault, kind="poses30", **kw):
    """a small take with one fault; the same request gives the same take back"""
    kw.setdefault("n_poses", 6)
    kw.setdefault("name", "f")
    key = (str(root), fault, kind, tuple(sorted(kw.items())))
    if key not in _made:
        where = root / "faults" / fault / f"{kind}-{len(_made)}"
        _made[key] = fake.build(where, kind, faults=fault, **kw)
    return _made[key]


def timing(take):
    return table(take["session"] / "h265_frame_meta.csv")


def left_pts(take):
    return np.array([int(r["frame_pts_us"]) for r in timing(take) if r["side"] == "left"])


def segments(take, label):
    return [s for s in truth_of(take)["segments"] if s["label"] == label]


def test_fault_encrypted(root):
    take = quick(root, "encrypted")
    assert not (take["session"] / "video.h265").exists() and (take["session"] / "video.h265.srx").exists()


def test_fault_gap_start(root):
    take = quick(root, "gap_start", "task", seconds=40.0)
    rows = timing(take)
    bad = [r for r in rows if r["valid_flags"] == "3"]
    eyes = int(bad[0]["frame_pts_us"]) - int(bad[1]["frame_pts_us"])
    assert len(bad) == 2 * 171 and 7900 < eyes < 13100
    pts = left_pts(take)
    assert np.diff(pts[171 - 1 : 171 + 1])[0] > 3.2e6 - 20_000
    burst = segments(take, "burst")[0]
    assert burst["t0"] < 5.7 and burst["t1"] < 8.9 + 1.0


def test_fault_gap_middle(root):
    take = quick(root, "gap_middle")
    tr = truth_of(take)
    off = np.array([(w - t) for w, t in zip(tr["pictures"]["t_written_us"], tr["pictures"]["t_true_us"])
                    if w is not None])
    bursts = tr["bursts"]
    d = np.diff(left_pts(take))
    assert (d > 0.9e6).sum() == 1
    k = int(np.argmax(d))
    assert int(left_pts(take)[k + 1] - left_pts(take)[0]) / 1e6 > bursts[1]["tau1"]
    a, b = tr["pictures"]["main_stretch"]
    assert (a == k + 1 or b == k + 1)
    # inside the main stretch the written times are all right, or all one picture off
    assert np.abs(off).max() < 1.0 or np.allclose(off, 1e6 / 30, atol=1.0)
    lost = [i for i in (0, 2) if not any(w is not None and bursts[i]["t_ego_us"][0] <= w <= bursts[i]["t_ego_us"][1]
                                          for w in tr["pictures"]["t_written_us"])]
    assert len(lost) == 1


def test_fault_double_row_and_fewer_pictures(root):
    take = quick(root, "double_row")
    rows = timing(take)
    assert sum(r["video_frame"] == "31" for r in rows) == 4
    assert len({r["frame_id"] for r in rows if r["video_frame"] == "31"}) == 2
    take = quick(root, "fewer_pictures")
    n = int(timing(take)[-1]["video_frame"]) + 1
    out = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-show_entries", "stream=nb_read_packets",
                          "-of", "csv=p=0", str(take["session"] / "video.h265")], capture_output=True, text=True)
    assert int(out.stdout.strip().strip(",")) == n - 3


def test_fault_calibration_files(root):
    blob = (quick(root, "crc")["session"] / "stereo_calibration.bin").read_bytes()
    assert zlib.crc32(blob[:-4]) != struct.unpack("<I", blob[-4:])[0]
    blob = (quick(root, "version")["session"] / "stereo_calibration.bin").read_bytes()
    assert struct.unpack("<I", blob[4:8])[0] == 7 and zlib.crc32(blob[:-4]) == struct.unpack("<I", blob[-4:])[0]
    take = quick(root, "other_camera")
    assert json.loads(take["stereo"].read_text())["serial"] != fake.CAMERA_SERIAL


def test_fault_video_size(root):
    take = quick(root, "video_size")
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height", "-of", "csv=p=0",
                          str(take["session"] / "video.h265")], capture_output=True, text=True)
    assert out.stdout.strip().strip(",") == "2560,800"


def cube_json(take):
    return json.loads((take["take"] / "cube.json").read_text())


def test_fault_cube_json(root):
    base = quick(root, "no_end_home")
    good = cube_json(base)["inputs"]
    assert good["stereo"]["source"] == "own5"
    assert cube_json(quick(root, "factory"))["inputs"]["stereo"]["source"] == "factory"
    other = cube_json(quick(root, "mixed_stereo"))["inputs"]["stereo"]
    assert other["sha256"] != good["stereo"]["sha256"] and fake.sha256(other["path"]) == other["sha256"]
    assert cube_json(quick(root, "cad_layout"))["inputs"]["layout"]["right"] == "cad"
    assert cube_json(quick(root, "no_board"))["board"] is None
    assert cube_json(base)["board"]["start"]["T_C_Board"]


def test_fault_rig(root):
    rig = lambda f: json.loads(quick(root, f)["rig"].read_text())
    assert rig("serial_null")["right"]["tracker_serial"] is None
    assert rig("serials_swapped")["right"]["tracker_serial"] == fake.SERIALS["left"]
    assert rig("unmeasured")["right"]["markers"]["21"]["measured"] is False
    assert rig("head_serial_late")["head"]["tracker_serial"] is None


def test_fault_reused(root):
    a = quick(root, "no_end_home", name="a")
    b = fake.build(a["root"], "poses30", faults="reused", reuse_of=a, name="b")
    assert fake.sha256(b["take"] / "cube.csv") == fake.sha256(a["take"] / "cube.csv")
    assert b["session"] == a["session"]


def speed(take, role="right", window=0.033):
    """turning speed of the Vive pose, deg/s, and camera time of each value"""
    tr = truth_of(take)
    t_pc, T, _ = vive_poses(take, role)
    n = int(round(window * 250))
    R = Rot.from_matrix(T[:, :3, :3])
    w = np.degrees((R[:-n].inv() * R[n:]).magnitude()) / ((t_pc[n:] - t_pc[:-n]) / 1e6)
    mid = 0.5 * (t_pc[n:] + t_pc[:-n])
    return (mid - tr["clock"]["a_us"]) / tr["clock"]["b"] / 1e6, w


def peaks_in(take, seg):
    from scipy.signal import find_peaks

    tau, w = speed(take)
    m = (tau >= seg["t0"] - 0.05) & (tau <= seg["t1"] + 0.05)
    idx, _ = find_peaks(w[m], height=100, prominence=50)
    return tau[m][idx], w[m][idx]


def test_bursts_and_their_faults(root):
    base = quick(root, "no_end_home")
    bursts = segments(base, "burst")
    assert len(bursts) == 3
    for s in bursts:
        at, _ = peaks_in(base, s)
        assert len(at) >= 8 and np.all((np.diff(at) > 0.15) & (np.diff(at) < 0.40))
    assert len(segments(quick(root, "no_middle_burst"), "burst")) == 2
    d = [s["t1"] - s["t0"] for s in segments(quick(root, "equal_bursts"), "burst")]
    assert np.ptp(d) < 1e-9


def lag(take, seg):
    """delay of the Vive log against the truth inside one burst, from the turning speed, s"""
    exact = quick(take["root"].parents[2], "no_end_home", noise=0.0)
    ta, a = speed(exact)
    tb, b = speed(take)
    grid = np.arange(seg["t0"], seg["t1"], 0.001)
    shifts = np.arange(-0.04, 0.04, 0.0005)
    return shifts[np.argmax([np.corrcoef(np.interp(grid, ta, a), np.interp(grid + s, tb, b))[0, 1] for s in shifts])]


def test_fault_delays(root):
    for fault, want in (("delay_15ms", (0.015, 0.015, 0.015)), ("delay_jump", (0.0, 0.010, 0.010))):
        take = quick(root, fault)
        tr = truth_of(take)
        assert tr["delay_s_at_bursts"] == pytest.approx(want)
        for s, w in zip(segments(take, "burst"), want):
            assert lag(take, s) == pytest.approx(w, abs=0.002)
    line = truth_of(quick(root, "delay_jump"))["line_through_start_end"]
    assert (line["b"] - 1) * 1e6 > 100            # 10 ms more at the end than at the start


def test_fault_delay_speed(root):
    """SPEC 6: a delay that grows with speed. Measured from the files: Vive now = Vive without fault, d ago"""
    late, exact = (quick(root, f, "task", seconds=60.0, noise=0.0, name=n)
                   for f, n in (("delay_speed", "f"), ("no_end_home", "g")))
    t0, T0, _ = vive_poses(exact, "right")
    t1, T1, _ = vive_poses(late, "right")
    p0 = np.column_stack([np.interp(t1, t0, T0[:, k, 3]) for k in range(3)])
    v = np.gradient(p0, axis=0) / np.gradient(t1)[:, None] * 1e6                    # m/s
    lag = ((p0 - T1[:, :3, 3]) * v).sum(1) / np.maximum((v * v).sum(1), 1e-12)     # s
    tr = truth_of(late)
    tau = (t1 - tr["clock"]["a_us"]) / tr["clock"]["b"] / 1e6
    # the cube's own speed, from the truth of the pictures (the fault is written in terms of it)
    at = (np.array(tr["pictures"]["t_true_us"]) - tr["clock"]["t0_ego_us"]) / 1e6
    cube = np.array(tr["pictures"]["T_C_Q"]["right"])[:, :3, 3]
    speed = np.interp(tau, at, np.linalg.norm(np.gradient(cube, at, axis=0), axis=1))
    task = np.zeros(len(tau), bool)
    for s in segments(late, "task"):
        task |= (tau > s["t0"] + 1) & (tau < s["t1"] - 1)
    bins = [task & (speed >= lo) & (speed < hi) for lo, hi in ((0.02, 0.06), (0.08, 0.12), (0.16, 0.30))]
    got = [(np.median(speed[b]), np.median(lag[b])) for b in bins]
    print("speed m/s -> delay ms:", [(round(float(a), 3), round(1000 * float(b), 1)) for a, b in got])
    assert all(b.sum() > 50 for b in bins), [int(b.sum()) for b in bins]
    assert got[0][1] < got[1][1] < got[2][1]
    for v_mid, d in got:
        assert d == pytest.approx(min(0.040 * v_mid, 0.030), abs=0.0012)


def test_fault_drift(root):
    take = quick(root, "drift_150", "task")
    tr = truth_of(take)
    assert (tr["clock"]["b"] - 1) * 1e6 == pytest.approx(150, abs=1e-6)
    assert max(s["t1"] for s in tr["segments"]) >= 300


def test_fault_vive_start_and_other_take(root):
    take = quick(root, "vive_late")
    tr = truth_of(take)
    t_pc = vive_poses(take, "right")[0]
    first_tau = (t_pc[0] - tr["clock"]["a_us"]) / tr["clock"]["b"] / 1e6
    assert first_tau == pytest.approx(10.0, abs=0.01)
    other, base = quick(root, "vive_other_take"), quick(root, "no_end_home")
    Ta, Tb = vive_poses(other, "right")[1], vive_poses(base, "right")[1]
    n = min(len(Ta), len(Tb))
    assert np.abs(Ta[:n, :3, 3] - Tb[:n, :3, 3]).max() > 0.05


def test_fault_log_vive_scene(root):
    """log_vive.py must stop on the scenes with the code of SPEC section 6"""
    logger = fake.PROJECT / "log_vive.py"
    if not logger.exists():
        pytest.skip("log_vive.py is not there yet")
    d = root / "scene"
    rig = fake.dump(d / "rig.json", fake.rig_dict(fake.Setup(0)))
    for fault, code in (("polls_150", "polls"), ("clock_coarse", "clock")):
        scene = fake.replay_scene(d / f"{fault}.json", fault)
        p = subprocess.run([sys.executable, "-B", str(logger), "--out", str(d / fault), "--rig", str(rig),
                            "--fake", str(scene), "--seconds", "3"], capture_output=True, text=True)
        assert p.returncode == 2 and f"STOP [{code}]" in p.stderr + p.stdout, p.stderr[-500:]


def test_fault_vive_gaps(root):
    take = quick(root, "vive_gaps", "task", seconds=60.0)
    ev = truth_of(take)["events"]
    t_pc, T, ok = vive_poses(take, "right")
    assert 0.19e6 < np.diff(t_pc).max() < 0.22e6
    assert 0.35 * 250 < (~ok).sum() < 0.45 * 250
    same = np.all(T[1:] == T[:-1], axis=(1, 2))
    assert 48 <= same.sum() <= 50 and ev["frozen_role"] == "right"


def stations(take):
    a = np.loadtxt(take["take"] / "vive/stations.csv", delimiter=",", skiprows=1)
    a = a[a[:, 3] == a[:, 3].min()]
    return a[:, [11, 15, 19]]


def test_fault_stations_world(root):
    base = stations(quick(root, "no_end_home"))
    moved = stations(quick(root, "station_moved"))
    assert np.linalg.norm(moved.mean(0) - base.mean(0)) == pytest.approx(0.005, abs=2e-4)
    pushed = stations(quick(root, "station_pushed"))
    assert np.linalg.norm(pushed[-1] - pushed[0]) == pytest.approx(0.020, abs=3e-4)
    other = quick(root, "other_world", stage="head")
    info = json.loads((other["take"] / "vive/vive.json").read_text())
    assert info["universe_id"] != fake.Setup(0).universe_id
    assert np.linalg.norm(stations(other).mean(0) - base.mean(0)) > 0.1


def test_fault_camera_board_reference(root):
    a, b = truth_of(quick(root, "no_end_home")), truth_of(quick(root, "camera_moved"))
    for key in ("T_W_C", "T_C_Board"):
        d = np.linalg.norm(np.array(a[key])[:3, 3] - np.array(b[key])[:3, 3])
        assert d == pytest.approx(0.005, abs=1e-4)
    take = quick(root, "reference_shift")
    t_pc, T, _ = vive_poses(take, "reference")
    d = np.linalg.norm(T[-2000:, :3, 3].mean(0) - T[:1000, :3, 3].mean(0))
    assert d == pytest.approx(0.005, abs=3e-4)


def test_fault_tracker_turned_and_noise(root):
    setup = fake.Setup(0)
    d = np.array(truth_of(quick(root, "tracker_90"))["T_G_Q"]["right"]) @ fake.inv(setup.T_G_Q["right"])
    assert np.degrees(Rot.from_matrix(d[:3, :3]).magnitude()) == pytest.approx(90)
    spread = {}
    for fault in ("noise_4x", "no_end_home"):
        take = quick(root, fault, "still", seconds=10.0, stations=2)
        T = vive_poses(take, "right")[1]
        spread[fault] = np.diff(T[:, :3, 3], axis=0).std()
    assert spread["noise_4x"] / spread["no_end_home"] == pytest.approx(4, rel=0.05)


def holds_of(take):
    """mean cube pose of each hold"""
    t_us, T, have, _ = cube_poses(take, "right")
    out = []
    for p in hold_pictures(take, t_us):
        p = p[have[p]]
        out.append(fake.make(Rot.from_matrix(T[p, :3, :3]).mean().as_matrix(), T[p, :3, 3].mean(0)))
    return np.array(out)


def test_fault_poses(root):
    setup = fake.Setup(0)
    H = holds_of(quick(root, "one_axis"))
    rv = (Rot.from_matrix(H[:, :3, :3]) * Rot.from_matrix(setup.R_nat).inv()).as_rotvec()
    assert np.abs(rv[:, 1:]).max() < np.radians(0.5) and np.ptp(rv[:, 0]) > np.radians(15)
    assert len(segments(quick(root, "hold_extra"), "hold")) == 7
    take = quick(root, "hold_broken")
    held = [s for s in segments(take, "hold") if s.get("hold") == 3]
    assert len(held) == 2 and len(segments(take, "hold")) == 7
    H = holds_of(take)
    assert np.linalg.norm(H[4, :3, 3] - H[3, :3, 3]) == pytest.approx(0.008, abs=5e-4)
    wrong = quick(root, "wrong_pairing", noise=0.0)
    right = quick(root, "no_end_home", noise=0.0, name="g")
    A, B = holds_of(wrong), holds_of(right)
    assert np.abs(A - np.roll(B, -1, axis=0)).max() < 1e-3


def still_vive(take, label):
    """mean Vive position in each segment with this label"""
    tr = truth_of(take)
    t_pc, T, ok = vive_poses(take, "right")
    tau = (t_pc - tr["clock"]["a_us"]) / tr["clock"]["b"] / 1e6
    out = []
    for s in segments(take, label):
        m = (tau > s["t0"] + 0.05) & (tau < s["t1"] - 0.05) & ok
        out.append(fake.make(Rot.from_matrix(T[m, :3, :3]).mean().as_matrix(), T[m, :3, 3].mean(0)))
    return np.array(out)


def test_fault_home(root):
    def moved(fault):
        H = still_vive(quick(root, fault, noise=0.0), "home")
        return np.linalg.norm(H[-1, :3, 3] - H[0, :3, 3]) if len(H) > 1 else None

    assert moved("home_moved") == pytest.approx(0.006, abs=1e-6)
    assert moved("no_end_home") is None
    assert moved("equal_bursts") < 1e-6


def test_same_place_keeps_its_error():
    """50 seeds: end home minus start home is about a quarter of one still error, not a new one"""
    rest = fake.make(np.eye(3), [0.1, 0.5, 1.0])
    away = fake.make(np.eye(3), [0.3, 0.5, 1.0])
    ramp = np.linspace(0, 1, 500)[1:-1, None]
    move = np.tile(rest, (len(ramp), 1, 1))
    move[:, :3, 3] += ramp * (away[:3, 3] - rest[:3, 3])
    T = np.concatenate([np.tile(rest, (1250, 1, 1)), move, np.tile(away, (750, 1, 1)), move[::-1],
                        np.tile(rest, (1250, 1, 1))])
    for stations in (2, 4):
        home, other, limits = [], [], fake.placements_limits(fake.Setup(0), stations)
        for seed in range(50):
            E = fake.inv(T) @ fake.noisy_log(fake.rng_for("home", seed), T, stations, 1.0)
            a, b, c = E[:1250], E[-1250:], E[1750:2500]
            for x, out in ((b, home), (c, other)):
                d_mm = 1000 * np.linalg.norm(x[:, :3, 3].mean(0) - a[:, :3, 3].mean(0))
                d_deg = np.degrees(np.linalg.norm(Rot.from_matrix(x[:, :3, :3]).mean().as_rotvec()
                                                  - Rot.from_matrix(a[:, :3, :3]).mean().as_rotvec()))
                out.append((d_mm, d_deg))
        home, other = np.array(home), np.array(other)
        over = np.mean((home[:, 0] > limits["limit_mm"]) | (home[:, 1] > limits["limit_deg"]))
        print("%d stations, end home - start home, 50 seeds: mm median %.3f max %.3f; deg median %.3f max %.3f; "
              "limits %.2f mm %.2f deg, over them %d %%" % (
                  stations, np.median(home[:, 0]), home[:, 0].max(), np.median(home[:, 1]), home[:, 1].max(),
                  limits["limit_mm"], limits["limit_deg"], round(100 * over)))
        pos, ang = fake.STILL_ERROR[stations]
        for k, sigma in enumerate((1000 * pos, ang)):          # rms of a 3-vector: sigma * sqrt(3)
            assert np.sqrt(np.mean(home[:, k] ** 2)) == pytest.approx(0.25 * sigma * 3**0.5, rel=0.25)
            assert np.sqrt(np.mean(other[:, k] ** 2)) == pytest.approx(sigma * (2 * 3) ** 0.5, rel=0.25)


def test_knock(root):
    take = quick(root, "knock", "still")
    a = np.loadtxt(take["take"] / "vive/stations.csv", delimiter=",", skiprows=1)
    a = a[a[:, 3] == a[:, 3].min()]
    t = (a[:, 1] - a[0, 1]) / 1e9
    away = np.linalg.norm(a[:, [11, 15, 19]] - a[0, [11, 15, 19]], axis=1) > 0.01
    assert t[-1] == pytest.approx(89.5, abs=0.6) and 29 <= t[away][0] <= 31 and 58 <= t[away][-1] <= 61
    assert away.sum() == pytest.approx(30, abs=1) and not away[-1]


def ruler_run(take):
    marks = [s["mark"] for s in segments(take, "mark")]
    X = still_vive(take, "mark")[:, :3, 3]
    d = X[1:4].mean(0) - X[0]
    T_W_C = np.array(truth_of(take)["T_W_C"])
    axis = T_W_C[:3, :3].T @ (X[3] - X[0])
    return marks, X, np.degrees(np.arccos(abs(axis[2]) / np.linalg.norm(axis))), d


def test_ruler_takes(root):
    good = quick(root, "no_end_home", "ruler", noise=0.0)
    marks, X, angle, _ = ruler_run(good)
    assert marks == [0, 100, 200, 300] * 3 and angle == pytest.approx(90, abs=0.5)
    assert np.linalg.norm(X[3] - X[0]) == pytest.approx(0.3, abs=1e-3)
    assert ruler_run(quick(root, "no_end_home", "ruler", direction="away", noise=0.0, name="w"))[2] \
        == pytest.approx(10, abs=0.5)
    assert ruler_run(quick(root, "ruler_45", "ruler", direction="away", noise=0.0))[2] == pytest.approx(45, abs=0.5)
    assert len(segments(quick(root, "ruler_missing_stop", "ruler"), "mark")) == 11


@pytest.mark.parametrize("fault, scale", [("marker_40mm", 40 / 38), ("focal_1pct", None)])
def test_fault_scale_reaches_the_cube_poses(root, fault, scale):
    """a wrong marker size or focal length must change what the cube reader reports along a ruler"""
    def length(take):
        t_us, T, have, _ = cube_poses(take, "right")
        tau = (t_us - truth_of(take)["clock"]["t0_ego_us"]) / 1e6
        X = [T[have & (tau > s["t0"] + 0.05) & (tau < s["t1"] - 0.05), :3, 3].mean(0)
             for s in segments(take, "mark")[:4]]
        return np.linalg.norm(X[3] - X[0])

    got = length(quick(root, fault, "ruler", direction="away", noise=0.0))
    print(fault, "ruler 300 mm reads", round(1000 * got, 1))
    assert abs(got - 0.3) > 0.0015
    assert length(quick(root, "no_end_home", "ruler", direction="away", noise=0.0, name="w")) \
        == pytest.approx(0.3, abs=1e-3)


def test_fault_axes(root):
    def pushes(take):
        X = still_vive(take, "place")
        # in the made-up world the gripper is held level: base axes = world axes
        steps = [X[i + 1, :3, 3] - X[i, :3, 3] for i in (0, 2, 4)]
        assert len(X) == 6
        return [int(np.argmax(s)) for s in steps], [np.linalg.norm(s) for s in steps]

    order, length = pushes(quick(root, "no_end_home", "axes", noise=0.0))
    assert order == [1, 0, 2] and length == pytest.approx([0.2] * 3, abs=1e-6)
    assert pushes(quick(root, "axes_order", "axes", noise=0.0))[0] == [0, 1, 2]


def test_refit_placements_bar(root):
    for fault, kind, label, n in (("no_end_home", "refit", "refit", 6), ("refit_5", "refit", "refit", 5),
                                  ("no_end_home", "placements", "placement", 10),
                                  ("placements_9", "placements", "placement", 9)):
        X = still_vive(quick(root, fault, kind, name=f"{kind}{n}"), label)
        assert len(X) == n
        assert np.linalg.norm(X[:, :3, 3] - np.median(X[:, :3, 3], axis=0), axis=1).max() < 0.005
    for fault, want in (("bar_delay", 0.010), ("no_end_home", 0.0)):
        take = quick(root, fault, "bar", seconds=20.0)
        ta, a = speed(take, "right")
        tb, b = speed(take, "left")
        grid = np.arange(3, 15, 0.001)
        shifts = np.arange(-0.03, 0.03, 0.0005)
        got = shifts[np.argmax([np.corrcoef(np.interp(grid, ta, a), np.interp(grid + s, tb, b))[0, 1]
                                for s in shifts])]
        assert got == pytest.approx(want, abs=0.002)


def test_fault_no_head_tracker(root):
    info = json.loads((quick(root, "no_head_tracker", stage="head")["take"] / "vive/vive.json").read_text())
    assert "head" not in [d["role"] for d in info["devices"]]


def test_every_fault_has_a_test():
    text = Path(__file__).read_text()
    missing = [f for f in fake.FAULTS if f'"{f}"' not in text]
    assert not missing, missing


# ------------------------------------------------------------------ drawn video
def test_drawn_edges_are_where_the_lens_puts_them():
    """no corner detector: the 50 % point across each black-white edge against OpenCV's own projection"""
    setup, r, miss = fake.Setup(0), np.random.default_rng(0), []
    lens = fake.Lens(setup.K0, setup.D0)
    for _ in range(12):
        z = r.uniform(0.3, 0.65)
        turn = Rot.from_rotvec(r.uniform(-0.5, 0.5, 3)) * Rot.from_euler("x", 180, degrees=True)
        T = fake.make(turn.as_matrix(), [r.uniform(-0.4, 0.4) * z, r.uniform(-0.25, 0.25) * z, z])
        img = np.full((1200, 1920), 190, np.float32)
        fake.paint(img, lens, T, *fake.marker_sample(21, 0.038))
        img = cv2.GaussianBlur(img, (0, 0), 0.8)
        sq = fake.square(0.038)
        for side in range(4):
            a, b = sq[side], sq[(side + 1) % 4]
            out = (a + b) / np.linalg.norm(a + b)
            for u in np.linspace(0.2, 0.8, 13):
                line = a + (b - a) * u + out * np.linspace(-0.0025, 0.0025, 101)[:, None]
                px = cv2.projectPoints(line @ T[:3, :3].T + T[:3, 3], np.zeros(3), np.zeros(3), setup.K0,
                                       setup.D0)[0][:, 0].astype(np.float32)
                v = cv2.remap(img, px[:, 0], px[:, 1], cv2.INTER_CUBIC).ravel()
                lo, hi = v[:8].mean(), v[-8:].mean()
                if hi - lo < 120:               # the cell inside this piece of the edge is white
                    continue
                i = int(np.argmax(v > (lo + hi) / 2))
                j = i - 1 + ((lo + hi) / 2 - v[i - 1]) / (v[i] - v[i - 1])
                miss.append(np.linalg.norm(px[50] - px[0]) * (j - 50) / 50)
    miss = np.array(miss)
    print("edge miss px: mean %.3f, std %.3f, n %d" % (miss.mean(), miss.std(), len(miss)))
    assert len(miss) > 300 and abs(miss.mean()) < 0.01 and miss.std() < 0.05


def decode(path):
    cmd = ["ffmpeg", "-v", "error", "-threads", "1", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    while True:
        b = p.stdout.read(3840 * 1200)
        if len(b) < 3840 * 1200:
            break
        yield np.frombuffer(b, np.uint8).reshape(1200, 3840)
    p.wait()


def corner_misses(take, every=20, faults=()):
    """detect markers in the decoded pictures; distance to the true corners, px"""
    tr = truth_of(take)
    lens = [(np.eye(4), "K0", "D0"), (np.array(tr["T_C1_C0"]), "K1", "D1")]
    par = cv2.aruco.DetectorParameters()
    par.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    par.cornerRefinementWinSize = 5
    par.relativeCornerRefinmentWinSize = 0.3
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), par)
    ids, P = fake.cube_points({int(i): np.array(T) for i, T in tr["T_Q_M"]["right"].items()}, 0.038)
    miss, found, frames = [], set(), 0
    for v, frame in enumerate(decode(take["session"] / "video.h265")):
        frames += 1
        if v % every:
            continue
        for eye, (T_E, K, D) in enumerate(lens):
            corners, got, _ = det.detectMarkers(frame[:, 1920 * eye : 1920 * (eye + 1)])
            for c, i in zip(corners, [] if got is None else got.ravel()):
                found.add(int(i))
                if int(i) not in ids:
                    continue
                T = T_E @ np.array(tr["pictures"]["T_C_Q"]["right"][v])
                X = P[ids.index(int(i))] @ T[:3, :3].T + T[:3, 3]
                want = cv2.projectPoints(X, np.zeros(3), np.zeros(3), np.array(tr[K]), np.array(tr[D]))[0][:, 0]
                miss += list(c[0] - want)
    return np.array(miss), found, frames


@pytest.mark.video
def test_video_take(root):
    start = time.time()
    take = fake.build(root / "video", "clip", output="video", seconds=12.0, blur=0.8, seed=4, name="v")
    took = time.time() - start
    print(f"12 s video take: {took:.1f} s")
    assert took < 90          # SPEC section 8; alone about 31 s
    assert sorted(p.name for p in take["take"].iterdir()) == ["vive"]
    miss, found, frames = corner_misses(take)
    assert frames == int(timing(take)[-1]["video_frame"]) + 1 == 360
    d = np.linalg.norm(miss, axis=1)
    print("corner miss px: median %.2f, 90 %% %.2f, mean x y %s, n %d" % (
        np.median(d), np.percentile(d, 90), np.round(miss.mean(0), 3), len(d)))
    centre = np.linalg.norm(miss.reshape(-1, 4, 2).mean(1), axis=1)     # not moved by the edge shift
    print("marker centre miss px: median %.3f" % np.median(centre))
    assert len(d) > 200 and np.median(d) < 0.5 and np.median(centre) < 0.15
    assert np.all(np.abs(miss.mean(0)) < 0.08)
    # 17, 18, 37, 48, 49 are the false readings SPEC section 2 lists for drawn views; rig.json leaves them out
    assert found - set(fake.Setup(0).T_Q_M["right"]) <= {17, 18, 37, 48, 49}
    frame = next(decode(take["session"] / "video.h265"))
    left, right = frame[:, :1920], frame[:, 1920:]
    orb = cv2.ORB_create(3000)
    a, da = orb.detectAndCompute(left, None)
    b, db = orb.detectAndCompute(right, None)
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    print("features matched between the eyes:", len(matches))
    assert len(matches) >= 200
    tr = truth_of(take)
    d5 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    board = cv2.aruco.CharucoBoard((8, 6), 0.045, 0.033, d5)
    corners, ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(left)
    assert ids is not None and len(ids) >= 12, "board not found"
    obj = board.getChessboardCorners()[ids.ravel()]
    _, rv, t = cv2.solvePnP(obj, corners, np.array(tr["K0"]), np.array(tr["D0"]))
    want = np.array(tr["T_C_Board"])
    d_mm = 1000 * np.linalg.norm(t.ravel() - want[:3, 3])
    d_deg = np.degrees((Rot.from_rotvec(rv.ravel()).inv() * Rot.from_matrix(want[:3, :3])).magnitude())
    print(f"board: {len(ids)} corners, {d_mm:.1f} mm, {d_deg:.2f} deg from the truth")
    assert d_mm < 4 and d_deg < 0.4


def both_faces_seed(root):
    """a seed whose first clip pose of the right cube shows the back and the top face to the left eye"""
    setup = fake.Setup(0)
    face = {f: i for i, f in setup.faces["right"].items()}
    for seed in range(4, 40):
        take = fake.build(root / "seeds" / str(seed), "clip", seconds=0.2, seed=seed, hands=("right", "left"),
                          name="p", noise=0.0)
        T = np.array(truth_of(take)["pictures"]["T_C_Q"]["right"])[:1]
        ids = sorted(setup.T_Q_M["right"])
        seen = fake.visible_faces(T, setup.T_Q_M["right"], 0.038, setup.K0, setup.D0)[0]
        if seen[ids.index(face["cube_back"])] and seen[ids.index(face["cube_top"])]:
            return seed, face
    raise AssertionError("no seed shows both faces")


def left_markers(frame):
    par = cv2.aruco.DetectorParameters()
    par.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), par)
    corners, ids, _ = det.detectMarkers(frame[:, :1920].astype(np.uint8))
    return [(int(i), c[0]) for c, i in zip(corners, ids.ravel())]


def printed_side(frame, tr, setup):
    """median side of the black squares of the right cube in the left eye, m"""
    T = np.array(tr["pictures"]["T_C_Q"]["right"][0])
    out = []
    for T_Q_M in setup.T_Q_M["right"].values():
        M = T @ T_Q_M
        if -(M[:3, 2] @ M[:3, 3]) / np.linalg.norm(M[:3, 3]) < 0.35:
            continue
        for k in range(4):                                  # the four sides
            out_dir = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]][k], float)
            along = np.array([-out_dir[1], out_dir[0], 0])
            for u in np.linspace(-0.012, 0.012, 9):
                r = np.linspace(0.0170, 0.0222, 105)
                X = (out_dir * r[:, None] + along * u) @ M[:3, :3].T + M[:3, 3]
                px = fake.project(X, setup.K0, setup.D0).astype(np.float32)
                v = cv2.remap(frame.astype(np.float32), px[:, 0], px[:, 1], cv2.INTER_CUBIC).ravel()
                half = (12 + 190) / 2       # the drawn black and white; the pad is too narrow to read white from
                if v[0] > half or v.max() < half:
                    continue
                i = int(np.argmax(v > half))
                out.append(2 * np.interp(half, v[i - 1 : i + 1], r[i - 1 : i + 1]))
    assert len(out) >= 36                                   # all four sides of one face or more
    return float(np.median(out))


def tracked_shift(a, b, setup, turn):
    """how far points of picture a moved in b (px, median), and how far turning that lens moves them"""
    a, b = a.astype(np.uint8).copy(), b.astype(np.uint8).copy()
    pts = cv2.goodFeaturesToTrack(a[200:1000, 300:1620], 400, 0.01, 12) + np.float32([300, 200])
    new, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None, winSize=(31, 31), maxLevel=4)
    pts, new = pts[ok[:, 0] == 1, 0], new[ok[:, 0] == 1, 0]
    assert len(pts) > 100
    X = cv2.undistortPoints(pts[:, None].astype(np.float64), setup.K1, setup.D1)[:, 0]
    X = np.c_[X, np.ones(len(X))]
    want = fake.project(X @ Rot.from_rotvec(turn).as_matrix().T, setup.K1, setup.D1) - pts
    return np.median(new - pts, axis=0), np.median(want, axis=0), np.median(new - pts - want, axis=0)


@pytest.mark.video
def test_video_faults_measured(root):
    seed, face = both_faces_seed(root)
    made = {}

    def one(fault):
        if fault not in made:
            take = fake.build(root / "vf" / (fault or "base"), "clip", output="video", seconds=0.2,
                              blur=None if fault and ("side" in fault or fault == "overexposed") else 0.9,
                              seed=seed, hands=("right", "left"), faults=(fault,) if fault else (), name="v")
            made[fault] = take, next(decode(take["session"] / "video.h265")).astype(float)
        return made[fault]

    _, base = one(None)
    setup = fake.Setup(0)
    # lens turns: the right picture moves by focal length x angle, the left one does not
    turns = {"lens_side_plus": [0, np.radians(0.1), 0], "lens_side_minus": [0, np.radians(-0.1), 0],
             "lens_up": [np.radians(0.5), 0, 0]}
    for fault, turn in turns.items():
        take, frame = one(fault)
        left = tracked_shift(base[:, :1920], frame[:, :1920], setup, [0, 0, 0])[0]
        right, want, miss = tracked_shift(base[:, 1920:], frame[:, 1920:], setup, turn)
        print(f"{fault}: shift left {np.round(left, 2)} right {np.round(right, 2)} expected {np.round(want, 2)} px")
        assert np.abs(left).max() < 0.1 and np.abs(miss).max() < 0.1
        assert np.abs(want).max() > 1                       # a turn of the planted size, in this direction
        if "side" in fault:
            assert truth_of(take)["plan"]["blur_px"] == 0.9
    take, frame = one("overexposed")
    assert truth_of(take)["plan"]["blur_px"] == 0.9 and (frame >= 250).mean() > 0.01 > (base >= 250).mean()
    _, frame = one("halves_swapped")
    assert np.abs(frame[:, :1920] - base[:, 1920:]).mean() < 4 < np.abs(frame[:, :1920] - base[:, :1920]).mean()
    # same_id: ID 21 twice, the left cube's own back ID 24 gone
    ids = [i for i, _ in left_markers(one("same_id")[1])]
    print("IDs in the left eye with same_id:", sorted(ids))
    assert ids.count(21) == 2 and 24 not in ids
    # wrong_face: where each of the two IDs is, against the two places on the cube
    T = np.array(truth_of(one(None)[0])["pictures"]["T_C_Q"]["right"][0])

    def slot(name):
        X = setup.T_Q_M["right"][face[name]][:3, 3] @ T[:3, :3].T + T[:3, 3]
        return fake.project(X, setup.K0, setup.D0)

    for fault, at_back, at_top in ((None, "cube_back", "cube_top"), ("wrong_face", "cube_top", "cube_back")):
        where = {i: c.mean(0) for i, c in left_markers(one(fault)[1])}
        assert np.linalg.norm(where[face[at_back]] - slot("cube_back")) < 3, (fault, where)
        assert np.linalg.norm(where[face[at_top]] - slot("cube_top")) < 3, (fault, where)
    # marker_40mm: the printed side in mm, from the 50 % points of the black edges, no detector
    sides = [1000 * printed_side(one(f)[1], truth_of(one(None)[0]), setup) for f in (None, "marker_40mm")]
    print("printed side mm: no fault %.2f, marker_40mm %.2f" % tuple(sides))
    assert sides == pytest.approx([38.0, 40.0], abs=0.25)


@pytest.mark.video
def test_laser_spots(root):
    """the two sessions of check_still.py --lasers: stations off = no fault, stations on = laser_spots"""
    bright = {}
    for fault in ((), ("laser_spots",)):
        take = fake.build(root / "lasers" / str(len(fault)), "clip", output="video", seconds=0.2, seed=4, blur=0.9,
                          faults=fault, name="v")
        frame = next(decode(take["session"] / "video.h265"))
        k = int(round(0.001 * frame.size))
        bright[bool(fault)] = float(np.partition(frame.ravel(), -k)[-k:].mean())
        assert left_markers(frame)
    print("brightest 0.1 %% of the pixels: off %.1f, on %.1f" % (bright[False], bright[True]))
    assert bright[True] > 240 and bright[True] - bright[False] > 30


@pytest.mark.video
def test_board_session(root):
    for fault, want in ((None, True), ("board_no_corner", False), ("board_few_places", True)):
        setup = fake.Setup(0)
        plan = dict(seed=1, part="fit", faults={fault} if fault else set(), blur_px=0.8)
        places = fake.board_places(setup, plan, "A3")
        board = cv2.aruco.CharucoBoard((8, 6), 0.045, 0.033, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))
        P = board.getChessboardCorners()
        for half in (places[:30], places[30:]):
            for T_E, K, D in ((np.eye(4), setup.K0, setup.D0), (setup.T_C1_C0, setup.K1, setup.D1)):
                count, pics = np.zeros((3, 4), int), np.zeros((3, 4), int)
                for T in half:
                    X = P @ (T_E @ T)[:3, :3].T + (T_E @ T)[:3, 3]
                    px = fake.project(X, K, D)
                    px = px[(px > 5).all(1) & (px[:, 0] < 1915) & (px[:, 1] < 1195)]
                    h = np.histogram2d(px[:, 1], px[:, 0], bins=(3, 4), range=((0, 1200), (0, 1920)))[0]
                    count, pics = count + h.astype(int), pics + (h > 0)
                filled = (count >= 20) & (pics >= 3)
                if fault == "board_no_corner":
                    assert count[0, 0] == 0
                elif fault is None:
                    assert filled[[0, 0, 2, 2], [0, 3, 0, 3]].all() and filled.sum() >= 10, (count, pics)
    take = fake.build(root / "board", "board", faults=("square_1pct", "lens_centre_test"),
                      part="test", frames_per_place=1, name="b")
    assert take["typed"] == {"board": "A3", "square_mm": pytest.approx(45.45), "marker_mm": 33.0, "check_mm": 270.0}
    assert int(timing(take)[-1]["video_frame"]) == 59
    frame = next(decode(take["session"] / "video.h265"))
    board = cv2.aruco.CharucoBoard((8, 6), 0.045, 0.033, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))
    corners, ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(frame[:, :1920])
    T = np.array(truth_of(take)["places_T_C_Board"][0])
    want = fake.project(board.getChessboardCorners()[ids.ravel()] @ T[:3, :3].T + T[:3, 3],
                        fake.Setup(0).K0, fake.Setup(0).D0)
    # OpenCV 4.12's CharucoDetector itself answers about +0.47 px in x and y; cornerSubPix does not, so it
    # is the one that can check the drawing
    fine = cv2.cornerSubPix(frame[:, :1920].copy(), corners.astype(np.float32).copy(), (5, 5), (-1, -1),
                            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4))[:, 0]
        # lens_centre_test: in the test clip both centres really are 10 px off in x and y against the setup
    shift = (fine - want).mean(0)
    right = cv2.aruco.CharucoDetector(board).detectBoard(frame[:, 1920:])
    T1 = fake.Setup(0).T_C1_C0 @ T
    want1 = fake.project(board.getChessboardCorners()[right[1].ravel()] @ T1[:3, :3].T + T1[:3, 3],
                         fake.Setup(0).K1, fake.Setup(0).D1)
    fine1 = cv2.cornerSubPix(frame[:, 1920:].copy(), right[0].astype(np.float32).copy(), (5, 5), (-1, -1),
                             (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4))[:, 0]
    shift1 = (fine1 - want1).mean(0)
    print("board corners: %d; shift against the file's lens, px: left %s right %s" % (
        len(ids), np.round(shift, 2), np.round(shift1, 2)))
    assert len(ids) >= 8 and shift == pytest.approx([10, 10], abs=0.15) and shift1 == pytest.approx([10, 10], abs=0.15)


def distinct_places(places, setup):
    """SPEC 5.2: a new place = corners moved 30 px on average or the board turned by 5 degrees"""
    P = cv2.aruco.CharucoBoard((8, 6), 0.045, 0.033, cv2.aruco.getPredefinedDictionary(
        cv2.aruco.DICT_5X5_100)).getChessboardCorners()
    seen = []
    for T in places:
        px = fake.project(P @ T[:3, :3].T + T[:3, 3], setup.K0, setup.D0)
        if all(np.linalg.norm((px - q)[fake.in_picture(q)], axis=1).mean() > 30 or
               np.degrees(Rot.from_matrix(T[:3, :3].T @ R).magnitude()) > 5 for q, R in seen):
            seen.append((px, T[:3, :3]))
    return len(seen)


def test_fault_board_few_places():
    setup = fake.Setup(0)
    for fault, want in (("board_few_places", 12), (None, 60)):
        places = fake.board_places(setup, dict(seed=1, part="fit", faults={fault} if fault else set(),
                                               blur_px=0.8), "A3")
        assert len(places) == 60 and distinct_places(places, setup) == want


