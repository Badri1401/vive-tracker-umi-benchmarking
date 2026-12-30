"""cube_layout.py on drawn recordings: the sticker places of the truth, and its stops."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

import cube_layout
import fake
from test_read_cube import SETUP, record
from vb import cube_pose, limits
from vb.stop import Stop

pytestmark = pytest.mark.video

FACE_PAIRS = [("cube_back", "cube_top"), ("cube_back", "cube_left"), ("cube_top", "cube_left"),
              ("cube_top", "cube_right"), ("cube_back", "cube_right"), ("cube_right", "cube_under"),
              ("cube_back", "cube_under"), ("cube_left", "cube_under")]
REPEAT = 12


def layout_poses(pairs: list) -> list:
    """For each pair of faces two views of the right cube, turned 9 degrees to each side."""
    ids = {face: i for i, face in SETUP.faces["right"].items()}
    out = []
    for k, (a, b) in enumerate(pairs):
        for j, tilt in enumerate((-9.0, 9.0)):
            p = np.array([0.03 * (j - 0.5), 0.01 * (k % 3), 0.40 + 0.02 * j])
            rv = fake.facing_rv(SETUP, "right", (ids[a], ids[b]), p, 15.0 * (2 * j - 1))
            across = np.cross(p, [0, 1.0, 0] if k % 2 else [1.0, 0, 0])
            R = Rot.from_rotvec(across / np.linalg.norm(across) * np.radians(tilt))
            out.append({"right": fake.make((R * Rot.from_rotvec(rv)).as_matrix() @ SETUP.R_nat, p)})
    return out


def argv(root: Path, out: Path, *more) -> list:
    return ["--session", str(root / "session-decrypted"), "--rig", str(root / "rig.json"),
            "--stereo", str(root / "calib" / f"head_camera_{fake.CAMERA_SERIAL}.json"),
            "--hand", "right", "--out", str(out), "--workers", "1", *more]


def against_truth(result: dict) -> dict:
    """(mm, deg) of each measured marker against the truth, both brought to the same frame:
    the frame of the cube is free, so the test fits it with its own Kabsch."""
    ids = [int(i) for i, m in result["markers"].items() if m["measured"]]
    c = fake.square(0.038)

    def points(T):
        return np.vstack([c @ T[i][:3, :3].T + T[i][:3, 3] for i in ids])

    fitted = {i: np.array(result["markers"][str(i)]["T_Q_M"]) for i in ids}
    P, Q = points(fitted), points(SETUP.T_Q_M["right"])
    R = Rot.align_vectors(Q - Q.mean(0), P - P.mean(0))[0].as_matrix()
    G = fake.make(R, Q.mean(0) - R @ P.mean(0))
    out = {}
    for i in ids:
        d = fake.inv(SETUP.T_Q_M["right"][i]) @ G @ fitted[i]
        out[i] = (1000 * np.linalg.norm(d[:3, 3]),
                  np.degrees(np.linalg.norm(Rot.from_matrix(d[:3, :3]).as_rotvec())))
    return out


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    root = tmp_path_factory.mktemp("layout")
    record(root, layout_poses(FACE_PAIRS), REPEAT)
    return root


def test_sticker_places(good, tmp_path):
    cube_layout.main(argv(good, tmp_path))
    result = json.loads((tmp_path / "cube_right.json").read_text())
    errors = against_truth(result)
    print({i: (round(a, 3), round(b, 3)) for i, (a, b) in errors.items()}, "rms", result["rms_px"])
    print(result["pairs"], result["distance"]["line"])
    print("left out, edge not measured on its own:", result["left_out_not_own"])
    assert all(int(i) in SETUP.T_Q_M["right"] and n > 0 for i, n in result["left_out_not_own"].items())
    assert result["hand"] == "right" and sorted(errors) == sorted(SETUP.T_Q_M["right"])
    assert max(a for a, _ in errors.values()) < 0.5 and max(b for _, b in errors.values()) < 0.6
    assert result["inputs"]["session"]["sha256"] == result["inputs"]["video"]["sha256"]
    assert result["distance"]["value"] is not None
    assert not list(tmp_path.glob("*.new"))
    # the file is what rig.use_layout reads
    from vb.rig import load_rig
    rig = load_rig(good / "rig.json")
    rig.use_layout(tmp_path / "cube_right.json")
    assert rig.layout_source["right"].endswith("cube_right.json")
    with pytest.raises(Stop) as stop:
        cube_layout.main(argv(good, tmp_path))
    assert stop.value.code == "exists"


def test_sticker_on_the_wrong_face(tmp_path_factory, tmp_path):
    ids = {face: i for i, face in SETUP.faces["right"].items()}
    a, b = ids["cube_back"], ids["cube_top"]
    root = tmp_path_factory.mktemp("wrong")
    record(root, layout_poses(FACE_PAIRS), REPEAT, drawn_ids={"right": {a: b, b: a}})
    with pytest.raises(Stop) as stop:
        cube_layout.main(argv(root, tmp_path))
    print(stop.value)
    assert stop.value.code == "sticker" and not list(tmp_path.iterdir())


def test_marker_not_linked_keeps_cad(tmp_path_factory, tmp_path):
    root = tmp_path_factory.mktemp("some")
    record(root, layout_poses(FACE_PAIRS[:3]), 2 * REPEAT)  # back, top, left only
    cube_layout.main(argv(root, tmp_path))
    result = json.loads((tmp_path / "cube_right.json").read_text())
    ids = {face: str(i) for i, face in SETUP.faces["right"].items()}
    measured = {i for i, m in result["markers"].items() if m["measured"]}
    print(measured, result["pairs"])
    assert {ids["cube_back"], ids["cube_top"], ids["cube_left"]} <= measured
    assert ids["cube_under"] not in measured
    from vb.rig import load_rig
    cad = load_rig(root / "rig.json").T_Q_M("right", int(ids["cube_under"]))
    assert np.allclose(result["markers"][ids["cube_under"]]["T_Q_M"], cad)


def test_too_few_pictures(tmp_path_factory, tmp_path):
    root = tmp_path_factory.mktemp("few")
    record(root, layout_poses(FACE_PAIRS[:1]), limits.STICKER_MIN_PICTURES // 2 - 1)
    with pytest.raises(Stop) as stop:
        cube_layout.main(argv(root, tmp_path))
    assert stop.value.code == "coverage" and not list(tmp_path.iterdir())


def test_markers_not_measured_on_their_own_are_left_out(monkeypatch):
    """A steep face that got the shift of the others is not used, and it is counted."""
    ids = SETUP.faces["right"]
    a, b, c = sorted(ids)[:3]
    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    found = {1: cube_pose.Found(corners={a: square, b: square, c: square},
                                how={a: "own", b: "own", c: "median"}),
             2: cube_pose.Found(corners={a: square, c: square}, how={a: "own", c: "none"})}
    monkeypatch.setattr(cube_pose, "find_markers", lambda gray, *args: found[gray])

    class Session:
        pictures = 3

        def frames(self):
            yield 0, 0.0, 1, 1          # a and b are measured in both eyes
            yield 1, 1.0, 2, 2          # only a: not enough
            yield 2, None, 1, 1         # no time: not read

    class Markers:
        dictionary = "DICT_4X4_50"

        def ids(self, hand):
            return sorted(ids)

    pictures, duplicates, left_out = cube_layout.collect(Session(), Markers(), "right")
    assert [p["video_frame"] for p in pictures] == [0] and not duplicates
    assert [sorted(eye) for eye in pictures[0]["eyes"]] == [[a, b], [a, b]]
    assert left_out == {c: 4}
