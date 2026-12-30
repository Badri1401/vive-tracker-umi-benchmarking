"""process_take.py: the two commands, the stops, and one whole chain on a made-up video."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake  # noqa: E402
import process_take  # noqa: E402


@pytest.fixture(scope="module")
def rig_and_calib(tmp_path_factory):
    root = tmp_path_factory.mktemp("rig")
    paths = fake.write_calib(root, fake.Setup(0))
    return root, paths


def arguments(root, take, stage="stand", *extra):
    return ["--take", str(take), "--session", str(root / "S-decrypted"), "--stage", stage,
            "--rig", str(root / "rig.json"), "--calib", str(root / "calib"), *extra]


def record(monkeypatch, codes=(0, 0)):
    ran = []
    monkeypatch.setattr(process_take, "run", lambda command: ran.append(command) or codes[len(ran) - 1])
    return ran


def test_stand_commands(rig_and_calib, monkeypatch, capsys):
    root, paths = rig_and_calib
    ran = record(monkeypatch)
    assert process_take.main(arguments(root, root / "take")) == 0
    read, match = ran
    assert read[0].endswith("read_cube.py") and match[0].endswith("sync.py")
    at = read.index("--layout")
    assert read[at + 1:at + 3] == [str(paths["cube_right"]), str(paths["cube_left"])]
    assert read[read.index("--stereo") + 1] == str(paths["stereo"])
    assert read[read.index("--board") + 1:][:5] == ["A3", "--square-mm", "45.0", "--marker-mm", "33.0"]
    assert match[match.index("--stage") + 1] == "stand" and "--force" not in read + match
    out = capsys.readouterr().out
    assert out.count("+ python ") == 2


def test_head_no_sync_force(rig_and_calib, monkeypatch):
    root, _ = rig_and_calib
    ran = record(monkeypatch)
    assert process_take.main(arguments(root, root / "take", "head", "--no-sync", "--force")) == 0
    assert len(ran) == 1 and "--board" not in ran[0] and ran[0][-1] == "--force"


def test_workers_are_handed_to_read_cube_only_when_given(rig_and_calib, monkeypatch):
    root, _ = rig_and_calib
    ran = record(monkeypatch, codes=(0, 0, 0, 0))
    assert process_take.main(arguments(root, root / "take")) == 0
    assert "--workers" not in ran[0] + ran[1]
    assert process_take.main(arguments(root, root / "take", "stand", "--workers", "2")) == 0
    read, match = ran[2:]
    assert read[read.index("--workers") + 1] == "2" and "--workers" not in match


def test_first_stop_ends_the_run(rig_and_calib, monkeypatch):
    root, _ = rig_and_calib
    ran = record(monkeypatch, codes=(2, 0))
    assert process_take.main(arguments(root, root / "take")) == 2
    assert len(ran) == 1


def test_cad_without_layout_files(tmp_path, monkeypatch):
    paths = fake.write_calib(tmp_path, fake.Setup(0))
    paths["cube_right"].unlink(), paths["cube_left"].unlink()
    ran = record(monkeypatch)
    assert process_take.main(arguments(tmp_path, tmp_path / "take")) == 0
    assert ran[0][ran[0].index("--layout") + 1] == "cad"


@pytest.mark.parametrize("remove,code", [("board", "board_missing"), ("stereo", "calibration_not_own")])
def test_missing_file_stops_before_any_run(tmp_path, monkeypatch, capsys, remove, code):
    paths = fake.write_calib(tmp_path, fake.Setup(0))
    paths[remove].unlink()
    ran = record(monkeypatch)
    assert process_take.main(arguments(tmp_path, tmp_path / "take")) == 2
    assert f"STOP [{code}]" in capsys.readouterr().err and not ran


def test_camera_serial_missing(tmp_path, monkeypatch, capsys):
    paths = fake.write_calib(tmp_path, fake.Setup(0))
    rig = json.loads(paths["rig"].read_text())
    rig["head"]["camera_serial"] = None
    paths["rig"].write_text(json.dumps(rig))
    record(monkeypatch)
    assert process_take.main(arguments(tmp_path, tmp_path / "take")) == 2
    assert "STOP [rig_field]" in capsys.readouterr().err


@pytest.mark.video
def test_whole_chain_on_a_video(tmp_path, capfd):
    """read_cube.py really runs; a 4 s clip has no twists, so --no-sync."""
    take = fake.build(tmp_path, "clip", output="video", seconds=4)
    code = process_take.main(["--take", str(take["take"]), "--session", str(take["session"]), "--stage", "stand",
                              "--rig", str(take["rig"]), "--calib", str(take["calib"]), "--no-sync"])
    out, err = capfd.readouterr()
    assert code == 0, err[-800:]
    assert (take["take"] / "cube.csv").is_file() and "pictures with a cube pose" in out
    assert json.loads((take["take"] / "cube.json").read_text())["board"] is not None
