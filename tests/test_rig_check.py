"""python -m vb.rig: the check of rig.json in step 6 of the guide."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(tmp_path, change) -> tuple:
    data = json.loads((ROOT / "rig.json").read_text())
    change(data)
    for key in ("frames_file", "vive_cad_file"):
        data[key] = str(ROOT / data[key])
    path = tmp_path / "rig.json"
    path.write_text(json.dumps(data))
    r = subprocess.run([sys.executable, "-m", "vb.rig", str(path)], cwd=ROOT, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def fill(data, right="LHR-A", left="LHR-B", reference="LHR-C") -> None:
    for role, serial in (("right", right), ("left", left), ("reference", reference)):
        data[role]["tracker_serial"] = serial
    data["head"]["camera_serial"] = "CAM-1"
    for hand in ("right", "left"):
        for marker in data[hand]["markers"].values():
            marker["measured"] = "caliper"


def test_empty_file_names_everything(tmp_path):
    code, text = check(tmp_path, lambda d: None)
    assert code == 1 and "not complete" in text
    assert text.count("tracker_serial is empty") == 3 and text.count("not measured (measured: false)") == 2


def test_complete(tmp_path):
    code, text = check(tmp_path, fill)
    assert code == 0 and "rig.json is complete" in text and "OPEN" not in text


def test_same_serial_twice(tmp_path):
    code, text = check(tmp_path, lambda d: fill(d, left="LHR-A"))
    assert code == 2 and "STOP [rig_field]" in text and "left.tracker_serial is the same as right" in text
