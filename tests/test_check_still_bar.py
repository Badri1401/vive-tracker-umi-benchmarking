"""check_still.py --bar."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake  # noqa: E402
from test_check_still import log, run  # noqa: E402


def test_bar(tmp_path, capsys):
    take = fake.build(tmp_path, "bar", seconds=30)
    out = tmp_path / "out"
    code, text = run(capsys, take, "--bar", log(take), out=out)
    assert code == 0, text
    bar = json.loads((out / "bar.json").read_text())
    assert abs(bar["delay_ms"]) < 3 and abs(bar["length_mm"] - 200) < 3
    assert sum(g["samples"] for g in bar["groups"]) > 1000


def test_bar_delay(tmp_path, capsys):
    take = fake.build(tmp_path, "bar", seconds=30, faults=("bar_delay",))
    code, text = run(capsys, take, "--bar", log(take), out=tmp_path / "out")
    assert code == 2 and "STOP [tracker_delay]" in text and not (tmp_path / "out" / "bar.json").exists()
