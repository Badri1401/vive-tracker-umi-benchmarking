"""demo.py: the whole chain on made-up data, its files and its marks."""
import subprocess
import sys

import faultlib as F


def demo(*args):
    return subprocess.run([sys.executable, str(F.ROOT / "demo.py"), *map(str, args)], capture_output=True, text=True)


def test_demo(tmp_path):
    out = tmp_path / "demo_out"
    got = demo("--out", out)
    assert got.returncode == 0, got.stdout[-1500:] + got.stderr[-1500:]
    for name in ("report.html", "poses.csv", "umi_v11_right_vive.urdf", "umi_v11_left_vive.urdf", "README.txt"):
        assert (out / name).stat().st_size > 0, name
    page = (out / "report.html").read_text()
    mark = "MADE-UP DATA, NOT A MEASUREMENT"
    assert mark in page and page.index(mark) < page.index("<p"), "the box comes before the report"
    assert (out / "README.txt").read_text().startswith(mark) and mark in got.stdout


def test_folder_of_somebody_else_stays(tmp_path):
    (tmp_path / "mine.txt").write_text("keep")
    for args in (("--out", tmp_path), ("--out", tmp_path, "--force")):
        got = demo(*args)
        assert got.returncode == 2 and "STOP [exists]" in got.stderr
    assert (tmp_path / "mine.txt").read_text() == "keep"


def test_help():
    got = demo("--help")
    assert got.returncode == 0 and "--out" in got.stdout and "--force" in got.stdout
