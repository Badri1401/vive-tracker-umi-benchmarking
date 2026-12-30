"""SPEC 8.8 and rule 0.4: the cube is read without any help from the Vive."""
import shutil
import subprocess
import sys

import pytest

import faultlib as F


def test_neither_script_loads_the_vive_reader():
    """The whole import chain, not only the lines of the two files."""
    code = "import sys, read_cube, cube_layout; print([m for m in sys.modules if 'vive' in m.lower()])"
    out = subprocess.run([sys.executable, "-c", code], cwd=F.ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]", out.stdout


@pytest.mark.video
def test_same_bytes_without_vive_and_no_vive_file_opened(tmp_path):
    take = F.fake.build(tmp_path, "clip", output="video", seconds=4)
    spy = ("import sys, runpy\n"
           "def hook(event, args):\n"
           "    if event == 'open' and '/vive' in str(args[0]).split(sys.argv[1])[-1]:\n"
           "        sys.stderr.write('OPENED ' + str(args[0]) + '\\n')\n"
           "sys.addaudithook(hook)\n"
           "sys.path.insert(0, sys.argv[1]); sys.argv = sys.argv[2:]\n"
           "runpy.run_path(sys.argv[0], run_name='__main__')\n")

    def read():
        args = [str(F.ROOT / "read_cube.py"), "--session", str(take["session"]), "--rig", str(take["rig"]),
                "--stereo", str(take["stereo"]), "--layout", str(take["layout"]["right"]), "--out",
                str(take["take"]), "--force"]
        got = subprocess.run([sys.executable, "-c", spy, str(F.ROOT), *args], capture_output=True, text=True)
        assert got.returncode == 0, got.stderr[-1500:]
        assert "OPENED" not in got.stderr, got.stderr[-1500:]
        return (take["take"] / "cube.csv").read_bytes(), (take["take"] / "cube.json").read_bytes()

    with_vive = read()
    shutil.move(take["take"] / "vive", tmp_path / "away")
    assert read() == with_vive
    assert with_vive[0].count(b",ok,") > 50
