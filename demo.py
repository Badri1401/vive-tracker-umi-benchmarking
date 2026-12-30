#!/usr/bin/env python
"""The whole chain on MADE-UP recordings, for a person without any hardware.

It makes five recordings with a known answer (tests/fake.py), then runs the same scripts with the same
commands as the guide: sync.py, calib_offsets.py, compare.py, make_urdf.py. At the end it shows what
the scripts found next to the known answer. Nothing here is a measurement of a real gripper.

Example:
  python demo.py --out demo_out          (add --video to also read one short drawn video)
"""
from __future__ import annotations

import argparse
import csv
import json
import shlex
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "tests"))
import fake  # noqa: E402  (the made-up recordings; it imports nothing from vb/)

from vb import geom  # noqa: E402
from vb.stop import Stop, run_main  # noqa: E402

MARK = "MADE-UP DATA, NOT A MEASUREMENT"
README = f"""{MARK}

Everything in this folder was made by demo.py from computer-made recordings whose true answer is known.
It shows that the software runs and what its files look like. It says nothing about how well a real
gripper, camera or Vive tracker works.

report.html        the report, as you would get it from a real run
poses.csv          one row for each picture and hand
umi_v11_*_vive.urdf   gripper model with the tracker and cube frames
rig.json, takes/, sessions/, calib/   the made-up inputs
truth/             the true answer of each made-up recording
"""

# name of the take, kind of recording, hands, seed, what it is
TAKES = [
    ("calib_right", "poses30", "right", 1, "30 still poses with the right gripper, to solve from"),
    ("calib_left", "poses30", "left", 2, "30 still poses with the left gripper, to solve from"),
    ("test_right", "test20", "right", 3, "20 other poses, right, to test the answer"),
    ("test_left", "test20", "left", 4, "20 other poses, left, to test the answer"),
    ("slow_right_1", "task", "right", 5, "60 s of free movement, right: the benchmark take"),
]
STATIONS = 2


def say(number: int, total: int, text: str) -> None:
    tqdm.write(f"\n[{number}/{total}] {text}", file=sys.stdout)
    sys.stdout.flush()


def prepare(out: Path, force: bool) -> None:
    """An empty folder that is clearly marked. Only a folder of an earlier demo is ever deleted."""
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        note = out / "README.txt"
        ours = note.is_file() and note.read_text(errors="replace").startswith(MARK)
        if not (force and ours):
            why = "Add --force to make it again." if ours else "It was not made by demo.py, so it stays."
            raise Stop("exists", f"{out} exists already. Give another --out. {why}")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "README.txt").write_text(README)


def make_takes(out: Path) -> dict:
    """The made-up recordings. A thread redraws the bar, because one take takes several seconds."""
    takes = {}
    with tqdm(total=len(TAKES), desc="making recordings", unit="take", file=sys.stderr) as bar:
        stop = threading.Event()

        def tick():
            while not stop.wait(0.5):
                bar.refresh()

        thread = threading.Thread(target=tick, daemon=True)
        thread.start()
        try:
            for name, kind, hand, seed, words in TAKES:
                tqdm.write(f"  takes/{name}: {words}", file=sys.stdout)
                takes[name] = fake.build(out, kind, hands=(hand,), stations=STATIONS, seed=seed, name=name)
                bar.update(1)
        finally:
            stop.set()
            thread.join()
    return takes


def run(out: Path, script: str, *args: str) -> None:
    """One real script, started inside the demo folder, so that the paths read as in the guide."""
    print("  $ python " + shlex.join([script, *args]), flush=True)
    code = subprocess.run([sys.executable, str(HERE / script), *args], cwd=out).returncode
    if code:
        raise Stop("demo_step", f"{script} ended with code {code}, see its message above. The demo stops here; "
                                f"what was made so far is in {out}.")


RED_NOTE = ('Red lines "distance check not in cube.json" are expected here: these recordings skip the picture '
            'reading,\nwhich writes that check. On a real run they must not appear.')


BOX = (f"<div style='border:4px solid #b00020;background:#fff0f0;color:#b00020;font:bold 1.5em sans-serif;"
       f"padding:.8em;margin-bottom:1em'>{MARK}<br><span style='font-size:.7em'>Made by demo.py from computer-made "
       "recordings. It says nothing about a real gripper, camera or Vive tracker.</span></div>")


def mark_report(report: Path) -> None:
    """A report can be passed on without README.txt, so it says itself that it is made up."""
    page = report.read_text()
    if "</style>" not in page:
        raise Stop("demo_step", f"{report} does not look as expected, so it could not be marked as made up. "
                                "Do not pass it on.")
    report.write_text(page.replace("</style>", "</style>" + BOX, 1))


def next_to_truth(out: Path, takes: dict) -> list:
    """What the scripts found, beside the known answer of the made-up recordings."""
    stand = json.loads((out / "calib" / "stand.json").read_text())
    truth = {name: json.loads(Path(t["truth"]).read_text()) for name, t in takes.items()}
    lines = ["Found by the scripts, compared with the known true answer:"]
    for hand, found in stand["T_G_Q"].items():
        m, rad = geom.pose_error(np.array(truth["calib_right"]["T_G_Q"][hand]), np.array(found))
        lines.append(f"  where the {hand} tracker sits on the cube: off by {1000 * m:.2f} mm, "
                     f"{np.degrees(rad):.2f} deg")
    m, rad = geom.pose_error(np.array(truth["calib_right"]["T_W_C"]), np.array(stand["T_W_C"]))
    lines.append(f"  where the camera stands: off by {1000 * m:.2f} mm, {np.degrees(rad):.2f} deg")

    bench = truth["slow_right_1"]
    pictures, T_Q_B = bench["pictures"], np.array(bench["T_Q_B"])
    errors = []
    with open(out / "poses.csv", newline="") as f:
        for row in csv.DictReader(f):
            if row["segment"] != "task" or row["source"] != "cube":
                continue
            k = int(row["video_frame"])
            base = np.array(pictures["T_W_C_t"][k]) @ np.array(pictures["T_C_Q"][row["hand"]][k]) @ T_Q_B
            errors.append(1000 * np.linalg.norm(base[:3, 3] - [float(row[c]) for c in "xyz"]))
    if errors:
        lines.append(f"  gripper position from the cube in the benchmark take ({len(errors)} pictures): "
                     f"typical {np.median(errors):.2f} mm from the truth, 9 of 10 below "
                     f"{np.percentile(errors, 90):.2f} mm")
    return lines


def read_drawn_video(out: Path) -> None:
    """A short drawn recording, so that the marker reading itself runs once too."""
    fake.build(out, "clip", hands=("right",), stations=STATIONS, seed=6, name="clip_right", output="video",
               seconds=12)
    run(out, "process_take.py", "--take", "takes/clip_right", "--session", "sessions/clip_right-decrypted",
        "--stage", "stand", "--no-sync", "--rig", "rig.json", "--calib", "calib")


def demo(out: Path, video: bool) -> None:
    total = 6 if video else 5
    print(f"{MARK}. No camera, tracker or gripper is used.\nFolder: {out}")

    say(1, total, "Making five made-up recordings, each with a known true answer (camera on a stand, "
                  f"{STATIONS} base stations).\n  The camera calibration and the marker places are given, so "
                  "calib_camera.py and cube_layout.py are not run.")
    takes = make_takes(out)

    say(2, total, "Matching the camera clock and the Vive clock of each recording, from the wrist twists.")
    for name, *_ in TAKES:
        run(out, "sync.py", "--take", f"takes/{name}", "--stage", "stand")

    say(3, total, "Finding where the camera stands and where each tracker sits on its cube, from still poses.")
    run(out, "calib_offsets.py", "--stage", "stand", "--fit", "takes/calib_right", "takes/calib_left",
        "--test", "takes/test_right", "takes/test_left", "--expected-fit", "30", "30",
        "--expected-test", "20", "20", "--out", "calib/stand.json")

    say(4, total, "Comparing cube and Vive on the benchmark take: this writes report.html and poses.csv.")
    run(out, "compare.py", "--calib", "calib/stand.json", "--take", "takes/slow_right_1", "--out", ".")
    mark_report(out / "report.html")

    say(5, total, "Putting the tracker, cube and camera frames into the gripper model (URDF).")
    run(out, "make_urdf.py", "--calib", "calib/stand.json", "--out", ".")

    if video:
        say(6, total, "Drawing a 12 s video and reading the markers in it. This is slow.")
        read_drawn_video(out)

    answer = "\n".join(next_to_truth(out, takes))
    (out / "README.txt").write_text(f"{README}\n{RED_NOTE}\n\n{answer}\n")
    print(f"\n{RED_NOTE}\n\n{answer}\n\nDone. {MARK}.\nReport: {out / 'report.html'}\nPositions: {out / 'poses.csv'}")
    for urdf in sorted(out.glob("*.urdf")):
        print(f"Model: {urdf}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=f"Run the whole chain on made-up recordings ({MARK}). Example: python demo.py --out demo_out")
    ap.add_argument("--out", default="demo_out", help="folder for everything (default: demo_out)")
    ap.add_argument("--force", action="store_true", help="delete an earlier demo folder and make it again")
    ap.add_argument("--video", action="store_true", help="also draw and read one short video (slower)")

    def go() -> int:
        args = ap.parse_args(argv)
        out = Path(args.out).resolve()
        prepare(out, args.force)
        demo(out, args.video)
        return 0

    return run_main(go)


if __name__ == "__main__":
    sys.exit(main())
