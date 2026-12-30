#!/usr/bin/env python
"""One command for each recording (SPEC 5.11): runs read_cube.py and then sync.py with the files of
rig.json and calib/. It calculates nothing of its own, prints both commands and stops at the first stop.

Example:
  python process_take.py --take takes/calib_right --session S_20261230_100000-decrypted --stage stand
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Optional

from read_cube import add_workers_option
from vb.rig import HANDS, load_rig
from vb.stop import Stop, run_main

HERE = Path(__file__).resolve().parent
BOARDS = ("A3", "A4")            # the boards read_cube.py can read


def board_arguments(calib: Path) -> list:
    """--board with the measured sizes that calib_camera.py kept in calib/board.json."""
    path = calib / "board.json"
    if not path.is_file():
        raise Stop("board_missing", f"{path} is missing. Run calib_camera.py first: it keeps the measured "
                                    "board sizes there.")
    try:
        board = json.loads(path.read_text())
        name, square, marker = board["board"], float(board["square_mm"]), float(board["marker_mm"])
        layout = (board["squares_x"], board["squares_y"], board["dictionary"], board["legacy"])
    except (ValueError, KeyError, TypeError) as err:
        raise Stop("board_missing", f"{path} cannot be read ({err}). Run calib_camera.py again.")
    # read_cube.py knows the sizes of our own boards only
    if name not in BOARDS or layout != (8, 6, "DICT_5X5_100", False):
        raise Stop("board_missing", f"{path} describes the board '{name}'. The stand stage needs our own A3 or "
                                    "A4 board on the table and in calib_camera.py.")
    return ["--board", name, "--square-mm", str(square), "--marker-mm", str(marker)]


def stereo_file(rig, calib: Path) -> Path:
    serial = rig.data.get("head", {}).get("camera_serial")
    if not serial:
        raise Stop("rig_field", "head.camera_serial in rig.json is null. Fill in the serial of the head camera.")
    path = calib / f"head_camera_{serial}.json"
    if not path.is_file():
        raise Stop("calibration_not_own", f"{path} is missing. Run calib_camera.py for this camera first.")
    return path


def commands(args) -> list:
    """The command lines, without the Python in front."""
    rig_path, calib, take = Path(args.rig), Path(args.calib), Path(args.take)
    rig = load_rig(rig_path)
    layout = [str(calib / f"cube_{h}.json") for h in HANDS if (calib / f"cube_{h}.json").is_file()]
    read = [str(HERE / "read_cube.py"), "--session", str(args.session), "--rig", str(rig_path),
            "--stereo", str(stereo_file(rig, calib)), "--layout", *(layout or ["cad"]), "--out", str(take)]
    if args.stage == "stand":
        read += board_arguments(calib)
    if args.workers:
        read += ["--workers", str(args.workers)]
    match = [str(HERE / "sync.py"), "--take", str(take), "--stage", args.stage, "--rig", str(rig_path)]
    if args.force:
        read.append("--force")
        match.append("--force")
    return [read] if args.no_sync else [read, match]


def run(command: list) -> int:
    """The child writes straight to the terminal, so its progress bars stay live."""
    return subprocess.run([sys.executable, *command]).returncode


def pose_shares(take: Path) -> Optional[str]:
    """The counts read_cube.py wrote, as a share of all pictures."""
    try:
        counts = json.loads((take / "cube.json").read_text())["counts"]
    except (OSError, ValueError, KeyError):
        return None
    out = []
    for hand, by_status in counts.items():
        total = sum(by_status.values())
        if total:
            posed = by_status.get("ok", 0) + by_status.get("one_marker", 0)
            out.append(f"{hand} {100 * posed / total:.0f} %")
    return "pictures with a cube pose (ok or one marker): " + ", ".join(out) if out else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Read the cubes and match the clocks of one take. Example: python process_take.py "
                    "--take takes/calib_right --session S_20261230_100000-decrypted --stage stand")
    ap.add_argument("--take", required=True, help="take folder; its vive/ comes from log_vive.py")
    ap.add_argument("--session", required=True, help="decrypted session folder of the head camera")
    ap.add_argument("--stage", required=True, choices=("stand", "head"))
    ap.add_argument("--no-sync", action="store_true", help="for takes without twists: layout, ruler, axes")
    ap.add_argument("--rig", default=str(HERE / "rig.json"))
    ap.add_argument("--calib", default=str(HERE / "calib"))
    ap.add_argument("--force", action="store_true", help="make cube.csv and sync.json again")
    add_workers_option(ap)  # handed on to read_cube.py

    def go() -> int:
        args = ap.parse_args(argv)
        todo = commands(args)
        sync_file = Path(args.take) / "sync.json"
        if args.force:
            sync_file.unlink(missing_ok=True)    # an old match does not belong to a new cube.csv
        for number, command in enumerate(todo):
            print("+ python " + shlex.join(command), flush=True)
            code = run(command)
            if number == 0:
                if code:
                    return code
                shares = pose_shares(Path(args.take))
                if shares:
                    print(shares, flush=True)
            else:
                return code
        return 0

    return run_main(go)


if __name__ == "__main__":
    sys.exit(main())
