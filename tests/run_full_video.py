"""One whole chain with drawn videos: pictures -> read_cube -> sync -> calib_offsets -> compare ->
make_urdf. Outside pytest, because drawing takes long. Stand stage, both grippers in every take.

The three takes are drawn at the same time, one process each. A take that is finished (it has its
truth.json) is used again, so a stopped run goes on when you start it again with the same --out.

Example:  python tests/run_full_video.py --out /tmp/full_video
"""
import argparse
import json
import multiprocessing
import os
import shlex
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, wait
from pathlib import Path

from tqdm import tqdm

import faultlib as F

sys.path.insert(0, str(F.ROOT))
import demo  # noqa: E402  (the comparison with the truth and the "made-up" box)

FIT_POSES, TEST_POSES = 22, 10         # calib_offsets.py needs 20 and 90 %: one may be lost in each
# name, kind, seed, extra arguments of fake.build. Waits, homes and twists are fake.py's own.
TAKES = [("calib", "poses30", 1, {"n_poses": FIT_POSES}), ("test", "test20", 2, {"n_poses": TEST_POSES}),
         ("bench", "task", 3, {"seconds": 20})]


def paths(root: Path, name: str) -> dict:
    """Where fake.build puts one take."""
    return {"take": root / "takes" / name, "session": root / "sessions" / f"{name}-decrypted",
            "truth": root / "truth" / name / "truth.json"}


def finished(root: Path, name: str, output: str, kw: dict) -> bool:
    """True if this take is there already, made with the same settings."""
    truth = paths(root, name)["truth"]
    try:
        plan = json.loads(truth.read_text())["plan"]
    except (OSError, ValueError, KeyError):
        return False                   # not there, or cut off while it was written
    if plan["output"] != output or any(plan[k] != v for k, v in kw.items() if k in plan):
        sys.exit(f"{truth.parent} was made with other settings. Give a new --out.")
    return True


def make_take(root: str, name: str, kind: str, seed: int, kw: dict, output: str) -> None:
    """Runs in its own process. fake.py's picture bar is replaced by a small file the parent reads."""
    root = Path(root)
    import cv2

    cv2.setNumThreads(1)
    log = open(root / "logs" / f"{name}.log", "w")
    os.dup2(log.fileno(), 2)           # fake.py's own messages would break the parent's bar
    progress = root / "logs" / f"{name}.progress"

    def counting(items, *args, desc="", **more):
        if not str(desc).startswith("draw"):
            yield from items
            return
        total, last = len(items), 0.0
        for done, item in enumerate(items):
            if time.time() - last > 0.5:
                progress.write_text(f"{done} {total}")
                last = time.time()
            yield item
        progress.write_text(f"{total} {total}")

    F.fake.tqdm = counting
    F.fake.build(root, kind, hands=F.BOTH, seed=seed, name=name, output=output, **kw)


def make_takes(root: Path, output: str) -> None:
    todo = []
    for name, kind, seed, kw in TAKES:
        if finished(root, name, output, kw):
            print(f"take {name}: finished, used again")
            continue
        for key in ("take", "session"):                     # half made by a stopped run
            shutil.rmtree(paths(root, name)[key], ignore_errors=True)
        (root / "logs" / f"{name}.progress").unlink(missing_ok=True)
        todo.append((name, kind, seed, kw))
    if not todo:
        return
    F.fake.write_calib(root, F.fake.Setup(0))               # once, before the processes would race for it
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"                               # the new processes inherit this
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(len(todo), mp_context=spawn) as pool:
        jobs = {pool.submit(make_take, str(root), *take, output): take[0] for take in todo}
        waiting = set(jobs)
        with tqdm(total=None, desc="drawing takes", unit="pic", mininterval=0) as bar:
            while waiting:
                over, waiting = wait(waiting, timeout=1.0)
                for job in over:
                    if job.exception():
                        sys.exit(f"take {jobs[job]} failed: {job.exception()!r}. See {root / 'logs'}. "
                                 "The other takes are still drawn to the end; then "
                                 "start again with the same --out.")
                counts = []
                for name, *_ in todo:
                    try:
                        counts.append(tuple(map(int, (root / "logs" / f"{name}.progress").read_text().split())))
                    except (OSError, ValueError):
                        pass
                counts = [c for c in counts if len(c) == 2]
                if len(counts) == len(todo):                # the total is known once all have started to draw
                    bar.total = sum(total for _, total in counts)
                bar.n = sum(done for done, _ in counts)
                bar.set_postfix_str(f"{len(jobs) - len(waiting)}/{len(jobs)} takes finished", refresh=False)
                bar.refresh()


def run(script: str, *args, allow=(0,)) -> None:
    print("$ python " + shlex.join([script, *map(str, args)]), flush=True)
    code = subprocess.run([sys.executable, str(F.ROOT / script), *map(str, args)]).returncode
    if code not in allow:
        sys.exit(f"{script} ended with code {code}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="a new folder, or that of a stopped run; about 2 GB free space")
    ap.add_argument("--fast", action="store_true", help=argparse.SUPPRESS)  # no pictures: tests this script only
    a = ap.parse_args()
    root, start = Path(a.out).resolve(), time.time()
    (root / "logs").mkdir(parents=True, exist_ok=True)
    make_takes(root, "poses" if a.fast else "video")
    print(f"takes ready after {(time.time() - start) / 60:.1f} min")

    takes = {name: paths(root, name) for name, *_ in TAKES}
    for name, *_ in TAKES:
        if a.fast:
            run("sync.py", "--take", takes[name]["take"], "--stage", "stand", "--rig", root / "rig.json", "--force")
        else:
            run("process_take.py", "--take", takes[name]["take"], "--session", takes[name]["session"], "--stage",
                "stand", "--rig", root / "rig.json", "--calib", root / "calib", "--force")
    calib = root / "calib" / "stand.json"
    run("calib_offsets.py", "--stage", "stand", "--fit", takes["calib"]["take"], "--test", takes["test"]["take"],
        "--expected-fit", FIT_POSES, "--expected-test", TEST_POSES, "--out", calib, "--force",
        allow=(0, 1))                  # 1 = written, but the test poses are over the limits
    run("compare.py", "--calib", calib, "--take", takes["bench"]["take"], "--out", root, "--force")
    demo.mark_report(root / "report.html")
    run("make_urdf.py", "--calib", calib, "--out", root, "--force")

    # next_to_truth looks for demo.py's take names
    print("\n".join(demo.next_to_truth(root, {"calib_right": takes["calib"], "slow_right_1": takes["bench"]})))
    passed = json.loads(calib.read_text())["test"]["passed"]
    print(f"test poses of the calibration passed: {passed}")
    print(f"done in {(time.time() - start) / 60:.0f} min. Report: {root / 'report.html'}")
    if passed is False:
        sys.exit(1)


if __name__ == "__main__":
    main()
