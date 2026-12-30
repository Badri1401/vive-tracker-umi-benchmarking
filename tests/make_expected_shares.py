"""Makes tests/expected_shares.json: the shares a faultless set-up reaches, from the simulation
(SPEC 5.9, main number). Stand stage, 2 base stations, both grippers in every take.

Example (the one that made the file):  python tests/make_expected_shares.py --seeds 1 2 3 4
"""
import argparse
import csv
import json
import shlex
import sys
import tempfile
from pathlib import Path

import numpy as np
from tqdm import tqdm

import faultlib as F

STATIONS = 2


def one_setup(root: Path, seed: int) -> dict:
    """calib and test take, the real calibration, one benchmark take -> share within 2, 5, 10 mm."""
    kw = dict(setup_seed=seed, stations=STATIONS)
    takes = {name: F.synced(root, kind, name, seed=10 * seed + i, **kw)
             for i, (name, kind) in enumerate((("calib", "poses30"), ("test", "test20"), ("bench", "task")))}
    for script, args in (("calib_offsets.py", ["--stage", "stand", "--fit", takes["calib"]["take"], "--test",
                                               takes["test"]["take"], "--expected-fit", 30, "--expected-test", 20,
                                               "--out", root / "calib" / "stand.json"]),
                         ("compare.py", ["--calib", root / "calib" / "stand.json", "--take", takes["bench"]["take"],
                                         "--out", root / "out"])):
        code, text = F.run(script, *args)
        if code:
            sys.exit(f"seed {seed}: {script} ended with {code}\n{text[-1500:]}")
    with open(root / "out" / "poses.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["segment"] == "task" and r["vive_valid"] in ("1", "True", "true")]
    close = [float(r["diff_base_mm"]) if r["diff_base_mm"] and r["cube_status"] in ("ok", "one_marker") else np.inf
             for r in rows]
    return {"seed": seed, "pictures": len(rows), **{str(mm): float(np.mean(np.array(close) < mm)) for mm in (2, 5, 10)}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--out", default=str(Path(__file__).with_name("expected_shares.json")))
    a = ap.parse_args()
    runs = []
    for seed in tqdm(a.seeds, desc="set-ups", unit="set-up"):
        with tempfile.TemporaryDirectory() as tmp:
            runs.append(one_setup(Path(tmp), seed))
    pooled = {str(mm): float(np.average([r[str(mm)] for r in runs], weights=[r["pictures"] for r in runs]))
              for mm in (2, 5, 10)}
    command = "python tests/make_expected_shares.py " + shlex.join(["--seeds", *map(str, a.seeds)])
    Path(a.out).write_text(json.dumps({**pooled, "stage": "stand", "stations": STATIONS, "seeds": a.seeds,
                                       "command": command, "runs": runs}, indent=1) + "\n")
    print(json.dumps(pooled))


if __name__ == "__main__":
    main()
