"""Shared by the planted-fault tests (SPEC 6): run a real script, check the STOP and that no result
was written, and note one line of the table. `FAULT_TABLE=<file>` collects the lines of a run."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake  # noqa: E402

BOTH = ("right", "left")


def run(script: str, *args, cwd=None, env=None) -> tuple:
    """(exit code, stdout + stderr) of one script, started as a user starts it."""
    result = subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], cwd=cwd, capture_output=True,
                            text=True, timeout=300,
                            env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", **(env or {})})
    return result.returncode, result.stdout + result.stderr


def note(row: str, script: str, expected: str, got: str) -> None:
    line = f"{row} | {script} | {expected} | {got}"
    print(line)
    if os.environ.get("FAULT_TABLE"):
        with open(os.environ["FAULT_TABLE"], "a") as f:
            f.write(line + "\n")


def stops(row: str, script: str, codes, result: tuple, no_files=()) -> str:
    """The script must end with STOP [one of codes], exit code 2 and without its result files."""
    code, text = result
    codes = (codes,) if isinstance(codes, str) else codes
    found = [c for c in codes if f"STOP [{c}]" in text]
    left = [str(p) for p in no_files if Path(p).exists()]
    good = code == 2 and found and not left
    stop_lines = [x.strip() for x in text.splitlines() if "STOP [" in x]
    got = found[0] if good else f"WRONG: exit {code}, {stop_lines[-1:] or text.strip()[-150:]}, left {left}"
    note(row, script, " or ".join(codes), got)
    assert good, f"{row}: {got}\n{text[-1500:]}"
    return text


def passes(row: str, script: str, expected: str, result: tuple, words=(), exit_code: int = 0) -> str:
    code, text = result
    missing = [w for w in words if w not in text]
    good = code == exit_code and not missing
    note(row, script, expected, expected if good else f"WRONG: exit {code}, missing {missing}, {text.strip()[-200:]}")
    assert good, f"{row}: exit {code}, missing {missing}\n{text[-1500:]}"
    return text


def sync(take: dict, stage: str = "stand") -> tuple:
    return run("sync.py", "--take", take["take"], "--stage", stage, "--rig", take["rig"])


def synced(root, kind: str, name: str, stage: str = "stand", **kw) -> dict:
    """A made-up take with its sync.json."""
    kw.setdefault("hands", BOTH)
    take = fake.build(root, kind, name=name, stage=stage, **kw)
    code, text = sync(take, stage)
    assert code == 0, f"sync of {name}:\n{text[-1500:]}"
    return take


_shared: dict = {}


def good_takes(tmp_path_factory) -> dict:
    """calib, test and bench take of one faultless set-up, made once for all files of a test run."""
    if not _shared:
        root = tmp_path_factory.mktemp("good")
        _shared["root"] = root
        _shared["calib"] = synced(root, "poses30", "calib", seed=1)
        _shared["test"] = synced(root, "test20", "test", seed=2)
    if "bench" not in _shared:
        _shared["bench"] = synced(_shared["root"], "home", "bench", seed=3, seconds=30)
    return _shared


def copy_take(take: dict, name: str) -> Path:
    """The take folder under a new name, to change its files by hand."""
    out = take["take"].parent / name
    shutil.copytree(take["take"], out)
    return out
