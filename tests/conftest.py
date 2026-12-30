"""Shared pytest settings. Keep this small: every test file of every agent uses it."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2  # noqa: E402
import pytest  # noqa: E402

cv2.setNumThreads(2)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# names and folders of our own recordings; ignored by git, so the repository names none
LOCAL = Path(__file__).resolve().parent / "local_recordings.json"


def _local() -> dict:
    return json.loads(LOCAL.read_text()) if LOCAL.exists() else {}


def pytest_addoption(parser):
    parser.addoption("--data-root", default=os.environ.get("VIVE_BENCHMARK_DATA") or _local().get("data_root"),
                     help="folder with the real recordings (default: VIVE_BENCHMARK_DATA, then "
                          "tests/local_recordings.json)")


def pytest_configure(config):
    config.addinivalue_line("markers", "video: makes or reads a video; slower")


@pytest.fixture
def real_data(request):
    """real_data(key) -> (the entry of local_recordings.json, its folder as a Path); skips the
    test if the file, the entry or the folder is not on this computer."""
    def get(key: str) -> tuple:
        entry = _local().get(key)
        if not isinstance(entry, dict):
            pytest.skip(f"no real recording: add '{key}' to {LOCAL.name}")
        root = request.config.getoption("--data-root")
        if not root or not (Path(root) / entry["folder"]).exists():
            pytest.skip(f"real recording not on this computer: '{key}'")
        return entry, Path(root) / entry["folder"]
    return get
