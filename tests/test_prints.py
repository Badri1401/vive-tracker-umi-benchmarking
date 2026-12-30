"""make_prints.py (SPEC 5.1): the real PDFs are built once into a temporary folder; planted print
faults must make the read-back refuse."""
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

import make_prints as mp
from vb.stop import Stop

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("prints")
    mp.build(out)
    return out


@pytest.fixture(scope="module")
def glossy():
    return mp.load_glossy()


def test_files(built):
    for name in ("prints/charuco_A3.pdf", "prints/charuco_A4.pdf", "prints/PRINT_A4_glossy.pdf", "MARKERS.md"):
        assert (built / name).stat().st_size > 1000
    assert sorted(os.listdir(built / "prints")) == ["PRINT_A4_glossy.pdf", "charuco_A3.pdf", "charuco_A4.pdf"]


def test_a4_board_is_page_2_of_the_checked_sheet(built):
    """not drawn a second way: same pixels as page 2 of the sheet in the project"""
    old = mp.render(ROOT / "prints" / "PRINT_A4_glossy.pdf")
    new = mp.render(built / "prints" / "charuco_A4.pdf")
    assert len(new) == 1 and np.array_equal(new[0], old[1])
    again = mp.render(built / "prints" / "PRINT_A4_glossy.pdf")
    assert all(np.array_equal(a, b) for a, b in zip(again, old))


def test_boards_against_opencv(built):
    """the middle of every marker cell and margin on the page has the colour OpenCV itself draws
    there, with the page turned back by 90 degrees"""
    for name, sq, mk, (mx, my) in (("A3", 45, 33, (13.5, 30)), ("A4", 30, 22, (15, 28.5))):
        page = mp.render(built / "prints" / f"charuco_{name}.pdf")[0]
        board = cv2.aruco.CharucoBoard((8, 6), sq, mk, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))
        k = 20                                              # pixels per mm of the ideal picture
        ideal = board.generateImage((8 * sq * k, 6 * sq * k))
        gap = (sq - mk) / 2
        inside = [gap / 2] + [gap + (i + 0.5) * mk / 7 for i in range(7)] + [sq - gap / 2]
        xs = np.array([q * sq + d for q in range(8) for d in inside])
        ys = np.array([r * sq + d for r in range(6) for d in inside])
        X, Y = np.meshgrid(xs, ys)                          # board mm: x right, y down
        want = ideal[(Y * k).astype(int), (X * k).astype(int)] > 127
        px = mp.DPI / 25.4                                  # upright page: turned clockwise
        got = page[((my + X) * px).astype(int), ((mx + 6 * sq - Y) * px).astype(int)] > 127
        assert int((want != got).sum()) == 0, name


def test_markers_md(built):
    text = (built / "MARKERS.md").read_text()
    for row in ("| right | `cube_left` | inner | 20 |", "| left | `cube_right` | inner | 23 |",
                "| right | `cube_right` | outer | 26 |", "| 28 | nowhere |", "| 17, 18, 37, 48, 49 |"):
        assert row in text, row
    top = next(x for x in text.splitlines() if "| `cube_top` | top | 22 |" in x)
    under = next(x for x in text.splitlines() if "| `cube_under` | under | 29 |" in x)
    side = next(x for x in text.splitlines() if "| `cube_back` | back | 21 |" in x)
    assert top.endswith("| fingertips |") and side.endswith("| up |") and "backwards" in under


def test_exists(built):
    with pytest.raises(Stop) as stop:
        mp.build(built)
    assert stop.value.code == "exists"
    sheet = (built / "prints" / "PRINT_A4_glossy.pdf").read_bytes()
    mp.build(built, force=True)
    assert (built / "prints" / "PRINT_A4_glossy.pdf").read_bytes() == sheet   # never redrawn


def test_exit_code(built):
    run = subprocess.run([str(ROOT / ".venv/bin/python"), str(ROOT / "make_prints.py"), "--out", str(built)],
                         capture_output=True, text=True)
    assert run.returncode == 2 and "STOP [exists]" in run.stderr


@pytest.mark.parametrize("fault", ["scaled", "stretched_x", "wrong_id", "twice"])
def test_read_back_refuses_a_bad_sticker_sheet(built, glossy, fault, tmp_path):
    page = mp.render(built / "prints" / "PRINT_A4_glossy.pdf")[0]
    truth = mp.draw_glossy(glossy, tmp_path / "s.pdf")
    mp.check_sheet(page, glossy, truth)
    bad = page.copy()
    if fault in ("scaled", "stretched_x"):      # a printer or export at 99.5 %
        bad = cv2.resize(page, None, fx=0.995, fy=0.995 if fault == "scaled" else 1.0)
        with pytest.raises(mp.ReadBackError):
            mp.check_bars(bad, "sheet")
    else:
        px = mp.DPI / 25.4
        cell = lambda i: (slice(int((297 - truth[i][1] - 40) * px), int((297 - truth[i][1] + 2) * px)),
                          slice(int((truth[i][0] - 2) * px), int((truth[i][0] + 40) * px)))
        bad[cell(20)] = page[cell(21)]
        if fault == "wrong_id":
            bad[cell(21)] = page[cell(20)]      # two stickers exchanged: each ID once, wrong places
    with pytest.raises(mp.ReadBackError):
        mp.check_sheet(bad, glossy, truth)


def test_read_back_refuses_a_bad_board(built, glossy):
    page = mp.render(built / "prints" / "charuco_A4.pdf")[0]
    mp.check_board(page, glossy, 30, 22)
    for bad in (cv2.resize(page, None, fx=0.99, fy=0.99), cv2.resize(page, None, fx=1.0, fy=1.01),
                cv2.flip(page, 1)):
        with pytest.raises(mp.ReadBackError):
            mp.check_board(bad, glossy, 30, 22)


def test_nothing_is_written_when_the_read_back_fails(tmp_path, monkeypatch):
    def refuse(*a):
        raise mp.ReadBackError("planted")
    monkeypatch.setattr(mp, "check_board", refuse)
    assert mp.main(["--out", str(tmp_path)]) == 1
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []
