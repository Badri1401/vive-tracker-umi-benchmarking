"""The camera calibration boards as PDF, read back, and MARKERS.md. SPEC 5.1.

Writes prints/charuco_A3.pdf, prints/charuco_A4.pdf and MARKERS.md. The A4 board is page 2 of
prints/PRINT_A4_glossy.pdf, drawn by the same code (prints/make_a4_glossy.py). That sheet (page 1
= the ten cube stickers) is only drawn if it is missing; it is always read back. Nothing is written
unless every read-back passes.

Example:
  python make_prints.py
"""
import argparse
import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import cv2
import numpy as np
from reportlab.lib.pagesizes import A3
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from vb.board import find_board_corners, make_board
from vb.stop import Stop, run_main

HERE = Path(__file__).resolve().parent
DPI = 300                    # SPEC 5.1
PRINT_TOL_MM = 0.1           # SPEC 5.1 "sizes (limit 0.1 mm)"; not in vb/limits.py yet
BOARD_IDS = list(range(24))
GLOSSY_NAME = "PRINT_A4_glossy.pdf"
A3_BOARD = (45.0, 33.0)      # square, marker, mm (SPEC 5.1)

# Bars of each PDF page: (x, y of the lower / left end, length, upright), mm from the lower left.
# They say where to look; the length is measured on the page.
BARS = {"sheet": [(98, 48, 200, True), (30, 11, 150, False)],
        "A4": [(30, 11, 150, False), (8, 48.5, 200, True)],
        "A3": [(48.5, 11, 200, False), (7, 110, 200, True)]}


def load_glossy() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("make_a4_glossy", HERE / "prints" / "make_a4_glossy.py")
    module = importlib.util.module_from_spec(spec)
    keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True      # no __pycache__ in prints/
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = keep
    return module


class OnePage:
    """A reportlab canvas that keeps only one of the pages a drawing function makes, so that the
    A4 board comes from make_a4_glossy.draw() itself."""

    def __init__(self, path: str, keep: int, pagesize: tuple):
        self._real, self._keep, self._page = canvas.Canvas(path, pagesize=pagesize), keep, 0

    def __getattr__(self, name):
        method = getattr(self._real, name)
        return method if self._page == self._keep else (lambda *a, **k: None)

    def showPage(self):
        if self._page == self._keep:
            self._real.showPage()
        self._page += 1

    def save(self):
        self._real.save()


def draw_glossy(glossy, out: Path, only_page=None) -> dict:
    """glossy.draw() into `out`; only_page 0 or 1 keeps one page. Returns where each ID of
    page 1 is: ID -> (x, y of the lower left corner, mm)."""
    keep = (glossy.OUT, glossy.canvas)
    glossy.OUT = str(out)
    if only_page is not None:
        glossy.canvas = types.SimpleNamespace(Canvas=lambda path, pagesize: OnePage(path, only_page, pagesize))
    try:
        truth, _ = glossy.draw()
    finally:
        glossy.OUT, glossy.canvas = keep
    return truth


def draw_a3(glossy, out: Path) -> None:
    """The A3 board, the same way as page 2 of the A4 sheet: 6 x 8 squares upright on the page
    = the 8 x 6 OpenCV board turned by 90 degrees; markers and bars by the A4 sheet's functions."""
    sq, mk = A3_BOARD
    nx, ny = glossy.NX, glossy.NY                 # 6 x 8 upright
    pw, ph = A3
    page_w, page_h = pw / mm, ph / mm
    c = canvas.Canvas(str(out), pagesize=A3)
    c.setTitle("UMI camera calibration board, A3, print at 100 %")
    bx, by, gap, n = (page_w - nx * sq) / 2, (page_h - ny * sq) / 2, (sq - mk) / 2, 0
    c.saveState()
    c.translate((bx + nx * sq) * mm, (by + ny * sq) * mm)
    c.rotate(-90)
    for r in range(nx):
        for q in range(ny):
            if (r + q) % 2 == 0:
                c.setFillGray(0)
                c.rect(q * sq * mm, -(r + 1) * sq * mm, sq * mm, sq * mm, stroke=0, fill=1)
            else:
                glossy.marker(c, glossy.D5, n, (q * sq + gap) * mm, (-(r + 1) * sq + gap) * mm, mk, 5)
                n += 1
    c.restoreState()
    for x, y, length, upright in BARS["A3"]:
        glossy.bar(c, x * mm, y * mm, length, upright)
    c.setFillGray(0)
    c.setFont("Helvetica", 8)
    c.drawCentredString(page_w / 2 * mm, 7.2 * mm, 'must measure exactly 200 mm.  Bar on the left: 200 mm.  '
                                                   'Print at 100 % on A3, never "fit to page"')
    c.drawCentredString(page_w / 2 * mm, (page_h - 13) * mm,
                        "Camera calibration board: 8 x 6 squares of 45 mm, markers 33 mm, DICT_5X5_100, "
                        "IDs 0 to 23. Glue it flat onto glass or a stiff board")
    c.showPage()
    c.save()


# ------------------------------------------------------------------ read back
class ReadBackError(Exception):
    pass


def need(ok, text: str) -> None:
    if not ok:
        raise ReadBackError(text)


def render(pdf: Path) -> list:
    with tempfile.TemporaryDirectory() as t:
        subprocess.run(["pdftoppm", "-r", str(DPI), "-gray", str(pdf), t + "/p"], check=True)
        return [cv2.imread(f"{t}/{f}", cv2.IMREAD_GRAYSCALE) for f in sorted(os.listdir(t))]


def find_markers(page: np.ndarray, dictionary) -> list:
    """(ID, corners in mm from the upper left of the page) of every marker on the page."""
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    p.adaptiveThreshWinSizeMax = 103
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary, p).detectMarkers(page)
    if ids is None:
        return []
    # pixel centres are at whole numbers in OpenCV, the page edge is half a pixel before them
    return [(int(i), (q[0] + 0.5) * 25.4 / DPI) for i, q in zip(ids.ravel(), corners)]


def bar_length_mm(page: np.ndarray, bar: tuple) -> float:
    """Distance between the two end ticks of one bar, on a line 1.2 mm beside the bar."""
    x, y, length, upright = bar
    px = DPI / 25.4
    img = page if not upright else cv2.rotate(page, cv2.ROTATE_90_CLOCKWISE)
    if not upright:
        row, start = img.shape[0] - (y + 1.2) * px, x * px
    else:   # turned clockwise: up on the page becomes right, left becomes up
        row, start = (x - 1.2) * px, y * px
    line = 255.0 - img[int(round(row))].astype(float)
    ends = []
    for guess in (start, start + length * px):
        a, b = int(guess - 3 * px), int(guess + 3 * px)
        need(0 <= a and b <= len(line), "a bar is off the page")
        part = np.where(line[a:b] > 60, line[a:b], 0)
        need(part.sum() > 0, f"end tick of the {length} mm bar not found")
        ends.append(a + float((np.arange(len(part)) * part).sum() / part.sum()))
    return (ends[1] - ends[0]) / px


def check_bars(page: np.ndarray, name: str) -> list:
    out = []
    for bar in BARS[name]:
        got = bar_length_mm(page, bar)
        need(abs(got - bar[2]) <= PRINT_TOL_MM, f"{name}: the {bar[2]} mm bar is {got:.2f} mm")
        out.append((bar[2], "y" if bar[3] else "x", got))
    return out


def check_sheet(page: np.ndarray, glossy, truth: dict) -> dict:
    """Page 1 of the sticker sheet: each cube ID once, upright, 38 mm, at its labelled place."""
    found = find_markers(page, glossy.D4)
    ids = sorted(i for i, _ in found)
    wanted = sorted(i for hand in ("right_gripper", "left_gripper") for i in glossy.IDS[hand].values())
    need(ids == wanted and ids == sorted(truth), f"sticker sheet has IDs {ids}, the frames file has {wanted}")
    page_h = page.shape[0] * 25.4 / DPI
    sizes = {}
    for i, q in found:
        sides = np.linalg.norm(q - np.roll(q, 1, 0), axis=1)
        need(np.abs(sides - glossy.SIDE).max() <= PRINT_TOL_MM,
             f"ID {i}: sides {sides.min():.2f} to {sides.max():.2f} mm, wanted {glossy.SIDE}")
        # the order of the corners also proves that the marker is upright and not mirrored
        x, y, s = truth[i][0], page_h - truth[i][1] - glossy.SIDE, glossy.SIDE
        square = np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]])
        worst = np.abs(q - square).max()
        need(worst <= 2 * PRINT_TOL_MM, f"ID {i} is not where its label says (corner off by {worst:.2f} mm). "
                                        "The sheet is older than the frames file: delete it and run again.")
        sizes[i] = float(sides.mean())
    return sizes


def check_board(page: np.ndarray, glossy, sq: float, mk: float) -> dict:
    """A board page: IDs 0 to 23 once each, 35 inner corners, square and marker size, not mirrored."""
    board = make_board(sq, mk)
    found = find_markers(page, glossy.D5)
    ids = sorted(i for i, _ in found)
    need(ids == BOARD_IDS, f"board markers are {ids}, wanted 0 to 23, each once")
    sides = np.concatenate([np.linalg.norm(q - np.roll(q, 1, 0), axis=1) for _, q in found])
    need(np.abs(sides - mk).max() <= PRINT_TOL_MM,
         f"board markers are {sides.min():.2f} to {sides.max():.2f} mm, wanted {mk}")
    seen = find_board_corners(cv2.aruco.CharucoDetector(board), page)
    cids, corners = seen if seen is not None else ((), None)
    need(len(cids) == 35, f"{len(cids)} of 35 board corners found")
    w = np.array(board.getChessboardCorners(), np.float64)[cids][:, :2] * 1000     # mm
    o = (corners + 0.5) * 25.4 / DPI
    A = np.c_[w, np.ones(len(w))]
    M = np.linalg.lstsq(A, o, rcond=None)[0].T
    error = float(np.linalg.norm(A @ M.T - o, axis=1).max())
    scale = np.linalg.svd(M[:, :2])[1]
    need(np.linalg.det(M[:, :2]) > 0, "the board is mirrored")
    need(np.abs(sq * scale - sq).max() <= PRINT_TOL_MM,
         f"squares are {sq * scale.min():.3f} to {sq * scale.max():.3f} mm, wanted {sq}")
    need(error <= PRINT_TOL_MM, f"a board corner is {error:.3f} mm from its place")
    return {"square_mm": float(sq * scale.mean()), "marker_mm": float(sides.mean()), "corner_error_mm": error}


# ------------------------------------------------------------------ MARKERS.md
def top_edge(quaternion: list) -> str:
    """Where the top edge of a print points: the y axis of the face frame in base_link
    (y = to the fingertips, z = up)."""
    y = Rotation.from_quat(quaternion).as_matrix()[:, 1]
    if y[2] > 0 and abs(y[2]) >= abs(y[1]):
        return "up"
    return "fingertips" if y[1] > 0 else "backwards, away from the gripper base"


def other_ids_text(spec_file: Path) -> str:
    """The table "All other IDs near the rig" of SPEC section 2, as it stands there."""
    lines = spec_file.read_text().splitlines()
    start = next((i for i, x in enumerate(lines) if x.startswith("**All other IDs near the rig**")), None)
    need(start is not None, f"{spec_file.name} has no 'All other IDs near the rig'")
    table = []
    for line in lines[start + 1:]:
        if line.startswith("|"):
            table.append(line)
        elif table:
            break
    need(len(table) > 2, f"{spec_file.name}: the table of the other IDs is empty")
    return "\n".join(table)


def markers_md(glossy, frames: dict, sizes: dict, boards: dict, bars: dict, spec_file: Path) -> str:
    out = ["# Markers of the rig", "",
           "Written by `make_prints.py` from `design/frames_V11.json` and from the PDFs read back at "
           f"{DPI} dpi. Do not edit. Sizes are those in the PDF, not of your print: measure the print.", "",
           f"## Cube markers ({frames['marker_ids']['dictionary']}), page 1 of `prints/{GLOSSY_NAME}`", "",
           "| Gripper | Face (frame) | Side as the wearer sees it | ID | Black side in the PDF, mm "
           "| Top edge of the print points to |",
           "|---|---|---|---|---|---|"]
    for hand in ("right_gripper", "left_gripper"):
        for face, i in frames["marker_ids"][hand].items():
            name = glossy.side(hand, face).lower()
            edge = top_edge(frames["frames_in_base"][face]["quaternion"])
            out.append(f"| {hand.split('_')[0]} | `{face}` | {name} | {i} | {sizes[i]:.2f} | {edge} |")
    out += ["", "## Calibration boards (DICT_5X5_100, 8 x 6 squares, IDs 0 to 23, 35 inner corners)", "",
            "| PDF | Square, mm | Marker, mm | Bars, mm |", "|---|---|---|---|"]
    for name, b in boards.items():
        text = ", ".join(f"{axis} {got:.2f}" for _, axis, got in bars[name])
        out.append(f"| `prints/charuco_{name}.pdf` | {b['square_mm']:.2f} | {b['marker_mm']:.2f} | {text} |")
    text = ", ".join(f"{axis} {got:.2f}" for _, axis, got in bars["sheet"])
    out += ["", f"Bars of the sticker sheet, mm: {text}.", "",
            "## All other IDs near the rig (SPEC section 2)", "", other_ids_text(spec_file), ""]
    return "\n".join(out)


def build(out: Path, force: bool = False) -> None:
    prints = out / "prints"
    targets = [prints / "charuco_A3.pdf", prints / "charuco_A4.pdf", out / "MARKERS.md"]
    old = [t for t in targets if t.exists()]
    if old and not force:
        raise Stop("exists", f"{old[0]} exists already. Add --force to write it again.")
    glossy = load_glossy()
    frames_dir = HERE / "design" / "frames_V11.json"
    frames = json.loads(frames_dir.read_text())
    prints.mkdir(parents=True, exist_ok=True)
    sheet = prints / GLOSSY_NAME
    bar = tqdm(total=5, desc="prints", unit="step", file=sys.stderr)
    with tempfile.TemporaryDirectory(dir=prints) as t:
        tmp = Path(t)
        truth = draw_glossy(glossy, tmp / "sheet.pdf")     # where each ID belongs today
        if not sheet.exists():
            os.replace(tmp / "sheet.pdf", tmp / GLOSSY_NAME)
        read_sheet = sheet if sheet.exists() else tmp / GLOSSY_NAME
        draw_glossy(glossy, tmp / "charuco_A4.pdf", only_page=1)
        draw_a3(glossy, tmp / "charuco_A3.pdf")
        bar.update()

        pages = render(read_sheet)
        need(len(pages) == 2, f"{read_sheet.name} has {len(pages)} pages, wanted 2")
        sizes = check_sheet(pages[0], glossy, truth)
        bars = {"sheet": check_bars(pages[0], "sheet")}
        check_board(pages[1], glossy, glossy.SQ, glossy.MK)
        check_bars(pages[1], "A4")
        bar.update()

        boards = {}
        for name, (sq, mk) in (("A3", A3_BOARD), ("A4", (glossy.SQ, glossy.MK))):
            pages = render(tmp / f"charuco_{name}.pdf")
            need(len(pages) == 1, f"charuco_{name}.pdf has {len(pages)} pages, wanted 1")
            boards[name] = check_board(pages[0], glossy, sq, mk)
            bars[name] = check_bars(pages[0], name)
            bar.update()

        (tmp / "MARKERS.md").write_text(markers_md(glossy, frames, sizes, boards, bars, HERE / "SPEC.md"))
        if not sheet.exists():
            os.replace(tmp / GLOSSY_NAME, sheet)
        for name in ("charuco_A3.pdf", "charuco_A4.pdf"):
            os.replace(tmp / name, prints / name)
        os.replace(tmp / "MARKERS.md", out / "MARKERS.md")
        bar.update()
    bar.close()

    print(f"sticker sheet: IDs {sorted(sizes)}, each once, sides {min(sizes.values()):.2f} to "
          f"{max(sizes.values()):.2f} mm")
    for name, b in boards.items():
        print(f"board {name}: square {b['square_mm']:.3f} mm, marker {b['marker_mm']:.3f} mm, worst corner "
              f"{b['corner_error_mm']:.3f} mm")
    for name, lines in bars.items():
        print(f"bars {name}: " + ", ".join(f"{n} mm ({axis}) = {got:.2f}" for n, axis, got in lines))
    print("written: " + ", ".join(str(t) for t in targets))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=HERE, help="folder that gets prints/ and MARKERS.md")
    p.add_argument("--force", action="store_true", help="overwrite the two boards and MARKERS.md")
    a = p.parse_args(argv)
    # SPEC? section 6 has no stop code for a failed read-back: message and exit code 1
    try:
        build(a.out, a.force)
    except ReadBackError as error:
        print(f"read-back failed, nothing written: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(run_main(main))
