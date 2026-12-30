"""A4 sheet for a normal printer: page 1 = the ten cube markers (V11 and V13), page 2 = the camera calibration board. Vector drawing.
Faces and IDs come from the V11 frames, sizes from SPEC sections 2 and 5.1. Afterwards the PDF is read back as a picture and every ID, size and board corner is checked.
Run: ../.venv/bin/python make_a4_glossy.py"""
import json, os, subprocess, tempfile
import cv2, numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'PRINT_A4_glossy.pdf'); W, H = A4
IDS = json.load(open(os.path.join(HERE, '../design/frames_V11.json')))['marker_ids']
D4 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50); D5 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
SIDE, CUT = 38.0, 43.6                      # black square, cut size of the V11 recess
SQ, MK, NX, NY = 30.0, 22.0, 6, 8           # board drawn upright: 6 x 8 squares = the 8 x 6 board turned by 90 degrees
NAME = {'cube_back': 'BACK', 'cube_top': 'TOP', 'cube_under': 'UNDER'}

def side(hand, face):
    """inner = the side towards the other hand: left face of the right gripper, right face of the left one"""
    return NAME.get(face) or ('INNER' if (hand[0] == 'r') == (face == 'cube_left') else 'OUTER')

def marker(c, dic, n, x, y, side, bits):
    """black cells as rectangles, tiny overlap to the right so that no white hairline appears"""
    m = cv2.aruco.generateImageMarker(dic, n, bits + 2, borderBits=1); s = side * mm / (bits + 2); c.setFillGray(0)
    for r in range(bits + 2):
        q = 0
        while q < bits + 2:
            if m[r, q]: q += 1; continue
            e = q
            while e < bits + 2 and m[r, e] == 0: e += 1
            down = .04 if r < bits + 1 else 0
            c.rect(x + q * s, y + (bits + 1 - r) * s - down, (e - q) * s, s + down, stroke=0, fill=1); q = e

def bar(c, x, y, length, upright):
    c.setStrokeGray(0); c.setLineWidth(.5); dx, dy = (0, length * mm) if upright else (length * mm, 0); c.line(x, y, x + dx, y + dy)
    for a, b in ((x, y), (x + dx, y + dy)): c.line(a - (2 * mm if upright else 0), b - (0 if upright else 2 * mm), a + (2 * mm if upright else 0), b + (0 if upright else 2 * mm))

def draw():
    c = canvas.Canvas(OUT, pagesize=A4); c.setTitle('UMI cube markers and calibration board, A4, print at 100 %'); truth = {}
    X = (24, 134); y0, pitch = 238.5, 54.0
    for col, hand in enumerate(('right_gripper', 'left_gripper')):
        for k, (face, n) in enumerate(IDS[hand].items()):
            x, y = X[col] * mm, (y0 - k * pitch) * mm; marker(c, D4, n, x, y, SIDE, 4); truth[n] = (X[col], y0 - k * pitch); e = (CUT - SIDE) / 2 * mm; S = SIDE * mm
            c.setStrokeGray(.4); c.setLineWidth(.3)
            for a, sx in ((x - e, -1), (x + S + e, 1)):
                for b, sy in ((y - e, -1), (y + S + e, 1)): c.line(a + sx * 1.5 * mm, b, a + sx * 4 * mm, b); c.line(a, b + sy * 1.5 * mm, a, b + sy * 3.5 * mm)
            c.setFillGray(0); c.setFont('Helvetica-Bold', 8); c.drawCentredString(x + S / 2, y + S + e + 4.6 * mm, f"{hand.split('_')[0].upper()} gripper: {side(hand, face)}, ID {n}")
            c.setFont('Helvetica', 7); c.drawCentredString(x + S / 2, y + S + e + 1.6 * mm, 'this edge away from the base' if face == 'cube_under' else 'this edge towards the fingertips' if face == 'cube_top' else 'this edge up')
    bar(c, 98 * mm, 48 * mm, 200, True); bar(c, 30 * mm, 11 * mm, 150, False); c.setFont('Helvetica', 8)
    c.saveState(); c.translate(102.5 * mm, 148 * mm); c.rotate(90); c.drawCentredString(0, 0, 'must measure exactly 200 mm'); c.restoreState()
    c.drawCentredString(105 * mm, 7.2 * mm, 'must measure exactly 150 mm.  Print at 100 % ("actual size"), never "fit to page"')
    c.showPage()
    bx, by = (210 - NX * SQ) / 2, (297 - NY * SQ) / 2; g = (SQ - MK) / 2; n = 0; pos = {}
    # board as OpenCV draws it: 8 wide, 6 high, first square black. Turned by 90 degrees clockwise onto the upright page.
    b = cv2.aruco.CharucoBoard((8, 6), SQ, MK, D5); b.setLegacyPattern(False)
    c.saveState(); c.translate((bx + NX * SQ) * mm, (by + NY * SQ) * mm); c.rotate(-90)      # origin = upper left corner of the lying board, x along the long side, y up
    for r in range(6):
        for q in range(8):
            if (r + q) % 2 == 0: c.setFillGray(0); c.rect(q * SQ * mm, -(r + 1) * SQ * mm, SQ * mm, SQ * mm, stroke=0, fill=1)
            else: marker(c, D5, n, (q * SQ + g) * mm, (-(r + 1) * SQ + g) * mm, MK, 5); n += 1
    c.restoreState(); bar(c, 30 * mm, 11 * mm, 150, False); bar(c, 8 * mm, 48.5 * mm, 200, True); c.setFillGray(0); c.setFont('Helvetica', 8)
    c.drawCentredString(105 * mm, 7.2 * mm, 'must measure exactly 150 mm.  Bar on the left: 200 mm.  Print at 100 %, never "fit to page"')
    c.drawCentredString(105 * mm, 284 * mm, 'Camera calibration board: 8 x 6 squares of 30 mm, markers 22 mm, DICT_5X5_100, IDs 0 to 23. Glue it flat onto glass or a stiff board')
    c.showPage(); c.save(); return truth, b

def check(truth, board, dpi=600):
    with tempfile.TemporaryDirectory() as t:
        subprocess.run(['pdftoppm', '-r', str(dpi), '-gray', OUT, t + '/p'], check=True); P = [cv2.imread(f'{t}/{f}', 0) for f in sorted(os.listdir(t))]
    assert len(P) == 2; px = dpi / 25.4; p = cv2.aruco.DetectorParameters(); p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX; p.adaptiveThreshWinSizeMax = 103
    cs, ids, _ = cv2.aruco.ArucoDetector(D4, p).detectMarkers(P[0]); got = sorted(ids.ravel().tolist()); assert got == sorted(truth), got
    worst = 0; sizes = []
    for q, n in zip(cs, ids.ravel()):
        q = q[0] / px; s = np.linalg.norm(q - np.roll(q, 1, 0), axis=1); sizes += s.tolist(); tl = np.array([truth[n][0], 297 - truth[n][1] - SIDE]); worst = max(worst, np.abs(q[0] - tl).max())
        assert (q[1] - q[0])[0] > 37 and (q[3] - q[0])[1] > 37, f'ID {n} not upright'
    print(f'page 1: IDs {got}, each once, sides {min(sizes):.2f} to {max(sizes):.2f} mm, places within {worst:.2f} mm')
    small = cv2.resize(P[1], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA); ch, ci, mc, mi = cv2.aruco.CharucoDetector(board).detectBoard(small)
    assert sorted(mi.ravel().tolist()) == list(range(24)) and len(ci) == 35, (len(mi), len(ci))
    w = np.array(board.getChessboardCorners(), np.float64)[ci.ravel()][:, :2]; o = (ch.reshape(-1, 2) / (px / 2)).astype(np.float64); M = np.linalg.lstsq(np.c_[w, np.ones(len(w))], o, rcond=None)[0].T; e = np.linalg.norm(w @ M[:, :2].T + M[:, 2] - o, axis=1).max(); sc = np.linalg.svd(M[:, :2])[1]
    print(f'page 2: markers 0 to 23, 35 corners, scale {sc[1]:.4f} to {sc[0]:.4f}, largest corner error {e:.3f} mm, turn {np.degrees(np.arctan2(M[1, 0], M[0, 0])):.1f} deg, mirrored: {np.linalg.det(M[:, :2]) < 0}')
    assert e < .1 and abs(sc - 1).max() < .002 and np.linalg.det(M[:, :2]) > 0
    ink = [np.argwhere(q < 200) / px for q in P]; print('empty paper edge, mm:', [f'{i[:,1].min():.1f} left {210-i[:,1].max():.1f} right {i[:,0].min():.1f} top {297-i[:,0].max():.1f} bottom' for i in ink])

if __name__ == '__main__': check(*draw()); print(OUT)
