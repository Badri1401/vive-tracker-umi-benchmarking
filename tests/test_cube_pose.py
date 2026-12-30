"""vb.cube_pose on drawn pictures. The drawing uses its own face table (SPEC section 2, typed by
hand) and OpenCV's marker images, not vb/ and not the frames file."""
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from vb import geom
from vb.cube_pose import Found, find_markers, make_detector, marker_corners, solve_cube
from vb.rig import Stereo, load_rig

ROOT = Path(__file__).resolve().parents[1]
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
IDS = (20, 21, 22, 23, 24, 25, 26, 27, 29, 30)
# ID -> (outward normal, top edge of the print, distance from the cube centre in m)
FACES = {}
for back, top, lo, hi, under in ((21, 22, 20, 26, 29), (24, 25, 27, 23, 30)):
    FACES.update({back: ((0, -1, 0), (0, 0, 1), .023), top: ((0, 0, 1), (0, 1, 0), .0226),
                  lo: ((-1, 0, 0), (0, 0, 1), .0226), hi: ((1, 0, 0), (0, 0, 1), .0226),
                  under: ((0, 0, -1), (0, -1, 0), .0226)})

K = np.array([[651.0, 0, 960], [0, 651, 600], [0, 0, 1]])
T_C1_C0 = geom.make(cv2.Rodrigues(np.array([0.002, -0.03, 0.001]))[0], [-0.0606, 0.0002, -0.001])
STEREO = Stereo(K, np.zeros(5), K, np.zeros(5), T_C1_C0, (1920, 1200), "X", "factory", None)


@pytest.fixture(scope="module")
def rig():
    return load_rig(ROOT / "rig.json")


def face_pose(i):
    """T_Q_M from the typed table: z = normal, y = top edge, x = y cross z."""
    n, up, out = (np.array(v, float) if k < 2 else v for k, v in enumerate(FACES[i]))
    return geom.make(np.column_stack([np.cross(up, n), up, n]), out * n)


def square(side, T):
    p = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]]) * side / 2
    return p @ T[:3, :3].T + T[:3, 3]


# ---- conventions ---------------------------------------------------------------------------
@pytest.mark.parametrize("marker_id", IDS)
def test_id_and_corner_order(marker_id):
    img = np.full((400, 400), 255, np.uint8)
    img[80:320, 80:320] = cv2.aruco.generateImageMarker(DICT, marker_id, 240)
    for turns in range(4):                       # np.rot90 turns the print anticlockwise
        c, ids, _ = make_detector().detectMarkers(np.rot90(img, turns).copy())
        assert ids.ravel().tolist() == [marker_id]
        tl = [(80, 80), (80, 320), (320, 320), (320, 80)][turns]   # where the print's top-left went
        assert np.abs(c[0][0][0] - tl).max() < 2
    c = find_markers(img).corners[marker_id]
    assert np.allclose(c, [(80, 80), (320, 80), (320, 320), (80, 320)], atol=2)
    assert marker_corners(0.038).tolist() == [[-.019, .019, 0], [.019, .019, 0], [.019, -.019, 0], [-.019, -.019, 0]]


# ---- drawing a whole cube -------------------------------------------------------------------
def draw(T_C_Q, ids, blur=0.8, gain=0.85, seed=0, ss=4):
    """One eye, 1920 x 1200: white 44 mm pads with the 38 mm markers, only faces towards the lens."""
    rng = np.random.default_rng(seed)
    corners_all = np.vstack([square(.046, T_C_Q @ face_pose(i)) for i in ids])
    uv = corners_all @ K.T
    uv = uv[:, :2] / uv[:, 2:]
    x0, y0 = np.floor(uv.min(0) - 20).astype(int)
    x1, y1 = np.ceil(uv.max(0) + 20).astype(int)
    w, h = x1 - x0, y1 - y0
    big = np.full((h * ss, w * ss), 90, np.float32)
    S = 20                                       # source pixels per mm
    for i in ids:
        T = T_C_Q @ face_pose(i)
        if -T[:3, 2] @ T[:3, 3] / np.linalg.norm(T[:3, 3]) < 0.2:
            continue
        m = cv2.resize(cv2.aruco.generateImageMarker(DICT, i, 120), (38 * S, 38 * S), interpolation=cv2.INTER_NEAREST)
        m = cv2.copyMakeBorder(m, 3 * S, 3 * S, 3 * S, 3 * S, cv2.BORDER_CONSTANT, value=255)
        pad = 44 * S
        dst = square(.044, T) @ K.T
        dst = dst[:, :2] / dst[:, 2:] - [x0, y0]
        dst = dst * ss + (ss - 1) / 2            # pixel centres of the large picture
        src = np.float32([[0, 0], [pad, 0], [pad, pad], [0, pad]]) - 0.5
        H = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
        layer = cv2.warpPerspective(cv2.GaussianBlur(m, (0, 0), 1.5).astype(np.float32), H, (w * ss, h * ss))
        mask = np.zeros(big.shape, np.uint8)
        cv2.fillConvexPoly(mask, np.round(dst).astype(np.int32), 1)
        big[mask > 0] = layer[mask > 0]
    small = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), blur) * gain + 12
    out = np.full((1200, 1920), int(90 * gain + 12), np.uint8)
    out[y0:y1, x0:x1] = np.clip(small + rng.normal(0, 2.0, small.shape), 0, 255).astype(np.uint8)
    return out


def view_of(hand, z, seed):
    """A pose that shows the back face, the top face and one side."""
    rng = np.random.default_rng(seed)
    back_to_lens = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)   # cube y away, z up
    R = Rotation.from_euler("xyz", [25 + rng.uniform(-8, 8), rng.uniform(12, 25) * (1 if seed % 2 else -1),
                                    rng.uniform(-10, 10)], degrees=True).as_matrix() @ back_to_lens
    return geom.make(R, [rng.uniform(-.2, .2) * z, rng.uniform(-.15, .15) * z, z])


def both_eyes(rig, hand, T, **kw):
    ids = rig.ids(hand)
    return [find_markers(draw(P, ids, seed=kw.get("seed", 0) + e, blur=kw.get("blur", 0.8)), ids=ids)
            for e, P in enumerate((T, T_C1_C0 @ T))]


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("blur,max_mm,max_deg", [(0.8, 1.0, 0.4), (1.5, 2.5, 0.9)])
def test_drawn_cube_pose(rig, blur, max_mm, max_deg, seed):
    """The limits of SPEC 8.4 on a hard view: back face about 32 degrees from the view, top and
    side face about 70 degrees. Five sets of 40 random poses and picture noise.

    30 Dec 2026: the mm and degree limits pass in all ten cases. At blur 1.5 some sets have only
    31 to 35 "ok" poses of 40: ArUco finds just one marker in the others."""
    mm, deg, ratio, baselines = [], [], [], []
    for k in range(40):
        z = 0.3 + 0.35 * (k % 10) / 9
        hand = ("right", "left")[(k // 2) % 2]
        T = view_of(hand, z, k + 1000 * seed)
        res = solve_cube(rig, STEREO, hand, *both_eyes(rig, hand, T, blur=blur, seed=10 * k + 100000 * seed))
        if res.status != "ok":                      # a face not detected: no two-marker pose
            continue
        assert res.n_eyes == 2 and res.n_markers >= 2, (res.status, z)
        d, a = geom.pose_error(T, res.T_C_Q)
        mm.append(1000 * d)
        deg.append(np.degrees(a))
        if res.depth_ratio is not None:
            ratio.append(res.depth_ratio)
        assert 0 < res.sigma_mm < 10 and 0 < res.sigma_deg < 5 and res.rms_px < 1.0
        if res.T_left is not None and res.T_right is not None:     # 2 markers in each eye
            baselines.append((res.T_right @ geom.inv(res.T_left))[0, 3])
    print(f"blur {blur} seed {seed}: n {len(mm)}, median {np.median(mm):.2f} mm {np.median(deg):.2f} deg, worst {max(mm):.2f} mm "
          f"{max(deg):.2f} deg, depth ratio median {100 * np.median(ratio):+.2f} %")
    # not in SPEC: how often OpenCV finds two markers on this steep view; accuracy is judged below
    assert len(mm) >= (36 if blur < 1 else 28), len(mm)
    assert np.median(mm) < max_mm and np.median(deg) < max_deg
    assert len(baselines) >= (30 if blur < 1 else 20) and np.median(baselines) == pytest.approx(-0.0606, abs=0.005)
    assert abs(np.median(ratio)) < 0.005


def test_every_face_in_its_place(rig):
    """Each face alone, seen straight on: the pose from the drawn marker must be the true one."""
    for i in IDS:
        hand = rig.hand_of(i)
        M = face_pose(i)
        # camera on the face normal, tilted a little
        T_C_M = geom.make(Rotation.from_euler("xyz", [180 - 20, 15, 0], degrees=True).as_matrix(), [0, 0, 0.3])
        T = T_C_M @ geom.inv(M)
        found = [find_markers(draw(P, [i], seed=e), ids=rig.ids(hand)) for e, P in enumerate((T, T_C1_C0 @ T))]
        res = solve_cube(rig, STEREO, hand, *found)
        assert res.T_C_Q is not None, (i, res.status, res.alt_ratio)
        d, a = geom.pose_error(T, res.T_C_Q)
        assert d < 0.004 and np.degrees(a) < 3, (i, d, a)
        assert res.status == "one_marker"
        one = solve_cube(rig, STEREO, hand, found[0])            # one marker, one eye: never a pose
        assert one.status == "ambiguous" and one.T_C_Q is None


# ---- the fit itself, with exact corners and a distorting lens --------------------------------
D = np.array([0.045, -0.026, 0.0017, 0.0006, 0.0])


def exact(rig, stereo, T_Cam_Q, ids, D_, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    out = Found()
    for i in ids:
        M = face_pose(i)
        p = square(.038, T_Cam_Q @ M)
        uv = cv2.projectPoints(p, np.zeros(3), np.zeros(3), K, D_)[0].reshape(4, 2)
        out.corners[i] = out.raw[i] = uv + rng.normal(0, noise, (4, 2))
    return out


def test_exact_corners_distorted_lens(rig):
    stereo = STEREO._replace(D0=D, D1=D * 0.8)
    T = view_of("right", 0.45, 3)
    left = exact(rig, stereo, T, (21, 22, 26), D)
    right = exact(rig, stereo, T_C1_C0 @ T, (21, 22, 26), D * 0.8)
    for r in (solve_cube(rig, stereo, "right", left, right), solve_cube(rig, stereo, "right", left)):
        d, a = geom.pose_error(T, r.T_C_Q)
        assert d < 1e-7 and a < 1e-6 and r.rms_px < 1e-4 and r.status == "ok"
    both = solve_cube(rig, stereo, "right", left, right)
    assert both.depth_ratio == pytest.approx(0, abs=1e-6)
    # sigma uses the floor of 0.2 px when the fit is exact
    assert 0.05 < both.sigma_mm < 3 and 0.05 < both.sigma_deg < 2
    # a stereo file with the lens turned sideways by 0.1 degree shows in the depth ratio
    turned = stereo._replace(T_C1_C0=geom.make(cv2.Rodrigues(np.array([0, np.radians(0.1), 0]))[0], 0) @ T_C1_C0)
    assert abs(solve_cube(rig, turned, "right", left, right).depth_ratio) > 0.008
    # two markers, one in each eye
    res = solve_cube(rig, stereo, "right", exact(rig, stereo, T, (21,), D),
                     exact(rig, stereo, T_C1_C0 @ T, (22,), D * 0.8))
    assert res.status == "ok" and res.n_markers == 2 and geom.pose_error(T, res.T_C_Q)[0] < 1e-6
    assert res.T_left is None and res.depth_ratio is None


def test_statuses(rig):
    T = view_of("right", 0.45, 1)
    good = exact(rig, STEREO, T, (21, 22), np.zeros(5))
    assert solve_cube(rig, STEREO, "right", Found(), Found()).status == "none"
    assert solve_cube(rig, STEREO, "left", good).status == "none"           # not the left hand's IDs
    noisy = exact(rig, STEREO, T, (21, 22), np.zeros(5), noise=4.0)
    res = solve_cube(rig, STEREO, "right", noisy)
    assert res.status == "high_error" and res.T_C_Q is not None and res.rms_px > 1.0
    good.duplicates.add(20)
    assert solve_cube(rig, STEREO, "right", good).status == "duplicate_id"


def test_unmeasured_markers_only_help_out(rig):
    T = view_of("right", 0.45, 3)
    both = lambda: (exact(rig, STEREO, T, (21, 22, 26), np.zeros(5)),
                    exact(rig, STEREO, T_C1_C0 @ T, (21, 22, 26), np.zeros(5)))
    left, right = both()
    for eye in (left, right):
        eye.how = {21: "own", 22: "own", 26: "median"}
        eye.corners[26] = eye.corners[26] + 3.0                 # a bad marker must not matter
    r = solve_cube(rig, STEREO, "right", left, right)
    assert r.ids == [21, 22] and r.left_out == [26] and r.n_markers == 2 and r.n_eyes == 2
    for pose, true in ((r.T_C_Q, T), (r.T_left, T), (r.T_right, T_C1_C0 @ T)):
        assert geom.pose_error(true, pose)[0] < 1e-6
    assert r.depth_ratio == pytest.approx(0, abs=1e-6)
    # own in one eye each: two IDs together, so the pose drops the rest; alone, an eye keeps all
    left.how, right.how = {21: "own", 22: "median", 26: "median"}, {21: "median", 22: "own", 26: "median"}
    r = solve_cube(rig, STEREO, "right", left, right)
    assert r.ids == [21, 22] and r.left_out == [26] and geom.pose_error(T, r.T_C_Q)[0] < 1e-6
    assert geom.pose_error(T, r.T_left)[0] > 1e-3               # one own marker: all three used
    # one own marker in total: the others help
    left, right = both()
    left.how = right.how = {21: "own", 22: "median", 26: "none"}
    r = solve_cube(rig, STEREO, "right", left, right)
    assert r.ids == [21, 22, 26] and r.left_out == [] and r.n_markers == 3


def test_duplicates_and_filter():
    img = np.full((400, 800), 255, np.uint8)
    for x in (80, 480):
        img[80:320, x:x + 240] = cv2.aruco.generateImageMarker(DICT, 21, 240)
    found = find_markers(img)
    assert found.duplicates == {21} and 21 not in found.corners
    assert find_markers(img, ids=[22]).duplicates == set()
    assert find_markers(np.zeros((100, 100), np.uint8)).corners == {}


# ---- the edge correction, SPEC 8 test 4, drawn single markers ---------------------------------
def single(marker_id, z, tilt, blur, gain, gamma, rng):
    """170 x 170 picture of one sticker (38 mm in 44 mm) on a white body, and its true corners."""
    S, W, ss, f = 20, 170, 6, 651.0
    sheet = SHEETS.get(marker_id)
    if sheet is None:
        m = cv2.resize(cv2.aruco.generateImageMarker(DICT, marker_id, 120), (38 * S, 38 * S),
                       interpolation=cv2.INTER_NEAREST)
        m = cv2.copyMakeBorder(m, 3 * S, 3 * S, 3 * S, 3 * S, cv2.BORDER_CONSTANT, value=255)
        m = cv2.copyMakeBorder(m, 200, 200, 200, 200, cv2.BORDER_CONSTANT, value=235)
        sheet = SHEETS[marker_id] = cv2.GaussianBlur(m, (0, 0), 1.5)
    a = rng.uniform(0, 6.28)
    R = cv2.Rodrigues(np.radians(tilt) * np.array([np.cos(a), np.sin(a), 0]))[0] @ \
        cv2.Rodrigues(np.array([0, 0, rng.uniform(0, 6.28)]))[0]
    C = rng.uniform(-.5, .5, 2) + W / 2
    Kc = np.array([[f, 0, C[0]], [0, f, C[1]], [0, 0, 1.]])
    centre = 200 + 22 * S                                     # sheet pixel edge of the middle
    A = np.array([[1 / S, 0, (.5 - centre) / S], [0, 1 / S, (.5 - centre) / S], [0, 0, 1]])
    H = np.array([[ss, 0, ss / 2 - .5], [0, ss, ss / 2 - .5], [0, 0, 1]]) @ Kc @ np.c_[R[:, 0], R[:, 1], [0, 0, z]] @ A
    o = cv2.warpPerspective(sheet, H, (W * ss, W * ss), flags=cv2.INTER_LINEAR, borderValue=90)
    o = cv2.resize(o, (W, W), interpolation=cv2.INTER_AREA).astype(np.float32)
    o = cv2.GaussianBlur(o, (0, 0), blur) * gain + 12
    o = np.clip(o + rng.normal(0, 2.5, o.shape), 0, 255).astype(np.uint8)
    if gamma != 1:
        o = (255 * (o / 255.) ** (1 / gamma)).astype(np.uint8)
    p = np.array([[-19, 19], [19, 19], [19, -19], [-19, -19]]) * [1, -1]     # image order, y down
    q = (Kc @ (R @ np.c_[p, np.zeros(4)].T + np.array([[0], [0], [z]]))).T
    frame = np.full((420, 420), 90, np.uint8)
    frame[125:125 + W, 125:125 + W] = o
    return frame, q[:, :2] / q[:, 2:] + 125


SHEETS = {}


def side_of(q):
    d1, d2 = q[2] - q[0], q[3] - q[1]
    return np.sqrt(abs(d1[0] * d2[1] - d1[1] * d2[0]) / 2)


def test_edge_correction():
    kinds = (("normal", .7, 1), ("clipped", 1.35, 1), ("gamma", .85, 2.2))
    cases, raw_cases, corrected = {}, {}, {i: [0, 0] for i in IDS}
    for mid in IDS:
        for ki, (name, gain, gamma) in enumerate(kinds):
            for blur in (.6, 1.0, 1.5):
                for z in (300, 450, 650):
                    rng = np.random.default_rng(91000 + mid * 101 + ki * 13 + int(blur * 10) + z)
                    err, raw = [], []
                    for tilt in np.linspace(0, 40, 6):
                        img, q = single(mid, z, tilt, blur, gain, gamma, rng)
                        found = find_markers(img, ids=[mid])
                        if mid not in found.corners:
                            continue                           # not detected at all
                        corrected[mid][1] += 1
                        raw.append(100 * (side_of(found.raw[mid]) / side_of(q) - 1))
                        if found.how[mid] == "own":
                            corrected[mid][0] += 1
                            err.append(100 * (side_of(found.corners[mid]) / side_of(q) - 1))
                    cases[(mid, name, blur, z)] = np.median(err)
                    raw_cases[(mid, name, blur, z)] = np.median(raw)
    values = np.array(list(cases.values()))
    hard = np.array([k[2] == 1.5 and k[3] == 650 for k in cases])
    print(f"as found {min(raw_cases.values()):+.2f} to {max(raw_cases.values()):+.2f} %; corrected "
          f"{values[~hard].min():+.2f} to {values[~hard].max():+.2f} %, at blur 1.5 and 650 mm "
          f"{values[hard].min():+.2f} to {values[hard].max():+.2f} %, median {np.median(values):+.2f} %, "
          f"{len(values)} cases; corrected per ID "
          f"{min(a / b for a, b in corrected.values()):.3f} at worst")
    assert np.isfinite(values).all()
    assert all(found >= 0.9 * 162 and own >= 0.9 * found for own, found in corrected.values()), corrected
    assert np.abs(values[~hard]).max() <= 0.5
    assert np.abs(values[hard]).max() <= 0.8
    assert abs(np.median(values)) <= 0.3


def test_median_shift_for_unmeasurable_marker():
    """A marker without an outer edge on one side gets the shift of the others."""
    img = np.full((400, 800), 255, np.uint8)
    img[80:320, 80:320] = cv2.aruco.generateImageMarker(DICT, 21, 240)
    img[80:320, 480:720] = cv2.aruco.generateImageMarker(DICT, 22, 240)
    img[321:400, 460:740] = 0                                 # black right under marker 22 ...
    img[320:321, 460:740] = 255                               # ... behind one white pixel row
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    found = find_markers(img)
    assert found.how == {21: "own", 22: "median"}, found.how
    assert found.shift_px[22] == pytest.approx(found.shift_px[21])
    alone = find_markers(img[:, 400:])
    assert alone.how == {22: "none"} and np.allclose(alone.corners[22], alone.raw[22])
