# Sparse reader: in each key-picture group only the first 6 pictures are decoded; pictures 0 and 5 are used.
import sys, re, mmap, pickle, time, subprocess, threading, numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import solve_view as sv, cv2, calib_camera as cc
from vb import ego, rig as R
from vb.board import make_board
cv2.setNumThreads(1)
N, USE, SIZE = 6, (0, 5), 3840 * 1200

def sparse(video):
    """yield (picture number, picture 1200x3840)"""
    f = open(video, "rb"); m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    starts = [x.start() for x in re.finditer(b"\x00\x00\x01", m)] + [len(m)]
    keep, numbers, pic, group, head = [], [], -1, 0, True
    for a, b in zip(starts, starts[1:]):
        kind = (m[a + 3] >> 1) & 63
        if kind < 32:
            if m[a + 5] & 0x80:
                pic += 1; group = 0 if 16 <= kind <= 21 else group + 1
                if group < N: numbers.append((pic, group))
            if group < N: keep.append((a, b))
        elif kind in (32, 33, 34): keep.append((a, b))
    total = pic + 1
    p = subprocess.Popen(["/usr/bin/ffmpeg", "-v", "error", "-threads", "3", "-f", "hevc", "-i", "pipe:0", "-vsync", "0",
                          "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    def feed():
        for a, b in keep: p.stdin.write(m[a:b])
        p.stdin.close()
    threading.Thread(target=feed, daemon=True).start()
    for n, g in numbers:
        buf = bytearray(SIZE)
        if p.stdout.readinto(buf) != SIZE: raise SystemExit(f"decoder ended early at picture {n}")
        if g in USE: yield n, total, np.frombuffer(buf, np.uint8).reshape(1200, 3840)
    if p.stdout.read(1): raise SystemExit("decoder gave more pictures than expected")

if __name__ == "__main__":
    name, out, board = sys.argv[1], Path(sys.argv[2]), sys.argv[3] == "board"
    t0 = time.time(); rig = R.load_rig(sv.PROJECT / "rig.json"); ids = set(rig.ids())
    d = sorted((sv.PROJECT / "takes" / name / "camera").glob("S_*"))[-1]; st = sv.ego_nominal(d)
    s = ego.EgoSession(d, st)
    meta = np.genfromtxt(d / "h265_frame_meta.csv", delimiter=",", names=True, dtype=None, encoding=None)
    pts = np.full(s.pictures, np.nan); pts[meta["video_frame"].astype(int)] = meta["frame_pts_us"]
    off = np.nanmedian(np.where(np.isfinite(s.t_us), s.t_us - pts, np.nan))
    b = make_board(30.0, 22.0); objp = cc.corner_points(b); local = threading.local()
    def work(a):
        v, img = a; l, r = img[:, :1920].copy(), img[:, 1920:].copy(); view = None
        if board:
            if not hasattr(local, "det"): local.det = cv2.aruco.CharucoDetector(b)
            eyes = [cc.find_corners(local.det, g, 8) for g in (l, r)]
            if any(e is not None for e in eyes):
                w = cc.View(int(v), eyes)
                w.sharp = float(np.mean([cc.sharpness(g, e[1]) for g, e in zip((l, r), eyes) if e is not None]))
                w.R = cc.board_rotation(w, objp, st); view = vars(w)
        return (float(pts[v] + off), sv.picture((rig.dictionary, ids), l, r)), view
    rows, views, todo = [], [], []
    with ThreadPoolExecutor(3) as ex:
        for v, total, img in sparse(d / "video.h265"):
            assert total == s.pictures, (total, s.pictures)
            todo.append(ex.submit(work, (v, img)))
            if len(todo) > 6: x = todo.pop(0).result(); rows.append(x[0]); views.append(x[1])
        for f in todo: x = f.result(); rows.append(x[0]); views.append(x[1])
    (out / f"px_{name}.pkl").write_bytes(pickle.dumps(rows))
    if board: (out / f"all_{name}.pkl").write_bytes(pickle.dumps([v for v in views if v]))
    print(f"{name}: {len(rows)} pictures, board in {sum(v is not None for v in views)}, {time.time()-t0:.0f} s", flush=True)
