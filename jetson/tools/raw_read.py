#!/usr/bin/env python3
"""Marker corners from the ORIGINAL camera stream (video.mjpeg), several pictures at a time.
    python raw_read.py TAKE [--step 3] [--jobs 5] [--time 200]
Writes tools/cache/px_TAKE.pkl. --time N instead measures the processing time of N pictures, one at a time.
"""
import argparse, mmap, pickle, sys, time
from multiprocessing import Pool
from pathlib import Path
TOOLS = Path(__file__).resolve().parent; sys.path.insert(0, str(TOOLS))
import numpy as np, cv2, solve_view as sv
from vb import ego, rig as R
cv2.setNumThreads(1)
G = {}

def mapped(path):
    with open(path, "rb") as f: return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

def init(path):
    G["m"] = mapped(path); G["rig"] = R.load_rig(sv.PROJECT / "rig.json")
    cv2.setNumThreads(1)

def one(a):
    v, lo, hi = a; t0 = time.perf_counter()
    img = cv2.imdecode(np.frombuffer(G["m"][lo:hi], np.uint8), cv2.IMREAD_GRAYSCALE); t1 = time.perf_counter()
    if img is None or img.shape != (1200, 3840): return v, None, 0, 0
    r = sv.picture((G["rig"].dictionary, set(G["rig"].ids())), img[:, :1920].copy(), img[:, 1920:].copy())
    return v, r, 1000 * (t1 - t0), 1000 * (time.perf_counter() - t1)

def main():
    p = argparse.ArgumentParser(); p.add_argument("take"); p.add_argument("--step", type=int, default=3)
    p.add_argument("--jobs", type=int, default=5); p.add_argument("--time", type=int)
    p.add_argument("--first", type=int, default=0); p.add_argument("--last", type=int, default=10**9, help="only these pictures"); a = p.parse_args(); t0 = time.time()
    d = sorted((sv.PROJECT / "takes" / a.take / "camera").glob("S_*"))[-1]; path = d / "video.mjpeg"
    idx = TOOLS / "cache" / f"index_{a.take}.npy"
    s = ego.EgoSession(d, sv.ego_nominal(d))
    if idx.exists(): at = np.load(idx)
    else:
        m = mapped(path); m.madvise(mmap.MADV_SEQUENTIAL); at = []; k = m.find(b"\xff\xd8\xff")
        while k >= 0: at.append(k); k = m.find(b"\xff\xd8\xff", k + 20000)
        at = np.array(at + [len(m)]); np.save(idx, at)
    print(f"{len(at)-1} pictures in the stream, {s.pictures} times, index {time.time()-t0:.0f} s", flush=True)
    assert len(at) - 1 == s.pictures
    meta = np.genfromtxt(d / "h265_frame_meta.csv", delimiter=",", names=True, dtype=None, encoding=None)
    pts = np.full(s.pictures, np.nan); pts[meta["video_frame"].astype(int)] = meta["frame_pts_us"]
    off = np.nanmedian(np.where(np.isfinite(s.t_us), s.t_us - pts, np.nan))
    todo = [(v, int(at[v]), int(at[v + 1])) for v in range(a.first, min(s.pictures, a.last), a.step)]
    if a.time:
        init(path); pick = todo[len(todo) // 3:][::max(1, len(todo) // 2 // a.time)][:a.time]; x = np.array([one(t)[2:] for t in pick])
        for n, c in (("unpack picture", x[:, 0]), ("find markers, both eyes", x[:, 1]), ("together", x.sum(1))):
            print(f"{n}: median {np.median(c):.0f} ms, 95% under {np.percentile(c, 95):.0f} ms")
        return
    rows, bad = [], 0
    with Pool(a.jobs, init, (path,)) as ex:
        for v, r, *_ in ex.imap(one, todo, chunksize=8):
            if r is None: bad += 1; continue
            rows.append((float(pts[v] + off), r))
            if len(rows) % 1000 == 0: print(f"{len(rows)}/{len(todo)} {time.time()-t0:.0f} s", flush=True)
    (TOOLS / "cache" / f"px_{a.take}.pkl").write_bytes(pickle.dumps(rows)); print(f"done: {len(rows)} pictures, {bad} unreadable, {time.time()-t0:.0f} s", flush=True)
if __name__ == "__main__": main()
