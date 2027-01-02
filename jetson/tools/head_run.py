#!/usr/bin/env python3
"""Head-worn run: where cam sits is measured from the run's own opening seconds, then camera and trackers are compared.

    python head_run.py TAKE [--start 60]        (the project's python)

Opening part (--start seconds): both grippers in view. It gives the camera's place on the cam tracker, however it was
mounted. Errors are reported only for the time AFTER it. PROVISIONAL lens calibration (v2, from three recordings).
Writes ~/vive_recordings/TAKE/{report.json, right.csv, left.csv}.
"""
import argparse, csv, json, pickle, subprocess, sys, time, warnings
from pathlib import Path
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import numpy as np, cv2
import track as tk, head as hd, solve_view as sv, head_report as hr, cube_layout
from solve_view import PROJECT, T_of, x_of
from vb import geom, rig as R
from vb.vive_io import load_vive
from scipy.optimize import least_squares
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
warnings.filterwarnings("ignore"); cv2.setNumThreads(1)
CACHE = TOOLS / "cache"; PTS = np.array([[0, 0, 0, 1], [.05, 0, 0, 1], [0, .05, 0, 1], [0, 0, .05, 1]], float).T
rig = R.load_rig(PROJECT / "rig.json"); st = R.load_stereo(next((PROJECT / "calib").glob("head_camera_*[0-9]_v2.json")))

def cubes(name, model=None):
    f = CACHE / f"px_{name}.pkl"
    if not f.exists():
        subprocess.run([sys.executable, "-B", str(TOOLS / "fast_read.py"), name, str(CACHE), "no"], check=True)
    rows = pickle.loads(f.read_bytes()); out = []
    for t, res in rows:
        m = {i: cube_layout.marker_from_stereo(st, rig.side_m(i), res[0][i], res[1][i]) for i in set(res[0]) & set(res[1])}
        out.append((t, m))
    return out

def setup():
    """Cube models and tracker->cube offsets from model_right/left, with the v2 lenses. Kept in tools/cache."""
    f = CACHE / "setup_v2.json"
    if f.exists():
        d = json.loads(f.read_text()); return {int(i): np.array(T) for i, T in d["model"].items()}, {h: np.array(T) for h, T in d["B"].items()}
    m0 = {int(i): np.array(m["T_Q_M"]) for i, m in json.loads((TOOLS / "cube_model.json").read_text()).items()}
    s = json.loads((tk.OUT / "summary.json").read_text()); model, d = {}, []
    for k, h in enumerate(tk.HANDS):
        ids = set(rig.ids(h)); sn = {t: m for t, m in cubes(f"model_{h}") if m}
        model.update(tk.build_model(sn, {i: m0[i] for i in ids}, rig)[0])
        v = load_vive(PROJECT / "takes" / f"model_{h}" / "vive", rig)[h]
        for t, m in sn.items():
            m = {i: T for i, T in m.items() if i in ids}; W = sv.tracker_at(v, t)
            if len(m) >= 2 and W is not None: d.append((k, W, tk.cube_from(m, model, rig)))
    K, W, C = (np.array([a[j] for a in d]) for j in range(3))
    def res(x):
        B = np.array([T_of(x[6:12]), T_of(x[12:18])])
        return ((geom.inv(T_of(x[:6])) @ W @ B[K]) @ PTS - C @ PTS)[:, :3].ravel()
    x = least_squares(res, np.r_[x_of(np.array(s["T_W_C"])), x_of(np.array(s["T_Tr_Q"]["right"])), x_of(np.array(s["T_Tr_Q"]["left"]))],
                      loss="soft_l1", f_scale=0.006, max_nfev=200).x
    B = {"right": T_of(x[6:12]), "left": T_of(x[12:18])}
    f.write_text(json.dumps({"model": {i: T.tolist() for i, T in model.items()}, "B": {h: T.tolist() for h, T in B.items()}}))
    return model, B

def main():
    p = argparse.ArgumentParser(); p.add_argument("take"); p.add_argument("--start", type=float, default=60)
    p.add_argument("--begin", type=float, default=0, help="when the camera is on the head and cam's place can be measured"); p.add_argument("--stop", type=float, default=1e9, help="ignore everything after this second"); a = p.parse_args()
    model, B = setup(); vive = load_vive(PROJECT / "takes" / a.take / "vive", rig); px = cubes(a.take); t0 = px[0][0]; obs = []
    px = [r for r in px if r[0] - t0 <= a.stop * 1e6]
    for t, marks in px:
        for h in tk.HANDS:
            m = {i: T for i, T in marks.items() if i in set(rig.ids(h))}
            if m: obs.append((t, h, tk.cube_from(m, model, rig), len(m)))
    def rows(use, dt):
        o = []
        for c in use:
            H, V = hd.pose_at(vive["reference"], c[0] + dt), hd.pose_at(vive[c[1]], c[0] + dt)
            if H is not None and V is not None: o.append((H, V, c[2], c))
        return o
    def fit(use, dt, free_left=False):
        d = rows(use, dt); H, V, Q = (np.array([r[k] for r in d]) for k in range(3)); L = np.array([r[3][1] == "left" for r in d])
        def f(x):
            b = np.where(L[:, None, None], T_of(x[6:]) if free_left else B["left"], B["right"])
            return ((H @ T_of(x[:6]) @ Q) @ PTS - (V @ b) @ PTS)[:, :3].ravel()
        x = x_of(geom.mean_pose(np.array([geom.inv(h) @ v @ B[r[3][1]] @ geom.inv(q) for h, v, q, r in zip(H, V, Q, d)])))
        s = least_squares(f, np.r_[x, x_of(B["left"])] if free_left else x, loss="soft_l1", f_scale=0.008, max_nfev=100).x
        return T_of(s[:6]), {**B, "left": T_of(s[6:])} if free_left else B, len(d)
    def errs(X, b, use, dt):
        return [(r[3], 1000 * np.linalg.norm((r[0] @ X @ r[2])[:3, 3] - (r[1] @ b[r[3][1]])[:3, 3]), tk.angle(r[0] @ X @ r[2], r[1] @ b[r[3][1]]),
                 r[0] @ X @ r[2], r[1] @ b[r[3][1]]) for r in rows(use, dt)]
    end = a.begin + a.start
    begin = [o for o in obs if a.begin * 1e6 <= o[0] - t0 < end * 1e6]; rest = [o for o in obs if o[0] - t0 >= end * 1e6]
    two = [o for o in begin if o[3] >= 2]
    if len(two) < 30: sys.exit(f"only {len(two)} opening readings with two markers: cam's place cannot be measured")
    dt = -90000.0; X, b, n = fit(two, dt)
    cost = lambda d, X, b, use: np.mean([min(e[1], 30) for e in errs(X, b, use, d)])
    dt = float(min(np.arange(-160000, 1, 10000), key=lambda d: cost(d, X, b, begin))); X, b, n = fit(two, dt)
    out = {"take": a.take, "begin_s": a.begin, "start_s": a.start, "opening_readings": n, "T_H_C": X.tolist(), "parts": {}}
    print(f"cam place from {a.begin:.0f} to {end:.0f} s: {n} readings, time correction {dt/1000:+.0f} ms")
    o_dir = Path.home() / "vive_recordings" / a.take; o_dir.mkdir(parents=True, exist_ok=True); tr = {}
    for h in tk.HANDS:
        t_all = sum(t - t0 >= end * 1e6 for t, _ in px); mine = [o for o in rest if o[1] == h]; E = errs(X, b, mine, dt)
        print(f"{h.upper()}: cube seen in {100*len(mine)/max(t_all,1):.0f}% of pictures after the opening"); parts = [hr.part_of(vive, e[0][0] + dt) for e in E]
        e = np.array([x[1:3] for x in E]); out["parts"][h] = {"whole": hr.show("whole run", e)}
        for q in hr.PARTS: 
            if q in parts: out["parts"][h][q] = hr.show(q, e[[w == q for w in parts]])
        mv = [o for o in mine if (hr.speed(vive[h], o[0] + dt) or 0) > 0.1]
        if len(mv) >= 30:
            g = np.arange(-200000, 1, 5000); best = float(g[np.argmin([cost(d, X, b, mv) for d in g])])
            out["parts"][h]["delay_ms"] = -best / 1000; print(f"  camera behind trackers by {-best/1000:.0f} ms ({len(mv)} moving readings)")
        with open(o_dir / f"{h}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow("seconds,error_mm,error_deg,part,cam_x_mm,cam_y_mm,cam_z_mm,vive_x_mm,vive_y_mm,vive_z_mm".split(","))
            for x, q in zip(E, parts): w.writerow([round((x[0][0]-t0)/1e6, 3), round(x[1], 2), round(x[2], 2), q, *np.round(1000*x[3][:3, 3], 1), *np.round(1000*x[4][:3, 3], 1)])
        # delay through the run: for each 20 s, the shift that leaves the steadiest camera-tracker difference
        lat = []
        for c in np.arange(end + 10, (px[-1][0] - t0) / 1e6, 10):
            w = [o for o in mine if abs((o[0] - t0) / 1e6 - c) < 10 and (hr.speed(vive[h], o[0] + dt) or 0) > 0.05]
            if len(w) < 40: continue
            g = np.arange(-200000, 1, 10000); q = []
            for d in g:
                v = np.array([(x[3] - x[4])[:3, 3] for x in errs(X, b, w, d)]); q.append(np.mean(np.minimum(np.linalg.norm(v - np.median(v, 0), axis=1), .03)))
            k = int(np.argmin(q))
            if 0 < k < len(g) - 1 and min(q[0], q[-1]) > 1.15 * q[k]:
                lat.append((c, -(g[k] + 5000 * (q[k-1] - q[k+1]) / (q[k-1] - 2 * q[k] + q[k+1])) / 1000, len(w)))
        if lat:
            y = np.array([l[1] for l in lat]); out["parts"][h]["delay_through_run_ms"] = [list(map(float, l)) for l in lat]
            print(f"  delay through the run: {len(lat)} windows, median {np.median(y):.0f} ms, {np.percentile(y,10):.0f} to {np.percentile(y,90):.0f} ms (10-90%)")
            with open(o_dir / f"latency_{h}.csv", "w", newline="") as f: csv.writer(f).writerows([("window_middle_s", "delay_ms", "moving_readings"), *[(round(l[0], 1), round(l[1], 1), l[2]) for l in lat]])
        tr[h] = (np.array([(x[0][0] - t0) / 1e6 for x in E]), e, np.array([1000 * x[3][:3, 3] for x in E]), np.array([1000 * x[4][:3, 3] for x in E]), lat)
    fig, ax = plt.subplots(6, 2, figsize=(18, 15), sharex="col")
    for c, h in enumerate(tr):
        t, e, A, V, lat = tr[h]
        for k in range(3): ax[k, c].plot(t, A[:, k], ".", ms=2, label="camera (ArUco)"); ax[k, c].plot(t, V[:, k], ".", ms=1, label="Vive"); ax[k, c].set_ylabel("xyz"[k] + " (mm)")
        ax[3, c].plot(t, e[:, 0], ".", ms=2); ax[3, c].set_ylabel("error (mm)"); ax[3, c].set_ylim(0, 40); ax[4, c].plot(t, e[:, 1], ".", ms=2); ax[4, c].set_ylabel("error (deg)"); ax[4, c].set_ylim(0, 20)
        ax[5, c].plot([l[0] for l in lat], [l[1] for l in lat], "o-"); ax[5, c].set_ylabel("camera delay (ms)"); ax[5, c].set_ylim(0, 200); ax[5, c].set_xlabel("seconds"); ax[0, c].set_title(h); ax[0, c].legend()
    fig.tight_layout(); fig.savefig(o_dir / "motion.png", dpi=90)
    X2, b2, _ = fit(two, dt, True); d = geom.inv(B["left"]) @ b2["left"]
    print(f"check, left tracker's place on its gripper also free: moves {1000*np.linalg.norm(d[:3,3]):.1f} mm, {tk.angle(np.eye(4), d):.1f} deg")
    for h in tk.HANDS: hr.show(h + " then", np.array([x[1:3] for x in errs(X2, b2, [o for o in rest if o[1] == h], dt)]))
    (Path.home() / "vive_recordings" / a.take / "report.json").write_text(json.dumps(out, indent=1)); print("saved", Path.home() / "vive_recordings" / a.take)
if __name__ == "__main__": main()
