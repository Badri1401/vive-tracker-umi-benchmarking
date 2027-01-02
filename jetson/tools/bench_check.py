#!/usr/bin/env python3
"""Checks on the benchmark result: misses, whose gripper places the head tracker, how steady it was, lens coverage.
    python bench_check.py FOLDER       (bench.py's files) -> FOLDER/checks.json"""
import sys, json, numpy as np, cv2
from pathlib import Path
import head_run as hr
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rn
O = Path(sys.argv[1]); inv = np.linalg.inv
PARTS = {"bench_basic_1": (0, 52, 150, 270, 390), "bench_tubes_1": (0, 65, 120, 180, 236), "bench_lego_1": (0, 50, 100, 150, 170), "bench_fast_1": (0, 32, 90, 150, 205), "bench_fast_1b": (0, 93, 135, 172, 203)}
Z = {t: dict(np.load(O / f"{t}.npz")) for t in PARTS}; USE = [(t, h) for t in PARTS for h in (0, 1) if (t, h) not in (("bench_fast_1", 0), ("bench_fast_1b", 1))]
p = lambda x: [round(float(v), 2) for v in np.percentile(x, (50, 90))]; sel = lambda z, h: (z["hand"] == h) & z["ok"] & (z["S"] >= z["start"]); out = {}
ang = lambda P, R: np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", P[:, :3, :3], R[:, :3, :3]) - 1) / 2, -1, 1)))
def place(z, m):
    """the camera on the head tracker, from the readings m"""
    H, V, Q = z["Hd"][m], z["G"][m] @ z["B"][z["hand"][m]], z["Q"][m]; x = hr.x_of(hr.geom.mean_pose(inv(H) @ V @ inv(Q)))
    return hr.T_of(least_squares(lambda x: ((H @ hr.T_of(x) @ Q) @ hr.PTS - V @ hr.PTS)[:, :3].ravel(), x, loss="soft_l1", f_scale=.008, max_nfev=100).x)
part = lambda z, a, b, hs: z["ok"] & (z["S"] >= a) & (z["S"] < b) & (z["N"] >= 2) & np.isin(z["hand"], hs)
out["within_10mm_pct_misses_counted"] = [round(100 * sum((Z[t]["e"][sel(Z[t], h)] < 10).sum() for t, k in USE if k == h) / sum(int(Z[t]["total"][h]) for t, k in USE if k == h), 1) for h in (0, 1)]
out["head_fitted_on"], out["head_steady_max_deg_mm"] = {}, {}
for name, hs in (("both", (0, 1)), ("right", (0,)), ("left", (1,))):
    X = {t: place(z, part(z, 0, z["start"], hs)) for t, z in Z.items()}; r = []
    for h in (0, 1):
        e, a = zip(*[(1000 * np.linalg.norm((A - z["W"][m])[:, :3, 3], axis=1), ang(A, z["W"][m])) for t, k in USE if k == h for z in [Z[t]] for m in [sel(z, h)] for A in [z["Hd"][m] @ X[t] @ z["Q"][m]]]); r.append([p(np.concatenate(e)), p(np.concatenate(a))])
    out["head_fitted_on"][name] = r; d = []
    for t, s in PARTS.items():
        for a, b in zip(s[1:-1], s[2:]):
            m = part(Z[t], a, b, hs)
            if m.sum() > 50: q = place(Z[t], m); d.append((hr.tk.angle(X[t], q), 1000 * np.linalg.norm(q[:3, 3] - X[t][:3, 3])))
    out["head_steady_max_deg_mm"][name] = [round(float(v), 1) for v in np.max(d, 0)]
# lens: readings in picture cells (4 x 3, each eye) where the calibration's own check had fewer than 30 corners
c = json.loads(next((hr.PROJECT / "calib").glob("head_camera_*[0-9]_v2.json")).read_text()); n = np.array(c["numbers"]["held_out"]["cell_corners"]); out["lens_weak_pct"] = []
for h in (0, 1):
    Q = np.concatenate([Z[t]["Q"][sel(Z[t], h)] for t, k in USE if k == h]); weak = np.zeros(len(Q), bool)
    for eye, K, D, T in ((0, "K0", "D0", np.eye(4)), (1, "K1", "D1", np.array(c["T_C1_C0"]))):
        u = cv2.projectPoints((T @ Q)[:, :3, 3].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), np.array(c[K]), np.array(c[D]))[0][:, 0]
        weak |= n[eye][np.clip(u[:, 0] * 4 // 1920, 0, 3).astype(int) + 4 * np.clip(u[:, 1] * 3 // 1200, 0, 2).astype(int)] < 30
    out["lens_weak_pct"].append(round(100 * float(weak.mean())))
(O / "checks.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out))
