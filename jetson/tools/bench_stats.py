#!/usr/bin/env python3
"""Numbers for the benchmark report, from bench.py's files.  python bench_stats.py FOLDER -> FOLDER/summary.json"""
import sys, json, csv, glob, numpy as np
from pathlib import Path
import head_run as hr
O = Path(sys.argv[1]); TAKES = ["bench_basic_1", "bench_tubes_1", "bench_lego_1", "bench_fast_1", "bench_fast_1b"]
Z = {t: dict(np.load(O / f"{t}.npz")) for t in TAKES}; USE = [(t, h) for t in TAKES for h in (0, 1) if (t, h) not in (("bench_fast_1", 0), ("bench_fast_1b", 1))]
p = lambda x, q=(50, 90): [round(float(v), 2) for v in np.percentile(x, q)] if len(x) else None
ang = lambda P, R: np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", P[:, :3, :3], R[:, :3, :3]) - 1) / 2, -1, 1)))
sel = lambda z, h: (z["hand"] == h) & z["ok"] & (z["S"] >= z["start"])
if len(sys.argv) > 2:
    t = sys.argv[3]; z = Z[t]; v = hr.load_vive(hr.PROJECT / "takes" / t / "vive", hr.rig); t0 = hr.cubes(t)[0][0]; r = {}
    for L in (0, 125, 180, 320):
        r[L] = [[], []]
        for h in (0, 1):
            if (t, h) not in USE: continue
            m = sel(z, h) & (z["speed"] > .1)
            for s, A in zip(z["S"][m], z["A"][m]):
                g = hr.hd.pose_at(v[("right", "left")[h]], t0 + s * 1e6 - 9e4 + L * 1e3)
                if g is not None: r[L][h].append(float(1000 * np.linalg.norm(A[:3, 3] - (g @ z["B"][h])[:3, 3])))
    json.dump(r, open(O / f"live_{t}.json", "w")); sys.exit()
out = {"task": {}}
def col(name, h, z=None): return np.concatenate([Z[t][name][sel(Z[t], h)] for t, k in USE if k == h])
for t in TAKES:
    z = Z[t]; out["task"][t] = {}
    for h in (0, 1):
        m = sel(z, h); e = z["e"][m]
        out["task"][t]["RL"[h]] = {"n": int(m.sum()), "seen": round(100 * m.sum() / int(z["total"][h]), 1), "mm": p(e, (50, 90, 99)), "deg": p(z["r"][m]), "max": round(float(e.max()), 1), "within5": round(100 * (e < 5).mean(), 1), "within10": round(100 * (e < 10).mean(), 1),
            "within10_of_all": round(100 * (e < 10).sum() / int(z["total"][h]), 1), "speed90": p(z["speed"][m][z["speed"][m] > .02]), "axes_rms": np.sqrt((z["comp"][m] ** 2).mean(0)).round(1).tolist(), "axes_med": np.median(z["comp"][m], 0).round(1).tolist(), "lag": z["lag"][h].round(1).tolist()}
for h in (0, 1):
    e, r, s, n, q = (col(k, h) for k in ("e", "r", "speed", "N", "Q")); z = q[:, 2, 3]; off = np.hypot(q[:, 0, 3], q[:, 1, 3]) / z; o = out["RL"[h]] = {"all": [len(e), p(e, (50, 90, 99)), p(r)], "within10": round(100 * (e < 10).mean(), 1), "within5": round(100 * (e < 5).mean(), 1)}
    o["speed"] = [[a, b, int(m.sum()), p(e[m]), p(r[m])] for a, b in ((0, .02), (.02, .1), (.1, .3), (.3, 9)) for m in [(s >= a) & (s < b)]]
    o["markers"] = [[k, int(m.sum()), p(e[m]), p(r[m])] for k, m in ((1, n == 1), (2, n == 2), (3, n >= 3))]
    o["edge_deg_off_centre"] = [[a, b, int(m.sum()), p(e[m])] for a, b in ((0, 20), (20, 30), (30, 90)) for m in [(np.degrees(np.arctan(off)) >= a) & (np.degrees(np.arctan(off)) < b)]]
    o["distance_m"] = [[a, b, int(m.sum()), p(e[m])] for a, b in ((0, .5), (.5, .65), (.65, 2)) for m in [(z >= a) & (z < b)]]
# left tracker's place on its gripper: correction learnt on the other tasks, tested on each
from scipy.spatial.transform import Rotation as Rn
inv = np.linalg.inv; d = {t: inv(Z[t]["B"][1]) @ Z[t]["BL"] for t in TAKES}; out["left_turn"] = {t: [round(float(np.degrees(Rn.from_matrix(d[t][:3, :3]).magnitude())), 2), np.round(1000 * d[t][:3, 3], 1).tolist(), np.round(Rn.from_matrix(d[t][:3, :3]).as_rotvec(degrees=True), 2).tolist()] for t in TAKES}
E0, R0, R1 = [], [], []
for t in [x for x, h in USE if h == 1]:
    z = Z[t]; m = sel(z, 1); oth = [k for k in TAKES if k.split("_1")[0] != t.split("_1")[0]]; C = np.eye(4); C[:3, :3] = Rn.from_matrix([d[k][:3, :3] for k in oth]).mean().as_matrix()
    R0.append(z["r"][m]); R1.append(ang(z["A"][m], (z["W"][m] @ C))); out["left_turn"][t].append([p(R0[-1]), p(R1[-1])])
out["left_turn"]["all"] = [p(np.concatenate(R0)), p(np.concatenate(R1))]
# gripper to gripper: camera alone against the two trackers alone
out["pair"] = {}
for t in TAKES:
    z = Z[t]; tt = np.round(z["S"], 4); i = [dict(zip(tt[m], np.flatnonzero(m))) for m in (sel(z, 0), sel(z, 1))]; c = sorted(set(i[0]) & set(i[1])); a, b = (np.array([j[x] for x in c]) for j in i)
    dc, dv = np.linalg.norm((z["Q"][a] - z["Q"][b])[:, :3, 3], axis=1), np.linalg.norm((z["W"][a] - z["W"][b])[:, :3, 3], axis=1); er = 1000 * np.linalg.norm((z["A"][a] - z["A"][b] - z["W"][a] + z["W"][b])[:, :3, 3], axis=1)
    out["pair"][t] = {"n": len(c), "distance_diff_mm": p(1000 * abs(dc - dv)), "bias_mm": round(float(np.median(1000 * (dc - dv))), 1), "vector_mm": p(er), "near": [int((dv < .25).sum()), p(1000 * abs(dc - dv)[dv < .25])], "closest_m": round(float(dv.min()), 3)}
    if "lego" in t: np.savez(O / "lego_pair.npz", t=np.array(c), cam=1000 * dc, vive=1000 * dv, speed=np.minimum(z["speed"][a], z["speed"][b]))
# used live: the camera's answer arrives late; moving faster than 0.1 m/s. Made by: bench_stats.py FOLDER live TAKE
Lv = [json.load(open(O / f"live_{t}.json")) for t in TAKES]
out["live"] = {L: [p(np.concatenate([d[L][h] for d in Lv if d[L][h]])) for h in (0, 1)] for L in Lv[0]}
json.dump(out, open(O / "summary.json", "w"), indent=1); print(json.dumps(out))
