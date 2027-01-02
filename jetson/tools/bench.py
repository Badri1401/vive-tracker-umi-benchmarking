#!/usr/bin/env python3
"""One benchmark take, analysed the same way for every task.  python bench.py TAKE OPENING_S STOP_S OUT.npz
cam's place: from the opening only. Errors: after it, trackers read 90 ms before mid-exposure. Delays: head and gripper told apart."""
import sys, json, numpy as np
import head_run as hr
from scipy.optimize import least_squares
take, start, stop, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
model, B = hr.setup(); v = hr.load_vive(hr.PROJECT / "takes" / take / "vive", hr.rig); px = hr.cubes(take); t0 = px[0][0]; D = 90
H_ = ("right", "left"); ids = {h: set(hr.rig.ids(h)) for h in H_}; K = np.array(hr.st.K0) if hasattr(hr.st, "K0") else None
ob = []                                                       # time, hand, cube in camera, markers
for t, mk in px:
    if (t - t0) / 1e6 > stop: break
    for k, h in enumerate(H_):
        m = {i: T for i, T in mk.items() if i in ids[h]}
        if m: ob.append((t, k, hr.tk.cube_from(m, model, hr.rig), len(m)))
T, K_, Q, N = np.array([o[0] for o in ob]), np.array([o[1] for o in ob]), np.array([o[2] for o in ob]), np.array([o[3] for o in ob]); S = (T - t0) / 1e6
def poses(role, t):
    p = [hr.hd.pose_at(v[role], x) for x in t]; ok = np.array([q is not None for q in p]); return np.array([q if q is not None else np.full((4, 4), np.nan) for q in p]), ok
def both(d, t=T, k=K_):
    Hd, a = poses("reference", t - 1000 * d); G = np.full((len(t), 4, 4), np.nan); b = np.zeros(len(t), bool)
    for i, h in enumerate(H_): m = k == i; G[m], b[m] = poses(h, t[m] - 1000 * d)
    return Hd, G, a & b
Hd, G, ok = both(D); BB = np.array([B["right"], B["left"]]); PTS = hr.PTS
def fit(m, left_free=False):
    Hm, V, Qm, km = Hd[m], G[m], Q[m], K_[m]
    def f(x):
        b = BB[km] if not left_free else np.where((km == 1)[:, None, None], hr.T_of(x[6:]), BB[0]); return ((Hm @ hr.T_of(x[:6]) @ Qm) @ PTS - (V @ b) @ PTS)[:, :3].ravel()
    x = hr.x_of(hr.geom.mean_pose(np.linalg.inv(Hm) @ (V @ BB[km]) @ np.linalg.inv(Qm)))
    s = least_squares(f, np.r_[x, hr.x_of(BB[1])] if left_free else x, loss="soft_l1", f_scale=.008, max_nfev=100).x
    return hr.T_of(s[:6]), (hr.T_of(s[6:]) if left_free else None)
opening = ok & (S < start) & (N >= 2); X, _ = fit(opening); _, BL = fit(ok & (N >= 2), True)
A = Hd @ X @ Q; W = G @ BB[K_]; WL = G @ BL
ang = lambda P, R: np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", P[:, :3, :3], R[:, :3, :3]) - 1) / 2, -1, 1)))
e, r = 1000 * np.linalg.norm((A - W)[:, :3, 3], axis=1), ang(A, W)
comp = 1000 * np.einsum("nji,nj->ni", (Hd @ X)[:, :3, :3], (A - W)[:, :3, 3])                  # along the camera's right, down, away
g1, g2 = both(D - 50)[1], both(D + 50)[1]; sp = np.linalg.norm((g1 - g2)[:, :3, 3], axis=1) / .1
# delay of camera behind cam and behind the gripper, as stream_delays.py
def hp(t, y, w=2e6):
    i, j = np.searchsorted(t, t - w), np.searchsorted(t, t + w); c = np.vstack([np.zeros(3), np.cumsum(y, 0)]); return y - (c[j] - c[i]) / (j - i)[:, None], (j - i) >= 8
def solve(e, a, b):
    M, y, x = np.stack([a.ravel(), -b.ravel()], 1), e.ravel(), np.zeros(2)
    for _ in range(15):
        q = y - M @ x; w = np.minimum(1, 1.5 * 1.4826 * np.median(abs(q)) / np.maximum(abs(q), 1e-9)); x = np.linalg.solve((M * w[:, None]).T @ M, (M * w[:, None]).T @ y)
    return x + D
rng = np.random.default_rng(0); lag = np.full((2, 4), np.nan)
Hm, Gm, o1 = both(D - 10); Hp, Gp, o2 = both(D + 10)
for k in (0, 1):
    m = (K_ == k) & ok & o1 & o2; t = T[m]; p = lambda Z: 1000 * (Z[m] @ X @ Q[m])[:, :3, 3]; q = lambda Z: 1000 * (Z[m] @ BB[k])[:, :3, 3]
    (E, g), (a, _), (b, _) = (hp(t, y) for y in (p(Hd) - q(G), (p(Hm) - p(Hp)) / 20, (q(Gm) - q(Gp)) / 20)); g &= np.linalg.norm(E, axis=1) < 15
    bl = (t // 1e7).astype(int); u = np.unique(bl[g]); ix = {c: np.where(g & (bl == c))[0] for c in u}; x = solve(E[g], a[g], b[g])
    s = np.array([solve(E[i], a[i], b[i]) for i in (np.concatenate([ix[c] for c in rng.choice(u, len(u))]) for _ in range(200))]); lag[k] = [x[0], 2 * s[:, 0].std(), x[1], 2 * s[:, 1].std()]
# pictures after the opening with valid trackers, seen or not
tp = np.array([p[0] for p in px]); tp = tp[((tp - t0) / 1e6 >= start) & ((tp - t0) / 1e6 <= stop)]; total = [int((poses(h, tp - 9e4)[1] & poses("reference", tp - 9e4)[1]).sum()) for h in H_]
np.savez(out, take=take, start=start, stop=stop, S=S, hand=K_, N=N, ok=ok, e=e, r=r, comp=comp, speed=sp, A=A, W=W, WL=WL, Q=Q, X=X, BL=BL, B=BB, G=G, Hd=Hd, lag=lag, total=total, opening=int(opening.sum()))
print(take, "opening", int(opening.sum()), "| lag cam, +-, gripper, +-", np.round(lag, 1).tolist())
for k, h in enumerate(H_):
    m = (K_ == k) & ok & (S >= start); print(f"  {h:5} seen {100*m.sum()/total[k]:.0f}% | {np.median(e[m]):.1f} / {np.percentile(e[m],90):.1f} mm | {np.median(r[m]):.1f} / {np.percentile(r[m],90):.1f} deg")
