#!/usr/bin/env python3
"""Delay of the camera behind each tracker in the final run, head tracker and gripper tracker told apart. Needs only numpy.

    python scripts/stream_delays.py        (inside the unzipped folder, next to validate.py)

A wrong delay makes an error in proportion to speed: of the head for the cam tracker, of the gripper for its own.
Both are fitted together to the position difference (slow differences over +-2 s removed), 195-690 s.
+- is two standard deviations, from resampling 10 s blocks.
"""
from pathlib import Path
import numpy as np
src = Path("validate.py").read_text().replace("Path(__file__).resolve().parent", 'Path(".").resolve()')
exec(src[:src.index('for h in ("right", "left"):')])          # loads the trackers, matrices and cube poses
D, rng, found = 90, np.random.default_rng(0), {}


def highpass(t, y, w=2e6):
    i, j = np.searchsorted(t, t - w), np.searchsorted(t, t + w); c = np.vstack([np.zeros(3), np.cumsum(y, 0)])
    return y - (c[j] - c[i]) / (j - i)[:, None], (j - i) >= 8


def solve(e, a, b):
    A, y, x = np.stack([a.ravel(), -b.ravel()], 1), e.ravel(), np.zeros(2)
    for _ in range(15):
        r = y - A @ x; w = np.minimum(1, 1.5 * 1.4826 * np.median(abs(r)) / np.maximum(abs(r), 1e-9))
        x = np.linalg.solve((A * w[:, None]).T @ A, (A * w[:, None]).T @ y)
    return x + D


for h in ("right", "left"):
    r = [q for q in rows if q["gripper"] == h and 195 <= float(q["seconds"]) <= 690]; t = np.array([float(q["t_us"]) for q in r])
    C = np.tile(np.eye(4), (len(r), 1, 1)); C[:, :3, 3] = [[float(q[k]) for k in ("x_m", "y_m", "z_m")] for q in r]
    B = np.array(M["T_tracker_from_cube"][h])
    p = lambda d: 1000 * (at("cam", t - 1000 * d) @ X @ C)[:, :3, 3]; g = lambda d: 1000 * (at(h, t - 1000 * d) @ B)[:, :3, 3]
    (e, ok), (a, _), (b, _) = (highpass(t, y) for y in (p(D) - g(D), (p(D-10) - p(D+10)) / 20, (g(D-10) - g(D+10)) / 20))
    ok &= np.linalg.norm(e, axis=1) < 15; block = (t // 1e7).astype(int); u = np.unique(block[ok]); ix = {k: np.where(ok & (block == k))[0] for k in u}
    x = solve(e[ok], a[ok], b[ok]); s = []
    for _ in range(200):
        i = np.concatenate([ix[k] for k in rng.choice(u, len(u))]); s.append(solve(e[i], a[i], b[i]))
    s = 2 * np.std(s, 0); found[h] = x
    print(f"{h:5} cube: camera behind cam {x[0]:.1f} +-{s[0]:.1f} ms, behind the {h} tracker {x[1]:.1f} +-{s[1]:.1f} ms")
R, L, K = found["right"][1], found["left"][1], (found["right"][0] + found["left"][0]) / 2
print(f"left after the {D} ms correction: R {abs(R-D):.1f}, L {abs(L-D):.1f}, cam {abs(K-D):.1f} ms | L-R {abs(L-R):.1f}, R-cam {abs(R-K):.1f}, L-cam {abs(L-K):.1f} ms")
