#!/usr/bin/env python3
"""Camera delay against each tracker on its own, from rotation only.

    python camera_delay.py TAKE R:START:END L:START:END cam:START:END      (the project's python; seconds of the tracker log)

In each part ONE thing turns: a gripper (mount and the other gripper at rest), or the mount (grippers at rest).
Then  cube-in-camera = A * tracker(t - delay) * B  (for the mount: the tracker inverted), with A and B constant.
A and B hold the fixed turns between tracker, cube and camera; they are fitted afresh at every shift, so where anything
is attached does not matter. The shift with the smallest angle left over is the delay. First: raw_read.py TAKE.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import head_run as hr, track as tk, tracker_delay as td

GRID = np.arange(40, 151, 5)


def angle(A, B):
    return np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", A, B) - 1) / 2, -1, 1)))


def mean(R):
    u, _, v = np.linalg.svd(R.sum(0)); return u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v


def start(V, Q):
    """A, B with Q = A V B, from the turns between pictures: A maps the tracker's turn axes onto the camera's."""
    i, j = np.random.default_rng(0).integers(0, len(V), (2, 1500))
    v = Rotation.from_matrix(V[i] @ V[j].transpose(0, 2, 1)).as_rotvec(); q = Rotation.from_matrix(Q[i] @ Q[j].transpose(0, 2, 1)).as_rotvec()
    g = (np.linalg.norm(v, axis=1) < 2.5) & (abs(np.linalg.norm(v, axis=1) - np.linalg.norm(q, axis=1)) < .1)
    u, _, w = np.linalg.svd(q[g].T @ v[g]); A = u @ np.diag([1, 1, np.linalg.det(u @ w)]) @ w
    return A, mean((A @ V).transpose(0, 2, 1) @ Q)


def left_over(V, Q, A, B):
    """Angles after refining A and B on the good pictures."""
    for _ in range(12):
        e = angle(A @ V @ B, Q); g = e <= max(np.percentile(e, 80), 1e-9)
        A = mean(Q[g] @ (V[g] @ B).transpose(0, 2, 1)); B = mean((A @ V[g]).transpose(0, 2, 1) @ Q[g])
    return angle(A @ V @ B, Q)


def measure(t, Q, slerp, inverse):
    def V(d):
        R = slerp(t - d / 1000).as_matrix(); return R.transpose(0, 2, 1) if inverse else R
    A, B = start(V(90), Q)
    def cost(d): return np.minimum(left_over(V(d), Q, A, B), 8).mean()
    c = [cost(d) for d in GRID]; b = GRID[int(np.argmin(c))]
    f = np.arange(b - 12, b + 13, 3); q = np.polyfit(f - b, [cost(d) ** 2 for d in f], 2)
    d = b - q[1] / (2 * q[0]); return d, np.median(left_over(V(d), Q, A, B)), min(c), cost(d)


def main():
    take = sys.argv[1]; folder = hr.PROJECT / "takes" / take / "vive"
    T = td.load(folder); zero = min(v[0][0] for v in T.values()); model, _ = hr.setup(); px = hr.cubes(take)
    for part in sys.argv[2:]:
        k, lo, hi = part.split(":"); lo, hi = float(lo) + zero, float(hi) + zero
        s = Slerp(T[k][0], Rotation.from_matrix(T[k][1]))
        for h in (("right",) if k == "R" else ("left",) if k == "L" else ("right", "left")):
            ids = set(hr.rig.ids(h)); t, Q = [], []
            for us, marks in px:
                m = {i: M for i, M in marks.items() if i in ids}
                if lo <= us / 1e6 <= hi and len(m) >= 2: t.append(us / 1e6); Q.append(tk.cube_from(m, model, hr.rig)[:3, :3])
            t, Q = np.array(t), np.array(Q)
            if len(t) < 90: print(f"{k} with the {h} cube: only {len(t)} pictures, not measured"); continue
            d, deg, *_ = measure(t, Q, s, k == "cam")
            one = [measure(t[g], Q[g], s, k == "cam")[0] for g in np.array_split(np.arange(len(t)), min(6, len(t) // 30))]
            print(f"{k:3} ({h} cube): camera {d:.1f} ms behind | {len(one)} pieces {min(one):.1f} to {max(one):.1f}, "
                  f"uncertainty +-{2*np.std(one, ddof=1)/np.sqrt(len(one)):.1f} | {len(t)} pictures, angle left {deg:.2f} deg", flush=True)


if __name__ == "__main__":
    main()
