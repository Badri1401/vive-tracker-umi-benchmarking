"""Compares a traced path with a right-angled triangle of known size. Units are metres. Needs numpy."""
from itertools import permutations

import numpy as np

PAIRS = (("A", "B"), ("B", "C"), ("C", "A"))


def fit(p, q, scaled=False):
    """Best rotation, shift (and scale) that moves points p onto q: q = s * R @ p + t."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    pc, qc = p.mean(0), q.mean(0)
    u, d, vt = np.linalg.svd((p - pc).T @ (q - qc))
    flip = np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T)) or 1])
    r = vt.T @ flip @ u.T
    s = float((d * np.diag(flip)).sum() / ((p - pc) ** 2).sum()) if scaled else 1.0
    return s, r, qc - s * r @ pc


def off_path(points, corners):
    """Distance from each point to the nearest place on the outline."""
    points, best = np.asarray(points, float), None
    for i in range(3):
        a, b = corners[i], corners[(i + 1) % 3]
        k = np.clip((points - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        d = np.linalg.norm(points - (a + k[:, None] * (b - a)), axis=1)
        best = d if best is None else np.minimum(best, d)
    return best


def compare(visits, path, leg1, leg2):
    """visits: [(corner letter, position)], path: positions between them. Returns None before A, B and C are known."""
    names = [n for n, _ in visits]
    visits = [(n, np.asarray(p, float)) for n, p in visits]
    pos = np.array([p for _, p in visits], float)
    if not {"A", "B", "C"} <= set(names):
        return None
    mean = {n: pos[[m == n for m in names]].mean(0) for n in "ABC"}
    best = None   # the right angle may be at any corner, so take the arrangement that fits best
    for order in permutations(np.array([[0, 0, 0], [leg1, 0, 0], [0, leg2, 0]], float)):
        want = dict(zip("ABC", order))
        target = np.array([want[n] for n in names])
        _, r, t = fit(pos, target)
        err = np.linalg.norm(pos @ r.T + t - target, axis=1)
        rms = float(np.sqrt((err ** 2).mean()))
        if best is None or rms < best["rms"] - 1e-9:
            best = {"rms": rms, "want": want, "r": r, "t": t, "err": err, "target": target}
    want, r, t = best["want"], best["r"], best["t"]
    scale = fit(pos, best["target"], scaled=True)[0]
    square = min("ABC", key=lambda n: abs(np.dot(*[want[m] - want[n] for m in "ABC" if m != n])))
    arms = [mean[m] - mean[square] for m in "ABC" if m != square]
    angle = float(np.degrees(np.arccos(np.clip(arms[0] @ arms[1] / np.linalg.norm(arms[0]) / np.linalg.norm(arms[1]), -1, 1))))
    out = {"sides": [], "right_angle_at": square, "angle_deg": angle, "corner_rms_mm": best["rms"] * 1e3,
           "corner_max_mm": float(best["err"].max() * 1e3), "scale_needed": scale,
           "repeat_mm": max(float(np.linalg.norm(p - mean[n]) * 1e3) for n, p in visits),
           "return_mm": max(float(np.linalg.norm(p - q) * 1e3) for n, p in visits for m, q in visits if n == m),
           "measured": {n: mean[n].tolist() for n in "ABC"},
           "ideal": {n: ((want[n] - t) @ r).tolist() for n in "ABC"}, "path": None}
    for a, b in PAIRS:
        true, got = float(np.linalg.norm(want[a] - want[b]) * 1e3), float(np.linalg.norm(mean[a] - mean[b]) * 1e3)
        out["sides"].append({"side": a + b, "true_mm": true, "measured_mm": got, "error_mm": got - true})
    # A traced shape this far from the stated size is the wrong triangle, not a calibration error
    out["wrong_shape"] = max(abs(s["error_mm"]) / s["true_mm"] for s in out["sides"]) > 0.12
    if len(path):
        d = off_path(np.asarray(path, float) @ r.T + t, [want[n] for n in "ABC"]) * 1e3
        out["path"] = {"rms_mm": float(np.sqrt((d ** 2).mean())), "p95_mm": float(np.percentile(d, 95)), "max_mm": float(d.max()), "points": len(d)}
    return out


def to_triangle(points, visits, leg1, leg2):
    """Path in the triangle's own axes (mm), with A at 0, and its distance from the ideal outline."""
    c = compare(visits, [], leg1, leg2)
    ideal = np.array([c["ideal"][n] for n in "ABC"])
    x = ideal[1] - ideal[0]
    x /= np.linalg.norm(x)
    z = np.cross(x, ideal[2] - ideal[0])
    z /= np.linalg.norm(z)
    axes = np.array([x, np.cross(z, x), z])
    points = np.asarray(points, float)
    return (points - ideal[0]) @ axes.T * 1e3, off_path(points, ideal) * 1e3
