#!/usr/bin/env python3
"""Report for a head-worn take: camera health, tracker health, error per part.   (the project's python)

    python head_report.py TAKE      uses the stored head offset; no pose is fitted on this take

The picture time correction stored by "head.py fit" is used for the errors. The correction that
matches this take best is searched separately and reported as the camera's delay.
"""
import json, sys
from pathlib import Path
import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import track as tk
import head as hd
import cv2
from solve_view import PROJECT, T_of, x_of
from vb import rig as R
from vb.vive_io import load_vive

MOVING = 0.03        # m/s, tracker speed over half a second that counts as moving
PARTS = ("right alone", "left alone", "both moving", "both resting")


def speed(tr, t):
    a, b = hd.pose_at(tr, t - 250000), hd.pose_at(tr, t + 250000)
    return None if a is None or b is None else np.linalg.norm(b[:3, 3] - a[:3, 3]) / 0.5


def part_of(vive, t):
    r, l = speed(vive["right"], t), speed(vive["left"], t)
    if r is None or l is None:
        return None
    r, l = r > MOVING, l > MOVING
    return PARTS[2] if r and l else PARTS[0] if r else PARTS[1] if l else PARTS[3]


def stats(e):
    return {"n": len(e), "mm": float(np.median(e[:, 0])), "mm_p90": float(np.percentile(e[:, 0], 90)),
            "deg": float(np.median(e[:, 1])), "deg_p90": float(np.percentile(e[:, 1], 90))}


def show(label, e):
    if len(e) < 10:
        print(f"  {label:13}: too few pictures ({len(e)})")
        return None
    s = stats(e)
    print(f"  {label:13}: n={s['n']:4d} | {s['mm']:5.1f} mm (9/10 under {s['mm_p90']:5.1f}) | "
          f"{s['deg']:4.1f} deg (9/10 under {s['deg_p90']:4.1f})")
    return s


def main():
    name = sys.argv[1]
    take = PROJECT / "takes" / name
    out = Path.home() / "vive_recordings" / name
    out.mkdir(parents=True, exist_ok=True)
    rig = R.load_rig(PROJECT / "rig.json")
    stereo = R.load_stereo(next((PROJECT / "calib").glob("head_camera_*[0-9].json")))
    cv2.setNumThreads(1)
    summary = json.loads((tk.OUT / "summary.json").read_text())
    offset = json.loads(hd.OFFSET.read_text())
    model = {int(i): np.array(m["T_Q_M"]) for i, m in json.loads((TOOLS / "cube_model.json").read_text()).items()}
    T_Tr_Q = {h: np.array(T) for h, T in summary["T_Tr_Q"].items()}
    T_H_C, dt0 = np.array(offset["T_H_C"]), offset["delay_ms"] * 1000
    vive = load_vive(take / "vive", rig)
    result = {"take": name, "camera": {}, "trackers": {}, "grippers": {}}

    session = sorted((take / "camera").glob("S_*"))[-1]
    rec = json.loads((session / "recording.json").read_text())
    meta = np.genfromtxt(session / "h265_frame_meta.csv", delimiter=",", names=True, dtype=None, encoding=None)
    gaps = np.diff(np.unique(meta["frame_pts_us"].astype(float))) / 1000
    result["camera"] = {"recording": rec, "pictures": rec["pictures"], "typical_gap_ms": float(np.median(gaps)),
                        "longest_gap_ms": float(gaps.max()), "gaps_over_100ms": int((gaps > 100).sum())}
    print("CAMERA:", json.dumps(result["camera"]))

    print("TRACKERS:")
    for key, label in (("right", "right"), ("left", "left"), ("reference", "cam")):
        tr = vive[key]
        ok = tr.ok[1:] & tr.ok[:-1]
        step = np.linalg.norm(np.diff(tr.T_W_X[:, :3, 3], axis=0), axis=1)[ok]
        sec = (tr.t_us[-1] - tr.t_us[0]) / 1e6
        result["trackers"][label] = {"valid_percent": float(100 * tr.ok.mean()), "seconds": float(sec),
                                     "jumps_over_20mm": int((step > 0.02).sum()), "largest_step_mm": float(1000 * step.max())}
        print(f"  {label:5}: {json.dumps(result['trackers'][label])}")

    seen = tk.sightings(name, rig, stereo)
    sampled = int(np.ceil(rec["pictures"] / 3))      # every third picture is read
    for h in tk.HANDS:
        cubes = []
        for t, marks in sorted(seen.items()):
            m = {i: T for i, T in marks.items() if i in set(rig.ids(h))}
            if m:
                cubes.append((t, tk.cube_from(m, model, rig)))
        centre = [cv2.projectPoints(C[:3, 3].reshape(1, 3), np.zeros(3), np.zeros(3), stereo.K0, stereo.D0)[0].ravel()
                  for _, C in cubes]
        inside = [c for c, p in zip(cubes, centre) if np.hypot(*(p - np.array([960, 600]))) < hd.EDGE_PX]

        def errors(dt, use):
            rows = []
            for t, C in use:
                H, W = hd.pose_at(vive["reference"], t + dt), hd.pose_at(vive[h], t + dt)
                if H is None or W is None:
                    continue
                A, B = H @ T_H_C @ C, W @ T_Tr_Q[h]
                rows.append((t, 1000 * np.linalg.norm(A[:3, 3] - B[:3, 3]), tk.angle(A, B), part_of(vive, t + dt),
                             *(1000 * A[:3, 3]), *(1000 * B[:3, 3])))
            return rows

        print(f"{h.upper()}: cube seen in {len(cubes)} of about {sampled} pictures "
              f"({100 * len(cubes) / sampled:.0f}%), left out at the edges {len(cubes) - len(inside)}")
        g = {"seen": len(cubes), "sampled": sampled, "left_out_edge": len(cubes) - len(inside), "parts": {}}
        result["grippers"][h] = g
        rows = errors(dt0, inside)
        if len(rows) < 10:
            print("  too few pictures to compare")
            continue
        e = np.array([r[1:3] for r in rows])
        g["whole"] = show("whole run", e)
        for p in PARTS:
            g["parts"][p] = show(p, e[[r[3] == p for r in rows]]) if any(r[3] == p for r in rows) else None

        # delay that matches this take best, from pictures where this gripper moves
        moving = [c for c in inside if (speed(vive[h], c[0] + dt0) or 0) > MOVING]
        if len(moving) >= 30:
            tries = np.arange(dt0 - 100000, dt0 + 101000, 5000)
            cost = [np.mean([min(r[1], 30) for r in errors(d, moving)]) for d in tries]
            best = float(tries[int(np.argmin(cost))] / 1000)
            g["delay_ms"] = -best
            print(f"  camera delay behind the tracker log: {-best:.0f} ms (stored value {-dt0 / 1000:.0f} ms)")
        with open(out / f"{h}.csv", "w") as f:
            f.write("t_us,error_mm,error_deg,part,cam_x_mm,cam_y_mm,cam_z_mm,vive_x_mm,vive_y_mm,vive_z_mm\n")
            for r in rows:
                f.write(f"{r[0]:.0f},{r[1]:.2f},{r[2]:.2f},{r[3]}," + ",".join(f"{v:.1f}" for v in r[4:]) + "\n")

    (out / "report.json").write_text(json.dumps(result, indent=1))
    print("saved to", out)


if __name__ == "__main__":
    main()
