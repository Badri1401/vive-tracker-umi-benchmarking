"""Software sync of a head-camera take with the Vive trackers, after README-soft-sync.md.

    python3 soft_sync.py TAKE_OR_FOLDER [--delay-ms 90] [-o FILE]

TAKE_OR_FOLDER: a take's name on the Jetson, or an unzipped validation folder (with camera/ and trackers/).

Writes sync.csv, one row per picture, and synced_poses.csv (every tracker's pose interpolated to the picture's moment), and prints a report. Exit code 0 = OK, 2 = CHECK.
delay-ms: how far the middle-of-exposure time (arrival + half the exposure, as vb/ego.py computes it) lies behind
the tracker log. 90 was measured on head_motion_1 and final_run_3; measure it again after a change of camera or mode.
"""
import argparse, csv, glob, json, os, sys
from pathlib import Path
import numpy as np

TAKES = Path(__file__).resolve().parent.parent.parent / "takes"
ap = argparse.ArgumentParser(); ap.add_argument("take"); ap.add_argument("--delay-ms", type=float, default=90)
ap.add_argument("-o", "--out"); args = ap.parse_args()
folder = Path(args.take)
if (folder / "trackers/vive.csv").exists():
    cam, viv, home = folder / "camera", folder / "trackers", folder / "sync_check.csv"
else:
    cam = Path(glob.glob(str(TAKES / args.take / "camera/S_*"))[0]); viv = TAKES / args.take / "vive"; home = Path.home() / "vive_recordings" / args.take / "sync.csv"
a = np.loadtxt(cam / "times_us.txt"); half = json.load(open(cam / "recording.json"))["exposure_us"] / 2
n = np.arange(len(a))

# The camera's own clock: a straight line over 20 s each side removes the irregular USB arrival.
s = np.empty(len(a))
for i in range(0, len(a), 30):
    k = slice(max(0, i - 600), i + 630); m, y = n[k] - i, a[k] - a[0]
    r = y - np.polyval(np.polyfit(m, y, 1), m); g = abs(r - np.median(r)) < 4000
    s[i:i+30] = a[0] + np.polyval(np.polyfit(m[g], y[g], 1), n[i:i+30] - i)
line = np.polyfit(n, s, 1); wander = (s - np.polyval(line, n)) / 1000; jitter = (a - s) / 1000
missing = int((np.diff(a) > 1.75 * line[0]).sum())
t = s + half - 1000 * args.delay_ms                       # picture time on the tracker log

dev = {d["dev"]: d["serial"] for d in json.load(open(viv / "vive.json"))["devices"]}
RIG = json.loads((Path(__file__).resolve().parent.parent.parent / "rig.json").read_text())
role = {RIG[k]["tracker_serial"]: n for k, n in (("right", "R"), ("left", "L"), ("reference", "cam"))}
T, P = {}, {}
with open(viv / "vive.csv") as f:
    for r in csv.DictReader(f):
        if r["valid"] == "1" and r["m00"]:
            T.setdefault(dev[int(r["dev"])], []).append(int(r["t_pc_ns"]) / 1000)
            P.setdefault(dev[int(r["dev"])], []).append([float(r[f"m{i}{j}"]) for i in range(3) for j in range(4)])
T = {role.get(k, k): np.array(v) for k, v in T.items()}; P = {role.get(k, k): np.array(v).reshape(-1, 3, 4) for k, v in P.items()}
near, dt = {}, {}
for k, v in T.items():
    j = np.clip(np.searchsorted(v, t), 1, len(v) - 1); j -= (t - v[j-1]) < (v[j] - t)
    near[k], dt[k] = v[j], (v[j] - t) / 1000
names = sorted(T); ok = np.all([abs(dt[k]) < 10 for k in names], axis=0)
out = Path(args.out or home); out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w") as f:
    f.write("head_frame,t_s,arrival_us,picture_time_us," + ",".join(f"{k}_reading_us,{k}_dt_ms" for k in names) + ",all_trackers\n")
    for i in n:
        f.write(f"{i},{(s[i]-s[0])/1e6:.6f},{a[i]:.0f},{t[i]:.0f}," + ",".join(f"{near[k][i]:.0f},{dt[k][i]:.2f}" for k in names) + f",{int(ok[i])}\n")

# The synced data itself: picture i of the video and where every tracker was at that moment.
# Positions in metres, rotation = 3x3 matrix, both in the tracker log's y-up world. Empty: no valid reading within 10 ms.
cols = []
for k in names:
    v, p = T[k], P[k]; j = np.clip(np.searchsorted(v, t), 1, len(v) - 1); w = np.clip((t - v[j-1]) / (v[j] - v[j-1]), 0, 1)[:, None, None]
    m = (1 - w) * p[j-1] + w * p[j]; u, _, vt = np.linalg.svd(m[:, :, :3]); m[:, :, :3] = u @ vt
    good = (abs(t - v[j-1]) < 10000) & (abs(v[j] - t) < 10000)
    cols.append([",".join(f"{x:.7f}" for x in [*q[:, 3], *q[:, :3].ravel()]) if g else "," * 11 for q, g in zip(m, good)])
with open(out.with_name("synced_poses.csv"), "w") as f:
    f.write("head_frame,t_s,log_time_us," + ",".join(f"{k}_{c}" for k in names for c in "x y z r00 r01 r02 r10 r11 r12 r20 r21 r22".split()) + "\n")
    for i in n: f.write(f"{i},{(s[i]-s[0])/1e6:.6f},{t[i]:.0f}," + ",".join(c[i] for c in cols) + "\n")
print(f"{args.take}: {len(a)} pictures, {(s[-1]-s[0])/6e7:.1f} min, {missing} missing, {ok.sum()} paired with every tracker; delay {args.delay_ms:g} ms")
print(f"camera clock {(line[0]/(1e6/30)-1)*1e6:+.1f} ppm, steady to +-{wander.std():.2f} ms, USB arrival jitter +-{jitter.std():.2f} ms")
for k in names: print(f"  {k:10} gap to nearest reading: median {np.median(abs(dt[k])):.2f} ms, 95% {np.percentile(abs(dt[k]), 95):.2f}, paired {(abs(dt[k]) < 10).sum()}")
why = [w for w, bad in (("camera clock wanders over 1 ms", wander.std() > 1), ("pictures missing", missing > 0), ("under 99% paired", ok.mean() < .99)) if bad]
json.dump({"delay_ms": args.delay_ms, "meaning": "trackers are read this long before the picture's middle-of-exposure time; same for every tracker",
           "pictures": len(a), "missing": missing, "paired": int(ok.sum()), "clock_steady_ms": round(float(wander.std()), 3),
           "result": "OK" if not why else "CHECK: " + "; ".join(why)}, open(out.with_name("sync_info.json"), "w"), indent=1)
print("OK" if not why else "CHECK: " + "; ".join(why), "|", out); sys.exit(2 if why else 0)
