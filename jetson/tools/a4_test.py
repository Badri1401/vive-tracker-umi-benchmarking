#!/usr/bin/env python3
"""A4 corner test: 4 corners, 3 runs, turned 120 degrees each run.

    python3 a4_test.py L             # one tracker (names from ~/vive_recordings/trackers.json)
    python3 a4_test.py L R cam       # several trackers fixed to ONE rigid plate, measured together

With a plate, one reference point of the plate goes on the corner. Uses a copy of the saved
calibration with calibration off, so nothing changes. Close the dashboard first.
"""
import argparse, csv, json, math, shutil, signal, subprocess, tempfile, threading, time
from itertools import combinations
from pathlib import Path

HOME = Path.home()
CLI = HOME / "libsurvive/bin/survive-cli"


class Trackers:
    """Reads the poses of the named trackers (by serial number) from survive-cli."""

    def __init__(self, serials):
        """serials: {name: serial number}"""
        work = Path(tempfile.mkdtemp()) / "config.json"
        shutil.copy(HOME / ".config/libsurvive/config.json", work)
        self.serials, self.codes, self.lock = serials, {}, threading.Lock()
        self.poses = {n: [] for n in serials}
        self.proc = subprocess.Popen(
            ["stdbuf", "-oL", str(CLI), "--record-stdout", "--configfile", str(work), "--disable-calibrate"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            text=True, errors="replace", start_new_session=True)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            p = line.split()
            if len(p) < 3:
                continue
            if p[2] == "CONFIG":
                for name, serial in self.serials.items():
                    if f'"{serial}"' in line:
                        self.codes[p[1]] = name
            elif p[2] == "POSE" and p[1] in self.codes and len(p) >= 10:
                with self.lock:
                    self.poses[self.codes[p[1]]].append([float(x) for x in p[3:10]])

    def measure(self, settle=2.0, seconds=3.0):
        """{name: (median position, mean quaternion, 95 % spread in mm)}, or None for a name without data."""
        time.sleep(settle)
        with self.lock:
            for got in self.poses.values():
                got.clear()
        time.sleep(seconds)
        with self.lock:
            data = {n: list(g) for n, g in self.poses.items()}
        return {n: summary(g) if len(g) >= 50 else None for n, g in data.items()}

    def stop(self):
        self.proc.send_signal(signal.SIGINT)
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def summary(got):
    pos = [sorted(c)[len(c) // 2] for c in list(zip(*got))[:3]]
    ref = got[0][3:]
    quats = [q[3:] if sum(a * b for a, b in zip(q[3:], ref)) >= 0 else [-a for a in q[3:]] for q in got]
    q = [sum(c) for c in zip(*quats)]
    q = [a / math.hypot(*q) for a in q]
    d = sorted(math.dist(g[:3], pos) for g in got)
    return pos, q, d[int(0.95 * len(d))] * 1000


def turn_deg(a, b):
    return math.degrees(2 * math.acos(min(1.0, abs(sum(x * y for x, y in zip(a, b))))))


def report(points, quats, width, length):
    """points[run][corner] in metres. width is side 1-2 (and 3-4), length side 2-3 (and 1-4)."""
    diag = math.hypot(width, length)
    true = {(0, 1): width, (1, 2): length, (2, 3): width, (0, 3): length, (0, 2): diag, (1, 3): diag}
    mean = [[sum(run[c][i] for run in points) / len(points) for i in range(3)] for c in range(4)]
    lines = ["Distance error in mm (measured minus true)",
             "pair  true mm " + "".join(f"  run {r + 1}" for r in range(len(points))) + "  mean of runs"]
    errors = []
    for (a, b), t in sorted(true.items()):
        per_run = [math.dist(run[a], run[b]) * 1000 - t for run in points]
        errors += per_run
        lines.append(f"{a + 1}-{b + 1}  {t:7.1f} " + "".join(f"{e:+7.2f}" for e in per_run)
                     + f"  {math.dist(mean[a], mean[b]) * 1000 - t:+7.2f}")
    rms = math.sqrt(sum(e * e for e in errors) / len(errors))
    lines.append(f"Single runs: RMS {rms:.2f} mm, worst {max(map(abs, errors)):.2f} mm")
    lines.append("\nDistance of each run's point from the 3-run mean, mm (mostly the offset from the "
                 "turning centre; it should be about equal at all corners)")
    for c in range(4):
        lines.append(f"corner {c + 1}: " + "  ".join(f"{math.dist(run[c], mean[c]) * 1000:6.2f}" for run in points))
    z = [m[2] * 1000 for m in mean]
    lines.append("\nHeight of the corners, mm above corner 1: " + "  ".join(f"{v - z[0]:+.2f}" for v in z))
    lines.append("Measured turn from run 1, degrees (mean of corners): " + "  ".join(
        f"run {r + 1}: {sum(turn_deg(quats[0][c], quats[r][c]) for c in range(4)) / 4:.1f}"
        for r in range(1, len(points))))
    return "\n".join(lines)


def spacing(points):
    """points[name][run][corner]. The distances between trackers on a rigid plate should not change."""
    lines = ["Distance between trackers over all placements, mm (a rigid plate: any change is error)",
             "pair          mean   std dev   max-min"]
    for a, b in combinations(points, 2):
        d = [math.dist(p, q) * 1000 for ra, rb in zip(points[a], points[b]) for p, q in zip(ra, rb)]
        m = sum(d) / len(d)
        sd = math.sqrt(sum((x - m) ** 2 for x in d) / len(d))
        lines.append(f"{a + ' - ' + b:10s} {m:8.2f} {sd:8.2f} {max(d) - min(d):9.2f}")
    return "\n".join(lines)


def save(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("run angle_deg corner tracker x_m y_m z_m qw qx qy qz spread95_mm".split())
        w.writerows(rows)


def problem(got, points, quats, run, corner):
    """Why this placement cannot be used, or None."""
    for name, value in got.items():
        if value is None:
            return f"No data from {name}: is it on and seen by a station?"
        if value[2] > 1.0:
            return f"{name} moved ({value[2]:.1f} mm)."
    name = next(iter(got))
    pos, q, _ = got[name]
    for k, p in enumerate(points[name][run]):
        if math.dist(p, pos) < 0.1:
            return f"Same spot as corner {k + 1}. Move to corner {corner + 1}."
    if corner and turn_deg(quats[name][run][0], q) > 15:
        return f"Turned {turn_deg(quats[name][run][0], q):.0f} deg. Face it the same way as at corner 1."
    if run and not corner and turn_deg(quats[name][run - 1][0], q) < 90:
        return "Not turned yet. Turn 120 deg for this run."
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trackers", nargs="+", help="L, R and/or cam")
    ap.add_argument("--width", type=float, default=210.0, help="short side in mm, as measured")
    ap.add_argument("--length", type=float, default=297.0, help="long side in mm, as measured")
    ap.add_argument("--out", type=Path, default=HOME / "vive_recordings")
    ap.add_argument("--loose", action="store_true", help="trackers not fixed together: each moves one corner along")
    args = ap.parse_args()
    known = {n: s for s, n in json.loads((HOME / "vive_recordings/trackers.json").read_text()).items()}
    if unknown := [n for n in args.trackers if n not in known]:
        ap.error(f"unknown tracker {unknown}; known: {', '.join(known)}")
    names = list(dict.fromkeys(args.trackers))

    args.out.mkdir(parents=True, exist_ok=True)
    tag = "-".join(names)
    partial = args.out / f"a4_{tag}_unfinished.csv"
    tracker = Trackers({n: known[n] for n in names})
    points, quats, rows = {n: [] for n in names}, {n: [] for n in names}, []
    try:
        print("Starting libsurvive, 10 s ...")
        time.sleep(10)
        for run, angle in enumerate((0, 120, 240)):
            for n in names:
                points[n].append([])
                quats[n].append([])
            for corner in range(4):
                while True:
                    input(f"\nRun {run + 1} ({angle} deg), corner {corner + 1}: place, let go, press Enter ")
                    got = tracker.measure()
                    why = problem(got, points, quats, run, corner)
                    if not why:
                        break
                    print(f"  {why} Try again.")
                for n, (pos, q, spread) in got.items():
                    points[n][run].append(pos)
                    quats[n][run].append(q)
                    rows.append([run + 1, angle, corner + 1, n, *pos, *q, spread])
                    print(f"  {n:4s} x {pos[0]:.4f}  y {pos[1]:.4f}  z {pos[2]:.4f} m, spread {spread:.2f} mm")
                save(partial, rows)
    finally:
        tracker.stop()

    parts = [f"Sheet {args.width} x {args.length} mm"]
    for n in names:
        # Which side this tracker walked first is read from the data (loose trackers can differ).
        width, length = args.width, args.length
        first = math.dist(points[n][0][0], points[n][0][1]) * 1000
        if abs(first - length) < abs(first - width):
            width, length = length, width
        parts.append(f"=== Tracker {n} ({known[n]}), side 1-2 = {width} mm ===\n"
                     + report(points[n], quats[n], width, length))
    if len(names) > 1 and not args.loose:
        parts.append(spacing(points))
    text = "\n\n".join(parts)
    base = args.out / f"a4_{tag}_{time.strftime('%Y%m%d_%H%M%S')}"
    partial.rename(f"{base}.csv")
    Path(f"{base}.txt").write_text(text + "\n")
    print(f"\n{text}\n\nSaved {base}.csv and .txt")


if __name__ == "__main__":
    main()
