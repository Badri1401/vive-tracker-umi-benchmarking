#!/usr/bin/env python3
"""Live 3D view, metrics and data logging for Vive trackers, on top of survive-cli.

    python3 tools/live_tracker/live_tracker.py            live, opens the page in a browser
    python3 tools/live_tracker/live_tracker.py --playback FILE.rec.gz   replay, no hardware needed

Nothing is saved until Record is pressed on the page. Each recording gets its own folder in ~/vive_recordings:
trackers.csv has all trackers side by side, poses.csv every single position. The saved calibration is only read: survive-cli works on a
copy of it, with calibration switched off. Only the triangle check needs more than the standard library (numpy).
"""
import argparse
import csv
import ctypes
import gzip
import json
import math
import os
import queue
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLI = HERE.parent.parent / "bin" / "survive-cli"
CONFIG = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "libsurvive" / "config.json"

NOISE = re.compile(r"\bconfidence\b|MPFIT success|^Info: ")   # hundreds of lines a second; "Info:" lines repeat the LOG ones
HISTORY_S = 60      # sent to a page when it connects
SEEN_S = 0.25       # a station counts as seen if its light hit the tracker this recently
GAP_S = 0.1         # a longer pause between poses counts as a dropout
STILL_M_S = 0.02    # below this speed the tracker counts as still
PATH_STEP_M = 0.002 # ignore smaller steps, or noise adds up to fake distance
HOLD_S = 4.0        # triangle check: rest this long at a corner to record it
REST_M = 0.002      # triangle check: resting means staying within this distance

POSE_COLS = ["epoch_s", "t_s", "tracker", "x_m", "y_m", "z_m", "qw", "qx", "qy", "qz", "roll_deg", "pitch_deg",
             "yaw_deg", "vx_m_s", "vy_m_s", "vz_m_s", "speed_m_s", "wx_rad_s", "wy_rad_s", "wz_rad_s",
             "stations_seen"]
SETUP = {"CONFIG", "IMU_SCALES", "LH_POSE", "LH_UP"}   # stream lines that describe the devices
ROW_S = 0.01        # trackers.csv: one row every 10 ms with all trackers side by side
ROW_DELAY_S = 0.15  # trackers.csv: wait this long, so that every tracker's data for that moment has arrived
ROW_PARTS = ["x_mm", "y_mm", "z_mm", "roll_deg", "pitch_deg", "yaw_deg", "speed_mm_s", "stations_seen"]
MARK_COLS = ["mark", "epoch_s", "t_s", "tracker", "x_m", "y_m", "z_m", "spread_mm", "samples", "from_previous_mm",
             "dx_mm", "dy_mm", "dz_mm", "stations_seen"]


def rpy_deg(w, x, y, z):
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return [math.degrees(a) for a in (roll, pitch, yaw)]


def same_calibration(a, b):
    """True if two config files place the same stations at the same spots. survive-cli rounds when it rewrites a file."""
    def stations(file):
        blocks = re.findall(r'"lighthouse\d+":\{(.*?)\n\}', Path(file).read_text(), re.S)
        return {re.search(r'"id":"(\d+)"', x)[1]: [float(v) for v in re.findall(r'"([^"]+)"', re.search(r'"pose":\[(.*?)\]', x)[1])] for x in blocks}
    a, b = stations(a), stations(b)
    return bool(a) and a.keys() == b.keys() and all(abs(x - y) < 1e-5 for k in a for x, y in zip(a[k], b[k]))


class Names:
    """Gives each tracker a lasting name (L, R) by its serial number. libsurvive's own names (WM0, WM1) follow the order in
    which it finds the dongles, so they can swap between runs."""

    def __init__(self, file, save=True):
        self.file, self.save = file, save
        try:
            self.known = json.loads(file.read_text())
        except (OSError, ValueError):
            self.known = {}

    def get(self, serial):
        if serial not in self.known:
            free = ("L", "R", *(f"Tracker {n}" for n in range(3, 99)))
            self.known[serial] = next(n for n in free if n not in self.known.values())
            if self.save:
                self.file.write_text(json.dumps(self.known, indent=2) + "\n")
        return self.known[serial]


class Rows:
    """Writes trackers.csv: one row for each moment, one block of columns for each tracker, then the distance between
    the first two. Positions are from the base point, as on the page. Add the base columns to get room coordinates.
    The trackers report at different moments, so each one is interpolated to the time of the row. A tracker without
    data at that moment gets empty cells, never a guess."""

    def __init__(self, file, names, start):
        self.file, self.names, self.start, self.k, self.count = file, sorted(names), start, 0, 0
        self.open()

    def header(self):
        head = ["date_time", "t_s"] + [f"{n.replace(' ', '')}_{p}" for n in self.names for p in ROW_PARTS]
        if len(self.names) > 1:
            head += ["distance_mm", "dx_mm", "dy_mm", "dz_mm"]
        return head + ["base_x_mm", "base_y_mm", "base_z_mm"]

    def open(self):
        self.out = open(self.file, "w", newline="")
        self.csv = csv.DictWriter(self.out, self.header(), restval="")
        self.csv.writeheader()

    def add_name(self, name):
        """A tracker that was never used before needs new columns, so the rows so far are written again."""
        if name in self.names:
            return
        self.out.close()
        old = self.file.with_suffix(".tmp")
        self.file.rename(old)
        self.names = sorted(self.names + [name])
        self.open()
        with open(old, newline="") as f:
            self.csv.writerows(csv.DictReader(f))
        old.unlink()

    @staticmethod
    def at(samples, t):
        """The tracker's state at time t, or None if it was not tracked then."""
        while len(samples) > 1 and samples[1][0] <= t:
            samples.popleft()
        if len(samples) < 2 or samples[0][0] > t or samples[1][0] - samples[0][0] > GAP_S:
            return None
        (t0, p0, q0, v0, n0), (t1, p1, q1, v1, n1) = samples[0], samples[1]
        k = (t - t0) / (t1 - t0)
        mix = lambda a, b: [x + (y - x) * k for x, y in zip(a, b)]
        if sum(a * b for a, b in zip(q0, q1)) < 0:
            q1 = [-x for x in q1]
        q = mix(q0, q1)
        size = math.hypot(*q) or 1
        speed = None if v0 is None or v1 is None else v0 + (v1 - v0) * k
        return mix(p0, p1), rpy_deg(*(x / size for x in q)), speed, min(n0, n1)

    def write(self, now, epoch0, trackers, zero):
        zero = zero or [0, 0, 0]
        while self.start + self.k * ROW_S <= now - ROW_DELAY_S:
            t = self.start + self.k * ROW_S
            self.k += 1
            states = {n: s for n in self.names if n in trackers and (s := self.at(trackers[n].samples, t))}
            if not states:
                continue
            wall = epoch0 + t
            row = {"date_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(wall)) + ".%03d" % (wall % 1 * 1000), "t_s": "%.2f" % (t - self.start)}
            for n, (pos, rpy, speed, seen) in states.items():
                cells = [*("%.3f" % ((a - b) * 1000) for a, b in zip(pos, zero)), *("%.3f" % a for a in rpy),
                         "" if speed is None else "%.2f" % (speed * 1000), seen]
                row.update({f"{n.replace(' ', '')}_{p}": c for p, c in zip(ROW_PARTS, cells)})
            if len(self.names) > 1 and all(n in states for n in self.names[:2]):
                d = [(b - a) * 1000 for a, b in zip(states[self.names[0]][0], states[self.names[1]][0])]
                row.update(distance_mm="%.3f" % math.hypot(*d), dx_mm="%.3f" % d[0], dy_mm="%.3f" % d[1], dz_mm="%.3f" % d[2])
            row.update({f"base_{a}_mm": "%.3f" % (z * 1000) for a, z in zip("xyz", zero)})
            self.csv.writerow(row)
            self.count += 1


class Recording:
    """The files of one recording, from Record to Stop."""

    def __init__(self, session, auto=False):
        self.start, self.epoch0, self.auto = session.t, session.epoch0, auto   # auto: started by the triangle check
        base = session.out / (time.strftime("recording_%Y%m%d_%H%M%S") + ("" if session.mode == "live" else "_" + session.mode))
        self.folder, n = base, 2
        while self.folder.exists():
            self.folder, n = base.with_name(f"{base.name}_{n}"), n + 1
        self.folder.mkdir(parents=True)
        if session.calibration and session.calibration.exists():
            shutil.copy(session.calibration, self.folder / "calibration.json")
        self.pose_file = open(self.folder / "poses.csv", "w", newline="")
        self.pose_csv = csv.writer(self.pose_file)
        self.pose_csv.writerow(POSE_COLS)
        self.mark_file = open(self.folder / "marks.csv", "w", newline="")
        self.mark_csv = csv.writer(self.mark_file)
        self.mark_csv.writerow(MARK_COLS)
        self.rows = Rows(self.folder / "trackers.csv", [*session.names.known.values()] or [*session.trackers], self.start)
        self.raw = gzip.open(self.folder / "raw.rec.gz", "wt", compresslevel=1) if session.keep_raw else None
        if self.raw:   # a replay needs the setup of the devices, which was sent before the recording began
            self.raw.writelines(session.setup.values())
        self.marks, self.stats = 0, {}
        self.before = {n: (tr.poses, tr.dropouts, tr.path, dict(tr.hits)) for n, tr in session.trackers.items()}

    def pose(self, t, tr, v, speed, seen):
        blank = ["", "", ""]
        self.pose_csv.writerow(
            ["%.6f" % (self.epoch0 + t), "%.6f" % (t - self.start), tr.name, *("%.6f" % x for x in v), *("%.3f" % a for a in tr.rpy),
             *(["%.6f" % x for x in tr.vel] if tr.vel else blank), "%.6f" % speed if tr.vel else "",
             *(["%.6f" % x for x in tr.ang] if tr.ang else blank), seen])
        s = self.stats.setdefault(tr.name, {"lo": tr.pos, "hi": tr.pos, "speed": 0.0})
        s["lo"], s["hi"] = [min(a, b) for a, b in zip(s["lo"], tr.pos)], [max(a, b) for a, b in zip(s["hi"], tr.pos)]
        s["speed"] = max(s["speed"], speed or 0.0)

    def files(self):
        return [f for f in (self.pose_file, self.mark_file, self.rows.out, self.raw) if f]

    def close(self, session, why):
        last = [tr.t for tr in session.trackers.values() if tr.t is not None and session.t - tr.t < GAP_S]
        if last:   # up to the last moment for which every tracker has data
            self.rows.write(min(last) + ROW_DELAY_S, self.epoch0, session.trackers, session.zero)
        for f in self.files():
            f.close()
        length = session.t - self.start
        summary = {"started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.epoch0 + self.start)),
                   "started_epoch_s": self.epoch0 + self.start, "start_on_raw_clock_s": self.start, "mode": session.mode,
                   "duration_s": round(length, 3), "ended": why, "marks": self.marks, "rows_in_trackers_csv": self.rows.count,
                   "base_xyz_m": session.zero, "trackers": {}, "stations": []}
        for name, tr in session.trackers.items():
            poses, dropouts, path, hits = self.before.get(name, (0, 0, 0.0, {}))
            s = self.stats.get(name, {"lo": None, "hi": None, "speed": 0.0})
            summary["trackers"][name] = {
                "serial": tr.serial, "name_in_raw_file": tr.code, "poses": tr.poses - poses,
                "rate_hz": round((tr.poses - poses) / length, 1) if length > 0 else None, "dropouts_over_100ms": tr.dropouts - dropouts,
                "distance_travelled_m": round(tr.path - path, 4), "max_speed_m_s": round(s["speed"], 4),
                "min_xyz_m": s["lo"], "max_xyz_m": s["hi"], "battery_percent": tr.battery,
                "light_hits_by_channel": {ch: n - hits.get(ch, 0) for ch, n in tr.hits.items()}}
        for st in session.stations.values():
            summary["stations"].append({k: st[k] for k in ("ch", "id", "pos", "quat", "syncs")})
        (self.folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def dongle_count():
    n = 0
    for dev in Path("/sys/bus/usb/devices").glob("*/idVendor"):
        try:
            n += dev.read_text().strip() == "28de" and (dev.parent / "idProduct").read_text().strip() in ("2101", "2102")
        except OSError:
            pass
    return n


def spread_mm(points):
    """3D standard deviation of a list of positions, in millimetres."""
    if len(points) < 2:
        return None
    return math.sqrt(sum(statistics.pvariance(axis) for axis in zip(*points))) * 1000


class Tracker:
    def __init__(self, name):
        self.name = name
        self.serial = self.code = self.battery = self.charging = None
        self.t = self.pos = self.quat = self.rpy = self.vel = self.ang = None
        self.history = deque()          # (t, x, y, z, speed)
        self.samples = deque()          # (t, position, rotation, speed, stations) not yet in trackers.csv
        self.fresh = []                 # points not yet sent to pages
        self.last_hit = {}              # channel -> t of last light hit
        self.hits = {}                  # channel -> total hits
        self.poses = self.dropouts = 0
        self.path = self.max_speed = 0.0
        self.anchor = self.lo = self.hi = None

    def speed(self):
        return math.hypot(*self.vel) if self.vel else None

    def seen(self, now):
        return sorted(ch for ch, t in self.last_hit.items() if now - t < SEEN_S)


class Triangle:
    """Follows the tracker round a right-angled triangle A, B, C, A... and records each corner it rests at."""

    def __init__(self, tracker, leg1, leg2, t):
        import triangle   # here so that everything else works without numpy
        self.math = triangle
        self.tracker, self.leg1, self.leg2 = tracker, leg1, leg2
        self.start, self.end = t, None
        self.visits, self.path, self.recent = [], [], deque()
        self.ref = self.since = None
        self.taken = self.blocked = False
        self.report = self.note = self.saved = self.code = None
        self.loaded = False

    def add(self, t, pos, stations):
        if self.end is not None:
            return
        if self.ref is None or math.dist(pos, self.ref) > REST_M:
            self.ref, self.since, self.taken = pos, t, False
            self.recent.clear()
        self.blocked = stations < 2
        if self.blocked:
            self.since = t   # a corner seen by one station is not good enough to calibrate with
            self.recent.clear()
            return
        self.recent.append((t, pos))
        if self.visits and (not self.path or math.dist(pos, self.path[-1][1]) >= 0.0005):
            self.path.append((t, pos))
        if not self.taken and t - self.since >= HOLD_S:
            self.taken = True
            self.corner(t)

    def corner(self, t):
        pts = [p for u, p in self.recent if u >= t - HOLD_S / 2]
        pos = [statistics.fmean(a) for a in zip(*pts)]
        size, name = min(self.leg1, self.leg2), None
        known = {v["name"]: v["pos"] for v in reversed(self.visits)}
        near = min(known, key=lambda n: math.dist(known[n], pos), default=None)
        if near and math.dist(known[near], pos) < 0.3 * size:
            name = near
        elif len(known) < 3:
            name = "ABC"[len(known)]
        self.note = None if name else "That stop was not near a corner, so it was ignored"
        if name and not (self.visits and self.visits[-1]["name"] == name):
            self.visits.append({"name": name, "t": t, "from": self.since, "pos": pos, "spread_mm": spread_mm(pts)})
            self.update()

    def update(self):
        self.report = self.math.compare([(v["name"], v["pos"]) for v in self.visits], [p for _, p in self.path], self.leg1, self.leg2)

    @classmethod
    def load(cls, file):
        """An earlier result, so that it can be shown again after a restart."""
        d = json.loads(file.read_text())
        # Results from before there were two trackers only say WM0. That was the tracker now called L.
        tri = cls("L" if d["tracker"] == "WM0" else d["tracker"], d["leg1_mm"] / 1000, d["leg2_mm"] / 1000, d["start_s"])
        tri.visits, tri.end, tri.saved = d["visits"], d["end_s"], file.stem
        tri.update()
        tri.report["path"] = d["report"]["path"]
        tri.loaded = True
        return tri

    def laps(self):
        return max(0, sum(v["name"] == "A" for v in self.visits) - 1)

    def state(self):
        last = self.visits[-1]["name"] if self.visits else "C"
        hold = 0 if self.taken or not self.recent else min(1, (self.recent[-1][0] - self.since) / HOLD_S)
        return {"tracker": self.tracker, "active": self.end is None, "next": "ABC"[("ABC".index(last) + 1) % 3], "hold": hold,
                "resting": self.taken, "blocked": self.blocked, "count": len(self.visits), "laps": self.laps(),
                "corners": {v["name"]: v["pos"] for v in self.visits}, "report": self.report, "note": self.note,
                "legs": [self.leg1 * 1000, self.leg2 * 1000], "saved": self.saved, "loaded": self.loaded}

    def finish(self, folder, t):
        self.end = t
        self.update()
        base = folder / ("triangle_" + time.strftime("%H%M%S"))
        self.saved = base.name
        with open(f"{base}.csv", "w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["t_s", "x_mm", "y_mm", "z_mm", "along_ab_mm", "across_mm", "out_of_plane_mm", "off_path_mm"])
            zero = self.visits[0]["pos"]
            flat, off = self.math.to_triangle([p for _, p in self.path], [(v["name"], v["pos"]) for v in self.visits], self.leg1, self.leg2)
            for (u, p), q, d in zip(self.path, flat, off):
                out.writerow(["%.6f" % u, *("%.3f" % ((a - b) * 1000) for a, b in zip(p, zero)), *("%.3f" % a for a in q), "%.3f" % d])
        Path(f"{base}.json").write_text(json.dumps(
            {"tracker": self.tracker, "code": self.code, "leg1_mm": self.leg1 * 1000, "leg2_mm": self.leg2 * 1000, "start_s": self.start, "end_s": self.end,
             "visits": self.visits, "report": self.report}, indent=2) + "\n")


class Session:
    """Parses the survive-cli stream and keeps the live state."""

    def __init__(self, out, mode, names, calibration=None, keep_raw=True):
        self.out, self.mode, self.names, self.calibration, self.keep_raw = out, mode, names, calibration, keep_raw
        self.setup = {}                     # (device, kind) -> line, needed at the start of a raw file
        self.rec = self.saved = None        # the running recording, and what the last one saved
        self.codes, self.waiting = {}, {}   # libsurvive's name -> Tracker, and -> when its data began
        self.dongles = 0
        self.lock = threading.Lock()
        self.trackers, self.stations, self.marks = {}, {}, []
        self.t = 0.0
        self.t_wall = time.monotonic()
        self.epoch0 = None
        self.rates, self.rate_base = {}, None
        self.triangle = self.zero = None
        self.ended = None
        self.closed = False
        self.log_file = open(out / "survive.log", "w")   # libsurvive's messages since the program started

    def log(self, line):
        if not NOISE.search(line):
            self.log_file.write(line)

    def feed(self, line):
        f = line.split()
        try:
            t = float(f[0])
            kind = f[2]
        except (IndexError, ValueError):
            self.log(line)
            return
        with self.lock:
            if self.closed:
                return
            if kind != "LOG" and f[1] != "OPTION":
                if kind in SETUP:
                    self.setup[f[1], kind] = line
                if self.rec and self.rec.raw:
                    self.rec.raw.write(line)
            try:
                self.record(t, f[1], kind, f)
            except (IndexError, ValueError):
                self.log("unreadable: " + line)

    def record(self, t, who, kind, f):
        if self.epoch0 is None:
            self.epoch0 = time.time() - t
        self.t, self.t_wall = max(self.t, t), time.monotonic()
        if self.rec and self.trackers:
            self.rec.rows.write(self.t, self.epoch0, self.trackers, self.zero)
        if kind in ("W", "POSE", "VELOCITY"):
            tr = self.tracker(who, t)
            if tr is None:
                return
        if kind == "W":
            ch = int(f[3])
            tr.last_hit[ch] = t
            tr.hits[ch] = tr.hits.get(ch, 0) + 1
        elif kind == "Y":
            self.station(int(f[3]))["syncs"] += 1
        elif kind == "POSE":
            self.pose(t, tr, [float(v) for v in f[3:10]])
        elif kind == "VELOCITY":
            v = [float(x) for x in f[3:9]]
            tr.vel, tr.ang = v[:3], v[3:]
            tr.max_speed = max(tr.max_speed, tr.speed())
        elif kind == "LH_POSE":
            st = self.station(int(who))
            v = [float(x) for x in f[3:10]]
            st.update(pos=v[:3], quat=v[3:], id="%08x" % int(f[10]))
        elif kind == "CONFIG":
            m = re.search(r'"device_serial_number": *"([^"]+)"', " ".join(f))
            if m:
                self.identify(who, m[1])
        elif kind == "LOG":
            m = re.search(r"(\w+) Battery charge (\d+)%\((\w+)", " ".join(f))
            if m and m[1] in self.codes:
                tr = self.codes[m[1]]
                tr.battery, tr.charging = int(m[2]), m[3] == "Charging"
            self.log(" ".join(f) + "\n")

    def identify(self, code, serial):
        name = self.names.get(serial) if serial else code
        tr = self.trackers.setdefault(name, Tracker(name))
        if self.rec:
            self.rec.rows.add_name(name)
        tr.serial, tr.code = serial, code
        self.codes[code] = tr
        self.trackers = dict(sorted(self.trackers.items()))
        return tr

    def tracker(self, code, t):
        """The serial number comes just after the first data. Without one, libsurvive's name is used after 3 s."""
        if code in self.codes:
            return self.codes[code]
        return self.identify(code, None) if t - self.waiting.setdefault(code, t) > 3 else None

    def station(self, ch):
        return self.stations.setdefault(ch, {"ch": ch, "syncs": 0, "pos": None, "quat": None, "id": None})

    def pose(self, t, tr, v):
        if len(v) != 7 or not all(map(math.isfinite, v)):
            raise ValueError("bad pose")
        if tr.t is not None and t - tr.t > GAP_S:
            tr.dropouts += 1
        tr.t, tr.pos, tr.quat, tr.rpy = t, v[:3], v[3:], rpy_deg(*v[3:])
        tr.poses += 1
        tr.lo = [min(a, b) for a, b in zip(tr.lo or tr.pos, tr.pos)]
        tr.hi = [max(a, b) for a, b in zip(tr.hi or tr.pos, tr.pos)]
        tr.anchor = tr.anchor or tr.pos
        step = math.dist(tr.anchor, tr.pos)
        if step >= PATH_STEP_M:
            tr.path += step
            tr.anchor = tr.pos
        speed = tr.speed()
        point = (round(t, 4), *(round(p, 6) for p in tr.pos), round(speed or 0.0, 5))
        tr.history.append(point)
        tr.fresh.append(point)
        seen = len(tr.seen(t))
        tr.samples.append((t, tr.pos, tr.quat, speed, seen))
        if self.rec:
            self.rec.pose(t, tr, v, speed, seen)
        elif len(tr.samples) > 2:   # enough for the first row of the next recording
            tr.samples.popleft()
        while t - tr.history[0][0] > HISTORY_S:
            tr.history.popleft()
        if self.triangle and self.triangle.tracker == tr.name:
            self.triangle.add(t, tr.pos, seen)
            if self.triangle.visits and self.triangle.end is None:
                self.zero = self.triangle.visits[0]["pos"]

    def recording(self, action):
        with self.lock:
            if action == "start" and self.rec is None and not self.closed and self.epoch0 is not None:
                self.rec = Recording(self)
            elif action == "stop" and self.rec:
                if self.triangle and self.triangle.end is None:
                    return {"error": "Finish or cancel the triangle check first"}
                self.stop_recording("stopped by user")
            else:
                return {"error": "Nothing to record yet" if action == "start" and self.epoch0 is None else "Nothing to do"}
            return {"ok": True}

    def stop_recording(self, why):
        rec, self.rec = self.rec, None
        rec.close(self, why)
        self.saved = {"folder": str(rec.folder), "rows": rec.rows.count, "seconds": self.t - rec.start,
                      "bytes": sum(p.stat().st_size for p in rec.folder.iterdir())}

    def rec_state(self):
        r = self.rec
        return {"on": bool(r), "last": self.saved, "seconds": self.now() - r.start if r else None, "rows": r.rows.count if r else None,
                "folder": str(r.folder) if r else None, "bytes": sum(p.stat().st_size for p in r.folder.iterdir()) if r else None}

    def mark(self, name):
        """Save the average position over the last half second as a measurement point."""
        with self.lock:
            tr = self.trackers.get(name)
            now = self.now()
            if self.closed or tr is None or tr.t is None or now - tr.t > 0.5:
                return {"error": "No current position to mark"}
            pts = [p[1:4] for p in tr.history if tr.t - p[0] <= 0.5]
            pos = [statistics.fmean(a) for a in zip(*pts)]
            prev = next((m for m in reversed(self.marks) if m["tracker"] == name), None)
            delta = [(a - b) * 1000 for a, b in zip(pos, prev["pos"])] if prev else None
            m = {"n": len(self.marks) + 1, "tracker": name, "t": tr.t, "pos": pos, "spread": spread_mm(pts),
                 "delta": delta, "dist": math.hypot(*delta) if delta else None, "seen": len(tr.seen(now))}
            self.marks.append(m)
            if self.rec is None:
                return m
            self.rec.marks += 1
            self.rec.mark_csv.writerow(
                [m["n"], "%.6f" % (self.epoch0 + tr.t), "%.6f" % (tr.t - self.rec.start), name, *("%.6f" % x for x in pos),
                 "" if m["spread"] is None else "%.3f" % m["spread"], len(pts),
                 "%.3f" % m["dist"] if delta else "", *(["%.3f" % d for d in delta] if delta else ["", "", ""]),
                 m["seen"]])
            self.rec.mark_file.flush()
            return m

    def triangle_action(self, body):
        with self.lock:
            tri, action = self.triangle, body.get("action")
            if self.closed:
                return {"error": "The session has ended"}
            if action == "start":
                name, legs = body.get("tracker"), [body.get("leg1"), body.get("leg2")]
                if not all(isinstance(v, (int, float)) and 20 <= v <= 5000 for v in legs):
                    return {"error": "Sides must be between 20 and 5000 mm"}
                if name not in self.trackers or self.trackers[name].t is None:
                    return {"error": "No tracker position yet"}
                try:
                    self.triangle = Triangle(name, legs[0] / 1000, legs[1] / 1000, self.t)
                except ImportError:
                    return {"error": "The triangle check needs numpy: sudo apt install python3-numpy"}
                if self.rec is None:   # the check needs the raw data, so it is always recorded
                    self.rec = Recording(self, auto=True)
                self.triangle.code = self.trackers[name].code
                self.zero = self.trackers[name].pos
            elif action == "finish" and tri and tri.end is None:
                if not tri.laps() or not tri.report:
                    return {"error": "Go round at least once, resting at A, B, C and A again"}
                tri.finish(self.rec.folder, self.t)
                if self.rec.auto:
                    self.stop_recording("triangle check finished")
            elif action == "cancel":
                if self.rec and self.rec.auto:
                    self.stop_recording("triangle check cancelled")
                self.triangle = self.zero = None
            else:
                return {"error": "Nothing to do"}
            return {"ok": True}

    def now(self):
        """Current time on the stream's clock, which also moves on when no data arrives."""
        return self.t + (time.monotonic() - self.t_wall)

    def tick(self):
        """Once a second: refresh the rates and push the files to disk."""
        with self.lock:
            if self.closed:
                return
            wall = time.monotonic()
            totals = {("sync", ch): s["syncs"] for ch, s in self.stations.items()}
            for tr in self.trackers.values():
                totals["pose", tr.name] = tr.poses
                totals.update({("hit", tr.name, ch): n for ch, n in tr.hits.items()})
            if self.rate_base:
                then, old = self.rate_base
                self.rates = {k: (n - old.get(k, 0)) / (wall - then) for k, n in totals.items()}
            self.rate_base = (wall, totals)
            if self.triangle and self.triangle.end is None and self.triangle.report:
                self.triangle.update()
            self.dongles = dongle_count() if self.mode == "live" else 0
            if self.rec:
                for f in self.rec.files():
                    f.flush()
            self.log_file.flush()

    def static(self):
        return {"mode": self.mode, "marks": self.marks,
                "page": (HERE / "index.html").stat().st_mtime}

    def history(self):
        with self.lock:
            return {name: list(tr.history)[::2] for name, tr in self.trackers.items()}

    def snapshot(self):
        with self.lock:
            now, out = self.now(), {}
            for tr in self.trackers.values():
                pts, tr.fresh = tr.fresh, []
                if tr.pos is None:
                    out[tr.name] = {"pts": [], "waiting": True, "battery": tr.battery, "charging": tr.charging}
                    continue
                speed = tr.speed()
                still = speed is not None and speed < STILL_M_S
                recent = [p[1:4] for p in tr.history if now - p[0] <= 1] if still else []
                out[tr.name] = {
                    "pts": pts, "pos": tr.pos, "quat": tr.quat, "rpy": tr.rpy, "speed": speed,
                    "ang": math.degrees(math.hypot(*tr.ang)) if tr.ang else None,
                    "age": now - tr.t, "spread": spread_mm(recent), "rate": self.rates.get(("pose", tr.name)),
                    "poses": tr.poses, "dropouts": tr.dropouts, "path": tr.path, "seen": tr.seen(now),
                    "battery": tr.battery, "charging": tr.charging, "serial": tr.serial,
                    "hits": {ch: self.rates.get(("hit", tr.name, ch), 0) for ch in self.stations}}
            stations = [dict(s, rate=self.rates.get(("sync", ch), 0)) for ch, s in sorted(self.stations.items())]
            return {"t": now, "trackers": out, "stations": stations, "ended": self.ended, "dongles": self.dongles,
                    "zero": self.zero, "triangle": self.triangle.state() if self.triangle else None,
                    "rec": self.rec_state(), "free": shutil.disk_usage(self.out).free}

    def close(self):
        with self.lock:
            if self.closed:
                return
            if self.rec:
                if self.triangle and self.triangle.end is None:
                    self.triangle = None
                self.stop_recording(self.ended or "program closed")
            self.closed = True
            self.log_file.close()


class Hub:
    """Sends each snapshot to every open page. A slow page loses frames rather than slowing the others."""

    def __init__(self):
        self.clients, self.lock = set(), threading.Lock()

    def add(self):
        q = queue.Queue(maxsize=60)
        with self.lock:
            self.clients.add(q)
        return q

    def remove(self, q):
        with self.lock:
            self.clients.discard(q)

    def send(self, data):
        with self.lock:
            for q in self.clients:
                try:
                    q.put_nowait(data)
                except queue.Full:
                    pass


def make_handler(session, hub, stop):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, body, kind="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.reply(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/stream":
                self.stream()
            elif self.path == "/gripper":
                self.reply(200, (HERE / "gripper.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/gripper_model.json" and (HERE / "gripper_model.json").is_file():
                self.reply(200, (HERE / "gripper_model.json").read_bytes())
            else:
                self.reply(404, b"{}")

        def do_POST(self):
            # Other websites cannot add this header, so they cannot trigger marks.
            if self.path not in ("/mark", "/triangle", "/record") or self.headers.get("X-Live-Tracker") != "1":
                return self.reply(404, b"{}")
            body = self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 1000))
            try:
                body = json.loads(body)
                if self.path == "/mark":
                    result = session.mark(str(body["tracker"]))
                else:
                    result = session.recording(body.get("action")) if self.path == "/record" else session.triangle_action(body)
            except (ValueError, KeyError, TypeError, AttributeError):
                return self.reply(400, b'{"error": "Bad request"}')
            self.reply(409 if "error" in result else 200, json.dumps(result).encode())

        def stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            q = hub.add()
            try:
                hello = dict(session.static(), history=session.history())
                self.wfile.write(b"event: hello\ndata: " + json.dumps(hello).encode() + b"\n\n")
                while not stop.is_set():
                    try:
                        self.wfile.write(b"data: " + q.get(timeout=1) + b"\n\n")
                    except queue.Empty:
                        self.wfile.write(b": waiting\n\n")
            except OSError:
                pass
            finally:
                hub.remove(q)

    return Handler


def dongle_users():
    """Other programs that have a Valve USB device open."""
    nodes = set()
    for dev in Path("/sys/bus/usb/devices").glob("*/idVendor"):
        try:
            if dev.read_text().strip() == "28de":
                bus, num = (int((dev.parent / n).read_text()) for n in ("busnum", "devnum"))
                nodes.add("/dev/bus/usb/%03d/%03d" % (bus, num))
        except (OSError, ValueError):
            pass
    users = {}
    for fd in Path("/proc").glob("[0-9]*/fd/*"):
        try:
            if os.readlink(fd) in nodes:
                pid = fd.parts[2]
                users[pid] = Path("/proc", pid, "cmdline").read_bytes().replace(b"\0", b" ").decode().strip()
        except OSError:
            pass
    return bool(nodes), users


def dongle_nodes():
    """USB address of every Valve device. A replugged dongle gets a new one."""
    nodes = set()
    for dev in Path("/sys/bus/usb/devices").glob("*/idVendor"):
        try:
            if dev.read_text().strip() == "28de":
                nodes.add(tuple(int((dev.parent / n).read_text()) for n in ("busnum", "devnum")))
        except (OSError, ValueError):
            pass
    return nodes


def child_setup():
    # Ask Linux to stop survive-cli if this program dies, so that it never keeps the dongle to itself.
    ctypes.CDLL(None).prctl(1, signal.SIGINT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path.home() / "vive_recordings", help="where recordings go")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--lan", action="store_true", help="let other computers on the network open the page")
    ap.add_argument("--no-browser", action="store_true", help="do not open the page")
    ap.add_argument("--no-raw", action="store_true", help="do not save raw data, which is needed to replay or recalibrate")
    ap.add_argument("--playback", type=Path, metavar="FILE", help="replay a raw recording")
    args = ap.parse_args()

    if not CLI.exists():
        sys.exit(f"{CLI} is missing. Build libsurvive first by running make in {CLI.parent.parent}")
    if args.playback and not args.playback.is_file():
        sys.exit(f"No such recording: {args.playback}")
    live = not args.playback
    restarts = int(os.environ.get("LIVE_TRACKER_RESTARTS", "0"))
    if live:
        if "LIVE_TRACKER_RESTARTS" in os.environ and not dongle_nodes():
            print("Waiting for a dongle to be plugged in...", flush=True)
            while not dongle_nodes():
                time.sleep(1)
            time.sleep(2)
        found, users = dongle_users()
        if not found:
            sys.exit("No Vive dongle or tracker found on USB. Check the cable, then: lsusb | grep 28de")
        if users:
            who = "\n".join(f"  pid {pid}: {cmd}" for pid, cmd in users.items())
            sys.exit(f"Another program is using the dongle. Stop it first:\n{who}")
        if not CONFIG.exists() or '"PositionSet":"1"' not in CONFIG.read_text():
            sys.exit(f"No calibration in {CONFIG}. Run survive-cli --force-calibrate first.")

    # Take the port before touching the dongle, so a second copy fails early.
    stop, hub = threading.Event(), Hub()
    host = "0.0.0.0" if args.lan else "127.0.0.1"
    ThreadingHTTPServer.daemon_threads = True
    try:
        server = ThreadingHTTPServer((host, args.port), BaseHTTPRequestHandler)
    except OSError as e:
        sys.exit(f"Cannot use port {args.port}: {e.strerror}. Is the tracker page already running? Try --port")

    mode = "live" if live else "playback"
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    work = tempfile.TemporaryDirectory(prefix="live_tracker_")   # survive-cli rewrites its config file, so it gets a copy
    config = Path(work.name) / "calibration.json"
    session = Session(out, mode, Names(out / "trackers.json", save=live), config, not args.no_raw)
    if live:   # positions only compare while the calibration is the same
        past = max(out.glob("*/triangle_*[0-9].json"), key=lambda p: p.stat().st_mtime, default=None)
        try:
            if past and same_calibration(past.parent / "calibration.json", CONFIG):
                session.triangle = Triangle.load(past)
                session.zero = session.triangle.visits[0]["pos"]
        except (OSError, ValueError, KeyError, TypeError, ImportError) as e:
            print(f"Could not load the last triangle result: {e}")
    cmd = ["stdbuf", "-oL", str(CLI), "--record-stdout", "--v", "110",   # 110 includes the battery level
            "--configfile", str(config),
           "--disable-calibrate"]
    if CONFIG.exists():
        shutil.copy(CONFIG, config)
    if args.playback:
        cmd += ["--playback", str(args.playback.resolve())]

    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    # A new session keeps Ctrl+C from reaching survive-cli twice: it is stopped below instead.
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            text=True, errors="replace", start_new_session=True, preexec_fn=child_setup)

    started, at_start, restart = time.monotonic(), dongle_nodes(), threading.Event()

    def read():
        for line in proc.stdout:
            session.feed(line)
        code = proc.wait()
        if not stop.is_set():
            session.ended = "playback finished" if args.playback and code == 0 else f"survive-cli stopped (code {code})"
            # A crash (one unplugged dongle is enough) ends tracking for all trackers, so start over.
            if live and (time.monotonic() - started > 60 or restarts < 5):
                print(f"{session.ended}. Restarting...", flush=True)
                restart.set()
                stop.set()
            else:
                print(f"{session.ended}. Press Ctrl+C to close.", flush=True)
        session.close()

    def publish():
        last_tick = 0
        while not stop.wait(1 / 30):
            if time.monotonic() - last_tick >= 1:
                last_tick = time.monotonic()
                session.tick()
                # survive-cli does not pick up a replugged dongle. Never cut a running recording for this.
                if live and not session.rec and not session.ended and dongle_nodes() - at_start:
                    print("A dongle was plugged in. Restarting...", flush=True)
                    restart.set()
                    stop.set()
            hub.send(json.dumps(session.snapshot()).encode())

    reader = threading.Thread(target=read)
    reader.start()
    threading.Thread(target=publish, daemon=True).start()
    server.RequestHandlerClass = make_handler(session, hub, stop)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    url = f"http://localhost:{args.port}/"
    print(f"Live view:  {url}\nPress Record on the page to save data in {out}\nPress Ctrl+C to stop.", flush=True)
    if args.lan:
        print(f"Other computers can open it on this computer's address, port {args.port}.", flush=True)
    if not args.no_browser and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()

    stop.wait()
    print("\nStopping...", flush=True)
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
    reader.join(10)
    session.close()
    server.server_close()
    for tr in session.trackers.values():
        print(f"{tr.name}: {tr.poses} poses, {tr.dropouts} dropouts, {tr.path:.3f} m travelled")
    if session.saved:
        print(f"Last recording: {session.saved['folder']}")
    if restart.is_set():
        work.cleanup()
        os.environ["LIVE_TRACKER_RESTARTS"] = "0" if time.monotonic() - started > 60 else str(restarts + 1)
        time.sleep(3)
        again = [a for a in sys.argv if a != "--no-browser"] + ["--no-browser"]   # the page reconnects by itself
        os.execv(sys.executable, [sys.executable, "-u", *again])


if __name__ == "__main__":
    main()
