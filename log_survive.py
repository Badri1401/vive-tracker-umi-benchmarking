"""Record Vive Tracker poses from libsurvive into vive.csv, stations.csv and vive.json.

    python log_survive.py --list --rig rig.json
    python log_survive.py --out takes/still_1/vive --rig rig.json --seconds 600

Same options and files as log_vive.py, whose recorder is used unchanged; only the source of the poses
differs (libsurvive on this Jetson, not SteamVR). Close the dashboard first. Written for this Jetson,
not part of the original repository. Say in every report that the reference was libsurvive.

What differs from SteamVR, and matters:
 * Poses are libsurvive's "head" frame. That it equals SteamVR's tracker frame is not verified
   (check: the axes take and calib_offsets).
 * The row stamped t holds the pose of about t - 30 ms, interpolated. The fixed delay is taken out by
   the twist sync.
 * Station poses come from the saved calibration, so a pushed station is NOT noticed. Tape-mark them.
   universe_id is a number made from the calibration: takes of two calibrations will not be mixed.
"""
from __future__ import annotations

import bisect
import collections
import hashlib
import math
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import log_vive as lv

SURVIVE = Path.home() / "libsurvive"
CONFIG = Path.home() / ".config/libsurvive/config.json"
DELAY_S = 0.030       # the pose given out is this old, so that there is one before and one after it
MAX_STEP_S = 0.05     # two poses farther apart than this are not interpolated
SETTLE_S = 10.0       # libsurvive's first poses can still be settling; none are recorded
SEEN_S = 0.2          # without light from a station for this long the pose is motion sensor only: not valid
GONE_S = 1.0          # no pose for this long: not connected


def y_up_quat(q):
    """libsurvive (z up, w x y z) -> the y-up world of SteamVR: turn -90 degrees about x."""
    s = math.sqrt(0.5)
    w, x, y, z = q
    return (s * (w + x), s * (x - w), s * (y + z), s * (z - y))


def y_up_vec(v):
    return (v[0], v[2], -v[1])


def matrix(pos, q):
    """3x4 matrix in the y-up world from a libsurvive position and quaternion."""
    w, x, y, z = y_up_quat(q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    p = y_up_vec(pos)
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), p[0]],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), p[1]],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), p[2]]]


class Device:
    def __init__(self, kind, serial="", model=""):
        self.kind, self.serial, self.model = kind, serial, model
        self.times = collections.deque(maxlen=200)    # libsurvive's clock
        self.poses = collections.deque(maxlen=200)    # (pos, quat)
        self.velocity = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        self.light = -1e9
        self.pose = None                              # stations: fixed (pos, quat)


class Survive:
    """Reads survive-cli and offers the few calls log_vive makes on SteamVR."""

    def __init__(self):
        cli = SURVIVE / "bin/survive-cli"
        if not cli.is_file():
            raise lv.Stop("no_survive", f"{cli} is missing. Build libsurvive first.")
        if not CONFIG.is_file():
            raise lv.Stop("no_station", f"{CONFIG} is missing: the stations are not calibrated (step 5).")
        if subprocess.run(["pgrep", "-x", "survive-cli"], capture_output=True).returncode == 0:
            raise lv.Stop("no_survive", "Another program uses the trackers. Close the dashboard and survive-cli.")
        self.work = Path(tempfile.mkdtemp(prefix="log_survive_"))
        shutil.copy(CONFIG, self.work / "config.json")       # the saved calibration is never written
        poses = re.findall(r'"pose":\[[^\]]*\]', CONFIG.read_text())
        self.universe = int(hashlib.sha256("".join(poses).encode()).hexdigest()[:15], 16)
        self.slots, self.codes, self.lock = [], {}, threading.Lock()
        self.offset = math.inf                               # host clock minus libsurvive's clock
        self.lows = collections.deque(maxlen=5)              # [second, smallest difference in it]
        self.proc = subprocess.Popen(
            ["stdbuf", "-oL", str(cli), "--record-stdout", "--configfile", str(self.work / "config.json"),
             "--disable-calibrate"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            text=True, errors="replace", start_new_session=True)  # Ctrl-C must not reach it before the log ends
        threading.Thread(target=self._read, daemon=True).start()

    # ------------------------------------------------------------ reading
    def _read(self):
        for line in self.proc.stdout:
            p = line.split(" ", 3)
            if len(p) < 4 or p[2] not in ("W", "POSE", "VELOCITY", "CONFIG", "LH_POSE"):
                continue
            try:
                self._line(float(p[0]), p[1], p[2], p[3], line)
            except (ValueError, IndexError):
                pass

    def _line(self, t, who, kind, rest, line):
        arrived = time.monotonic()
        with self.lock:
            if kind == "LH_POSE":
                v = rest.split()
                serial = "LHB-%08X" % int(v[7])
                station = next((d for d in self.slots if d.serial == serial), None)
                if station is None:
                    station = Device("station", serial, "base station (saved calibration)")
                    self.slots.append(station)
                station.pose = ([float(x) for x in v[:3]], [float(x) for x in v[3:7]])
                return
            if kind == "CONFIG":
                serial = re.search(r'"device_serial_number": *"([^"]+)"', line)
                model = re.search(r'"model_number": *"([^"]+)"', line)
                if serial and who not in self.codes:
                    self.codes[who] = Device("tracker", serial[1], model[1] if model else "")
                    self.slots.append(self.codes[who])
                return
            device = self.codes.get(who)
            if device is None:
                return
            # the smallest difference of the last 5 s: the two clocks may drift apart over a long take
            second, diff = int(arrived), arrived - t
            if not self.lows or self.lows[-1][0] != second:
                self.lows.append([second, diff])
            else:
                self.lows[-1][1] = min(self.lows[-1][1], diff)
            self.offset = min(low for _, low in self.lows)
            if kind == "W":
                device.light = t
            elif kind == "POSE":
                v = [float(x) for x in rest.split()[:7]]
                if len(v) == 7 and all(map(math.isfinite, v)) and (not device.times or t > device.times[-1]):
                    device.times.append(t)
                    device.poses.append((v[:3], v[3:]))
            else:
                v = [float(x) for x in rest.split()[:6]]
                device.velocity = (tuple(v[:3]), tuple(v[3:6]))

    # ------------------------------------------------------------ what log_vive calls
    def getDeviceToAbsoluteTrackingPose(self, origin, predicted_s, out):
        with self.lock:
            now = time.monotonic() - self.offset if math.isfinite(self.offset) else 0.0
            for device, pose in zip(self.slots, out):
                self._fill(device, pose, now)

    def _fill(self, device, pose, now):
        pose.bPoseIsValid, pose.eTrackingResult = False, 1
        pose.vVelocity.v, pose.vAngularVelocity.v = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        if device.kind == "station":
            pose.bDeviceIsConnected = pose.bPoseIsValid = True
            pose.eTrackingResult = 200
            pose.mDeviceToAbsoluteTracking.m = matrix(*device.pose)
            return
        pose.bDeviceIsConnected = bool(device.times) and now - device.times[-1] < GONE_S
        if not device.times:
            pose.mDeviceToAbsoluteTracking.m = [[0.0] * 4 for _ in range(3)]
            return
        t = now - DELAY_S
        k = bisect.bisect_right(device.times, t)
        if 0 < k < len(device.times) and device.times[k] - device.times[k - 1] <= MAX_STEP_S:
            t0, t1 = device.times[k - 1], device.times[k]
            (p0, q0), (p1, q1) = device.poses[k - 1], device.poses[k]
            a = (t - t0) / (t1 - t0)
            if sum(i * j for i, j in zip(q0, q1)) < 0:
                q1 = [-x for x in q1]
            pos = [i + a * (j - i) for i, j in zip(p0, p1)]
            quat = [i + a * (j - i) for i, j in zip(q0, q1)]
            fresh = True
        else:                                                 # no pose on both sides: last one, not valid
            (pos, quat), fresh = device.poses[min(k, len(device.poses) - 1)], False
        pose.mDeviceToAbsoluteTracking.m = matrix(pos, quat)
        pose.vVelocity.v = y_up_vec(device.velocity[0])
        pose.vAngularVelocity.v = y_up_vec(device.velocity[1])
        pose.bPoseIsValid = fresh and now - device.light < SEEN_S
        pose.eTrackingResult = 200 if pose.bPoseIsValid else 101

    def getTrackedDeviceClass(self, slot):
        if slot >= len(self.slots):
            return 0
        c = lv.FakeConstants
        return c.TrackedDeviceClass_GenericTracker if self.slots[slot].kind == "tracker" \
            else c.TrackedDeviceClass_TrackingReference

    def getStringTrackedDeviceProperty(self, slot, prop):
        device = self.slots[slot]
        return device.serial if prop == lv.FakeConstants.Prop_SerialNumber_String else device.model

    def getUint64TrackedDeviceProperty(self, slot, prop):
        return self.universe

    def getTrackedDeviceActivityLevel(self, slot):
        return 1

    def getRawZeroPoseToStandingAbsoluteTrackingPose(self):
        return SimpleNamespace(m=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])

    def getRuntimeVersion(self):
        head = subprocess.run(["git", "-C", str(SURVIVE), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
        return f"libsurvive {head} (not SteamVR)"

    def pollNextEvent(self, event):
        if self.proc.poll() is not None:                     # survive-cli ended: close the log properly
            event.eventType = lv.FakeConstants.VREvent_Quit
            return True
        return False

    def acknowledgeQuit_Exiting(self):
        lv.say("\nlibsurvive (survive-cli) stopped.")

    def shutdown(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        shutil.rmtree(self.work, ignore_errors=True)


def new_poses():
    return [SimpleNamespace(mDeviceToAbsoluteTracking=SimpleNamespace(m=[[0.0] * 4 for _ in range(3)]),
                            vVelocity=SimpleNamespace(v=(0.0, 0.0, 0.0)),
                            vAngularVelocity=SimpleNamespace(v=(0.0, 0.0, 0.0)),
                            eTrackingResult=1, bPoseIsValid=False, bDeviceIsConnected=False)
            for _ in range(lv.FakeConstants.k_unMaxTrackedDeviceCount)]


def survive_api():
    source = Survive()
    time.sleep(SETTLE_S)
    return SimpleNamespace(
        c=lv.FakeConstants, vr=source, chaperone=None, openvr_version="none (libsurvive)", new_poses=new_poses,
        new_event=lambda: SimpleNamespace(eventType=0), property_error=lv.FakePropertyError,
        shutdown=source.shutdown, wait_s=12.0, list_s=2.0, lost_warn_s=lv.LOST_WARN_S, clock_step_ns=0)


if __name__ == "__main__":
    lv.real_api = survive_api
    sys.exit(lv.main())
