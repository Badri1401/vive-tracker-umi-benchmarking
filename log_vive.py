"""Record Vive Tracker poses from SteamVR into vive.csv, stations.csv and vive.json.

This is one file on purpose: copy it alone to the Vive PC. It needs Python 3.10 or newer and
`pip install openvr==2.12.1401`. SteamVR must already be running; this program never starts it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Callable

# Limits. SPEC 0.9 puts limits in vb/limits.py, but this file must run alone.  # SPEC?
POLL_HZ = 250.0              # SPEC 5.5
MIN_POLL_HZ = 200.0          # SPEC 7 "Vive log" (proposal)
RATE_CHECK_S = 2.0           # SPEC 5.5
MAX_CLOCK_STEP_NS = 100_000  # SPEC 7 "Vive log": 100 us (proposal)
WAIT_DEVICES_S = 10.0        # proposal: time for a tracker and a station to show up
LIST_SAMPLE_S = 1.0          # proposal: how long --list watches for valid poses
LOST_WARN_S = 10.0           # proposal: no valid tracker for this long gives a loud warning

NO_STATION_WARNING = ("Warning: SteamVR lists no base station, but a tracker has a valid pose, so "
                      "recording works. stations.csv stays empty and a moved station cannot be "
                      "checked from the log.")

ROLES = ("right", "left", "head", "reference")
ROLE_NAMES = {"right": "right gripper", "left": "left gripper", "head": "head",
              "reference": "camera stand"}
OUT_FILES = ("vive.csv", "stations.csv", "vive.json")
HEADER = ("poll,t_pc_ns,call_us,dev,connected,valid,result,activity,"
          + ",".join(f"m{r}{c}" for r in range(3) for c in range(4))
          + ",vx,vy,vz,wx,wy,wz\n")


class Stop(Exception):
    """Ends the run with `STOP [code]: text` and exit code 2, as vb/stop.py does."""

    def __init__(self, code: str, text: str) -> None:
        super().__init__(text)
        self.code = code
        self.text = text


def say(text: str, stream: Any = None) -> None:
    """A message, on stderr unless told otherwise. A closed terminal must not end a recording."""
    stream = stream or sys.stderr
    try:
        stream.write(text + "\n")
        stream.flush()
    except OSError:
        pass  # nobody is left to read it; the files matter more


# ---------------------------------------------------------------- OpenVR, real and replayed
# An "api" is the few things this program takes from the openvr package. The real one and the
# fake one have the same members, so every line below them is shared.

def real_api() -> SimpleNamespace:
    """Connect to a running SteamVR through the openvr package."""
    try:
        import openvr
        from openvr.version import __version__ as openvr_version
    except (ImportError, OSError) as error:
        raise Stop("openvr_missing",
                   f"The Python package openvr cannot be loaded ({type(error).__name__}: {error}). "
                   "Run: pip install openvr==2.12.1401 (with the same python you start this with; "
                   "it needs a 64-bit x86 PC).")
    try:
        # Background: meant not to start SteamVR by itself and to fail when it is not running.
        vr = openvr.init(openvr.VRApplication_Background)
    except openvr.OpenVRError as error:
        raise explain_init_error(type(error).__name__)
    try:
        chaperone = openvr.VRChaperone()
    except openvr.OpenVRError as error:
        say(f"Warning: no chaperone interface ({error}); 'stations moved' cannot be reported.")
        chaperone = None
    return SimpleNamespace(
        c=openvr, vr=vr, chaperone=chaperone, openvr_version=openvr_version,
        new_poses=lambda: (openvr.TrackedDevicePose_t * openvr.k_unMaxTrackedDeviceCount)(),
        new_event=openvr.VREvent_t,
        property_error=openvr.error_code.TrackedPropertyError,
        shutdown=openvr.shutdown, wait_s=WAIT_DEVICES_S, list_s=LIST_SAMPLE_S,
        lost_warn_s=LOST_WARN_S, clock_step_ns=0)


def explain_init_error(name: str) -> Stop:
    """Turn the class name of an OpenVR start error into what the user has to do."""
    if "NoServerForBackgroundApp" in name:
        text = ("SteamVR is not running. Start it with the VR button in Steam, wait until its "
                "window is open, then run this again.")
    elif "HmdNotFound" in name:
        text = ("SteamVR asks for a headset. Set \"requireHmd\": false in default.vrsettings "
                "(GUIDE.html, step 5), restart SteamVR, then run this again.")
    elif "InstallationNotFound" in name or "PathRegistryNotFound" in name:
        text = ("SteamVR was not found on this PC. Install Steam and SteamVR (GUIDE.html, step 5), "
                "start SteamVR once, then run this again.")
    else:
        text = (f"OpenVR could not start ({name}). Close SteamVR, start it again, then run "
                "this again.")
    return Stop("no_steamvr", text)


class FakeConstants:
    """Copies of openvr values, so that --fake works without the package (a test compares them)."""

    k_unMaxTrackedDeviceCount = 64
    TrackingUniverseRawAndUncalibrated = 2
    TrackingResult_Running_OK = 200
    TrackedDeviceClass_Invalid = 0
    TrackedDeviceClass_HMD = 1
    TrackedDeviceClass_Controller = 2
    TrackedDeviceClass_GenericTracker = 3
    TrackedDeviceClass_TrackingReference = 4
    Prop_ModelNumber_String = 1001
    Prop_SerialNumber_String = 1002
    Prop_CurrentUniverseId_Uint64 = 2004
    VREvent_Quit = 700
    ChaperoneCalibrationState_OK = 1
    ChaperoneCalibrationState_Warning_BaseStationMayHaveMoved = 101


class FakePropertyError(Exception):
    pass


class FakeSystem:
    """Stands in for IVRSystem and IVRChaperone; the scene comes from a JSON file.

    Keys, all optional: devices [{serial, class: tracker|station|hmd|controller, model, pos [x,y,z],
    appear_s, gone_s, valid, result}], universe_id, init_error (openvr class name), quit_s,
    chaperone [[t_s, state]], call_ms (how long one pose call takes), clock_step_ms,
    wait_s, list_s, lost_warn_s. A device may also have invalid_s [[from_s, to_s], ...].
    """

    CLASSES = {"hmd": 1, "controller": 2, "tracker": 3, "station": 4}

    def __init__(self, scene: dict) -> None:
        self.scene = scene
        self.devices = scene.get("devices", [])
        self.start = time.perf_counter()
        self.quit_sent = False
        self.quit_acknowledged = False

    def now(self) -> float:
        return time.perf_counter() - self.start

    def connected(self, device: dict) -> bool:
        gone = device.get("gone_s")
        return self.now() >= device.get("appear_s", 0) and (gone is None or self.now() < gone)

    def getDeviceToAbsoluteTrackingPose(self, origin: int, predicted_s: float, poses: list) -> None:
        assert origin == FakeConstants.TrackingUniverseRawAndUncalibrated and predicted_s == 0.0
        if self.scene.get("call_ms"):
            time.sleep(self.scene["call_ms"] / 1000.0)
        t = self.now()
        for i, pose in enumerate(poses):
            device = self.devices[i] if i < len(self.devices) else None
            on = device is not None and self.connected(device)
            pose.bDeviceIsConnected = on
            lost = on and any(a <= t < b for a, b in device.get("invalid_s", []))
            pose.bPoseIsValid = on and device.get("valid", True) and not lost
            pose.eTrackingResult = device.get("result", 200) if on else 1
            if not on:
                continue
            x, y, z = device.get("pos", [0.0, 0.0, 0.0])
            # A real tracker is never perfectly still; 0.1 mm of wobble keeps rows different.
            wobble = 0.0001 * math.sin(7.0 * t)
            pose.mDeviceToAbsoluteTracking.m = [[1.0, 0.0, 0.0, x + wobble],
                                                [0.0, 1.0, 0.0, y], [0.0, 0.0, 1.0, z]]
            pose.vVelocity.v = [0.0007 * math.cos(7.0 * t), 0.0, 0.0]
            pose.vAngularVelocity.v = [0.0, 0.0, 0.0]

    def getTrackedDeviceClass(self, index: int) -> int:
        return self.CLASSES[self.devices[index]["class"]] if index < len(self.devices) else 0

    def getStringTrackedDeviceProperty(self, index: int, prop: int) -> str:
        key = {FakeConstants.Prop_SerialNumber_String: "serial",
               FakeConstants.Prop_ModelNumber_String: "model"}[prop]
        if key not in self.devices[index]:
            raise FakePropertyError(key)
        return self.devices[index][key]

    def getUint64TrackedDeviceProperty(self, index: int, prop: int) -> int:
        if "universe_id" not in self.scene:
            raise FakePropertyError("universe_id")
        return self.scene["universe_id"]

    def getTrackedDeviceActivityLevel(self, index: int) -> int:
        return 1

    def getRawZeroPoseToStandingAbsoluteTrackingPose(self) -> Any:
        return SimpleNamespace(m=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])

    def getRuntimeVersion(self) -> str:
        return "fake"

    def pollNextEvent(self, event: Any) -> bool:
        quit_s = self.scene.get("quit_s")
        if quit_s is None or self.quit_sent or self.now() < quit_s:
            return False
        self.quit_sent = True
        event.eventType = FakeConstants.VREvent_Quit
        return True

    def acknowledgeQuit_Exiting(self) -> None:
        self.quit_acknowledged = True

    def getCalibrationState(self) -> int:
        state = FakeConstants.ChaperoneCalibrationState_OK
        for from_s, value in self.scene.get("chaperone", []):
            if self.now() >= from_s:
                state = value
        return state


def fake_api(path: str) -> SimpleNamespace:
    """The api of a replayed scene file."""
    try:
        with open(path, encoding="utf-8") as handle:
            scene = json.load(handle)
    except (OSError, ValueError) as error:
        raise Stop("fake_file",
                   f"Cannot read the fake device file {path}: {error}. Give a JSON file.")
    if scene.get("init_error"):
        raise explain_init_error(scene["init_error"])
    system = FakeSystem(scene)

    def new_poses() -> list:
        return [SimpleNamespace(mDeviceToAbsoluteTracking=SimpleNamespace(m=[[0.0] * 4] * 3),
                                vVelocity=SimpleNamespace(v=[0.0] * 3),
                                vAngularVelocity=SimpleNamespace(v=[0.0] * 3),
                                eTrackingResult=1, bPoseIsValid=False, bDeviceIsConnected=False)
                for _ in range(FakeConstants.k_unMaxTrackedDeviceCount)]

    return SimpleNamespace(
        c=FakeConstants, vr=system, chaperone=system, openvr_version="fake",
        new_poses=new_poses, new_event=lambda: SimpleNamespace(eventType=0),
        property_error=FakePropertyError, shutdown=lambda: None,
        wait_s=scene.get("wait_s", WAIT_DEVICES_S), list_s=scene.get("list_s", LIST_SAMPLE_S),
        lost_warn_s=scene.get("lost_warn_s", LOST_WARN_S),
        clock_step_ns=int(scene.get("clock_step_ms", 0) * 1e6))


# ---------------------------------------------------------------- clock

def pick_clock() -> tuple[Callable[[], int], str]:
    """The PC clock of SPEC section 1."""
    if sys.platform == "win32":
        return time.perf_counter_ns, "perf_counter_ns"
    raw = time.CLOCK_MONOTONIC_RAW
    return (lambda: time.clock_gettime_ns(raw)), "CLOCK_MONOTONIC_RAW"


def coarsen(clock: Callable[[], int], step_ns: int) -> Callable[[], int]:
    """Only for --fake: a clock that jumps in steps, like time.monotonic on old Windows."""
    if not step_ns:
        return clock
    return lambda: clock() // step_ns * step_ns


def smallest_step_ns(clock: Callable[[], int]) -> int:
    """Smallest jump seen in up to 1000 jumps or 0.3 s. No jump at all counts as 0.3 s."""
    end = time.perf_counter() + 0.3
    best, seen, last = 300_000_000, 0, clock()
    while seen < 1000 and time.perf_counter() < end:
        now = clock()
        if now != last:
            best, seen, last = min(best, now - last), seen + 1, now
    return best


def fine_sleep_on_windows() -> None:
    """Python 3.10 on Windows sleeps in 15.6 ms steps unless the system timer is set to 1 ms."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.winmm.timeBeginPeriod(1)


# ---------------------------------------------------------------- reading devices

def read_property(api: SimpleNamespace, call: Callable, index: int, prop: int) -> Any:
    """One device property, or None when the device does not have it."""
    try:
        return call(index, prop)
    except api.property_error:
        return None


class Devices:
    """The trackers and base stations seen so far. A serial keeps its `dev` number."""

    def __init__(self, api: SimpleNamespace, roles: dict[str, str]) -> None:
        self.api = api
        self.roles = roles  # serial -> role
        self.list: list[dict] = []
        self.index: list[int] = []         # OpenVR slot of each dev
        self.at_slot: dict[int, int] = {}  # OpenVR slot -> dev now sitting there
        self.was_on = [False] * api.c.k_unMaxTrackedDeviceCount

    def read_again(self) -> None:
        """Ask every slot for its serial again at the next update."""
        self.was_on = [False] * len(self.was_on)

    def update(self, poses: Any) -> None:
        """Add devices that are new in this poll. A slot is read again when it comes back."""
        for slot in range(len(self.was_on)):
            on = bool(poses[slot].bDeviceIsConnected)
            if on and not self.was_on[slot]:
                on = self._add(slot)  # no serial yet: try again at the next poll
            self.was_on[slot] = on

    def _add(self, slot: int) -> bool:
        api, c = self.api, self.api.c
        number = api.vr.getTrackedDeviceClass(slot)
        kind = {c.TrackedDeviceClass_GenericTracker: "tracker",
                c.TrackedDeviceClass_TrackingReference: "station",
                c.TrackedDeviceClass_Controller: "controller",
                c.TrackedDeviceClass_HMD: "hmd"}.get(number)
        if kind is None:
            return False
        get = api.vr.getStringTrackedDeviceProperty
        serial = read_property(api, get, slot, c.Prop_SerialNumber_String)
        if not serial:
            return False
        model = read_property(api, get, slot, c.Prop_ModelNumber_String) or ""
        for dev, known in enumerate(self.list):
            if known["serial"] == serial:
                break
        else:
            dev = len(self.list)
            self.list.append({"dev": dev, "serial": serial, "class": kind, "model": model,
                              "role": self.roles.get(serial)})
            self.index.append(slot)
        self.index[dev] = slot
        self.at_slot[slot] = dev
        return True

    def of(self, kind: str) -> list[dict]:
        return [d for d in self.list if d["class"] == kind]

    def name(self, dev: int) -> str:
        return self.list[dev]["role"] or self.list[dev]["serial"]

    def pose_of(self, dev: int, poses: Any) -> Any:
        """The pose slot of this device, or None when another device has taken the slot."""
        slot = self.index[dev]
        return poses[slot] if self.at_slot[slot] == dev else None


def is_valid(api: SimpleNamespace, pose: Any) -> bool:
    """SPEC section 1: connected, bPoseIsValid and tracking result 200."""
    return bool(pose is not None and pose.bDeviceIsConnected and pose.bPoseIsValid
                and pose.eTrackingResult == api.c.TrackingResult_Running_OK)


def format_row(api: SimpleNamespace, poll: int, t_ns: int, call_us: float, dev: int,
               pose: Any, activity: int) -> str:
    """One CSV line. A device that lost its slot gets zeros and connected 0."""
    head = f"{poll},{t_ns},{call_us:.1f},{dev}"
    if pose is None:
        return f"{head},0,0,0,{activity}" + ",0" * 18 + "\n"
    matrix = pose.mDeviceToAbsoluteTracking.m
    numbers = [matrix[r][col] for r in range(3) for col in range(4)]
    numbers += [pose.vVelocity.v[i] for i in range(3)]
    numbers += [pose.vAngularVelocity.v[i] for i in range(3)]
    # 9 digits keep every 32-bit float exactly, so a frozen pose stays recognisable.
    # `valid` is the whole rule of SPEC section 1, not bPoseIsValid alone.  # SPEC?
    return (f"{head},{int(bool(pose.bDeviceIsConnected))},{int(is_valid(api, pose))},"
            f"{int(pose.eTrackingResult)},{activity}," + ",".join(f"{x:.9g}" for x in numbers) + "\n")


def poll_poses(api: SimpleNamespace, clock: Callable[[], int], poses: Any) -> tuple[int, float]:
    """Read all poses, prediction 0. Returns the middle of the call and how long it took."""
    before = clock()
    api.vr.getDeviceToAbsoluteTrackingPose(api.c.TrackingUniverseRawAndUncalibrated, 0.0, poses)
    after = clock()
    return (before + after) // 2, (after - before) / 1000.0


def steamvr_is_quitting(api: SimpleNamespace, event: Any) -> bool:
    """Empty the event queue; on VREvent_Quit tell SteamVR at once that we are leaving."""
    for _ in range(1000):  # never loop for ever inside one poll
        if not api.vr.pollNextEvent(event):
            break
        if event.eventType == api.c.VREvent_Quit:
            api.vr.acknowledgeQuit_Exiting()
            return True
    return False


def universe_id(api: SimpleNamespace, devices: Devices) -> int | None:
    """Ask trackers, then stations. Without a headset it is not known which of them answers."""
    for device in devices.of("tracker") + devices.of("station"):
        value = read_property(api, api.vr.getUint64TrackedDeviceProperty,
                              devices.index[device["dev"]], api.c.Prop_CurrentUniverseId_Uint64)
        if value:
            return int(value)
    return None


def wait_for_devices(api: SimpleNamespace, clock: Callable[[], int], devices: Devices,
                     wanted: list[str]) -> bool:
    """Give SteamVR time to report a tracker, a station and every serial of rig.json.

    Returns True if any tracker had a valid pose while waiting."""
    poses, event = api.new_poses(), api.new_event()
    end = time.perf_counter() + api.wait_s
    had_valid = False
    while True:
        if steamvr_is_quitting(api, event):
            raise Stop("no_steamvr", "SteamVR is closing. Start it again, then run this again.")
        poll_poses(api, clock, poses)
        devices.update(poses)
        had_valid = had_valid or any_tracker_valid(api, devices, poses)
        seen = {d["serial"] for d in devices.list}
        complete = devices.of("tracker") and devices.of("station") and all(s in seen for s in wanted)
        if complete or time.perf_counter() > end:
            return had_valid
        time.sleep(0.02)


def any_tracker_valid(api: SimpleNamespace, devices: Devices, poses: Any) -> bool:
    return any(is_valid(api, devices.pose_of(d["dev"], poses)) for d in devices.of("tracker"))


def check_devices(devices: Devices, had_valid: bool) -> None:
    """Stop when there is nothing to record.

    A missing station alone is no reason: it is not known whether SteamVR lists the stations
    without a headset, and a valid tracker pose proves that a station is there."""
    if not devices.of("tracker"):
        raise Stop("no_tracker",
                   "SteamVR reports no tracker. Switch a tracker on (button until the light is on) "
                   "or plug in its cable, check its light in the SteamVR window, then run again.")
    if not devices.of("station") and not had_valid:
        raise Stop("no_station",
                   "SteamVR sees no base station and no tracker has a valid pose. Check that the stations have power and a steady "
                   "light, and that a tracker has a free view of them, then run again.")


# ---------------------------------------------------------------- rig.json

def load_roles(path: str | None, recording: bool) -> dict[str, str]:
    """serial -> role. A recording with --rig needs both gripper serials."""
    if path is None:
        return {}
    try:
        with open(path, encoding="utf-8") as handle:
            rig = json.load(handle)
        serials = {role: (rig.get(role) or {}).get("tracker_serial") for role in ROLES}
    except (OSError, ValueError, AttributeError) as error:
        raise Stop("rig_field", f"Cannot read {path}: {error}. Give the path of rig.json.")
    # head and reference may stay null (no third tracker, or not on this stage).  # SPEC?
    missing = [f"{role}.tracker_serial" for role in ("right", "left") if not serials[role]]
    if recording and missing:
        raise Stop("rig_field",
                   f"{path}: {' and '.join(missing)} is null. Run `python log_vive.py --list`, "
                   "write the serial into rig.json, then start again.")
    roles = {str(serial): role for role, serial in serials.items() if serial}
    if len(roles) != sum(1 for serial in serials.values() if serial):
        raise Stop("rig_field", f"{path}: the same tracker_serial is used twice. Fix it.")
    return roles


# ---------------------------------------------------------------- output folder

def prepare_folder(out: str, force: bool) -> bool:
    """Refuse to overwrite; make the folder now so that a bad path fails early. True if new."""
    if os.path.exists(out) and not os.path.isdir(out):
        raise Stop("exists", f"{out} is a file. Choose another --out.")
    old = [name for name in OUT_FILES if os.path.exists(os.path.join(out, name))]
    if old and not force:
        raise Stop("exists", f"{out} already holds a log ({', '.join(old)}). Choose another "
                             "--out, or add --force to overwrite.")
    new = not os.path.isdir(out)
    try:
        os.makedirs(out, exist_ok=True)
    except OSError as error:
        raise Stop("out_dir",
                   f"Cannot make the folder {out}: {error}. Choose another --out.")
    return new


class LogFiles:
    """Keeps the first 2 s in memory, so that a `polls` stop leaves no file behind."""

    def __init__(self, out: str) -> None:
        self.out = out
        self.rows: list[str] = []
        self.station_rows: list[str] = []
        self.handles: tuple | None = None

    def flush(self, info: dict) -> None:
        """Write everything so far; the first call creates the files."""
        if self.handles is None:
            self.handles = tuple(open(os.path.join(self.out, name), "w", encoding="ascii",
                                      newline="") for name in OUT_FILES[:2])
            for handle in self.handles:
                handle.write(HEADER)
        for handle, rows in zip(self.handles, (self.rows, self.station_rows)):
            handle.write("".join(rows))
            handle.flush()
            rows.clear()
        # Replace in one step, so vive.json is never half written.
        path = os.path.join(self.out, "vive.json")
        with open(path + ".tmp", "w", encoding="utf-8") as handle:
            json.dump(info, handle, indent=1)
        os.replace(path + ".tmp", path)

    def close(self, info: dict) -> None:
        self.flush(info)
        for handle in self.handles:
            handle.close()


# ---------------------------------------------------------------- recording

class Recorder:
    """One recording: polls at 250/s until Ctrl-C, --seconds or SteamVR quits."""

    def __init__(self, api: SimpleNamespace, devices: Devices, clock: Callable[[], int],
                 out: str, seconds: float | None) -> None:
        self.api, self.devices, self.clock, self.seconds = api, devices, clock, seconds
        self.files = LogFiles(out)
        self.info: dict = {}
        self.stop_signal = False
        self.polls = 0
        self.first_ns = self.last_ns = 0
        self.longest_ns = 0
        self.valid_last: dict[int, list[int]] = {}  # dev -> [valid, rows] since the last line
        self.valid_all: dict[int, int] = {}         # dev -> valid rows of the whole log
        self.stations_moved = False
        self.last_valid_ns: int | None = None  # last poll with any valid tracker
        self.lost_warned = False
        self.warned_new: set[int] = set()
        self.line_open = False  # the live line is on screen without a newline

    def on_signal(self, *_: Any) -> None:
        self.stop_signal = True  # the loop finishes its poll, so no line is cut in half

    def one_poll(self, poses: Any, with_stations: bool) -> None:
        t_ns, call_us = poll_poses(self.api, self.clock, poses)
        self.devices.update(poses)
        if self.polls:
            self.longest_ns = max(self.longest_ns, t_ns - self.last_ns)
        else:
            self.first_ns = t_ns
        self.last_ns = t_ns
        for device in self.devices.list:
            kind, dev = device["class"], device["dev"]
            if kind == "tracker":
                rows = self.files.rows
            elif kind == "station" and with_stations:
                rows = self.files.station_rows
            else:
                continue
            pose = self.devices.pose_of(dev, poses)
            activity = -1 if pose is None else int(  # -1 = k_EDeviceActivityLevel_Unknown
                self.api.vr.getTrackedDeviceActivityLevel(self.devices.index[dev]))
            rows.append(format_row(self.api, self.polls, t_ns, call_us, dev, pose, activity))
            if kind == "tracker":
                good = is_valid(self.api, pose)
                count = self.valid_last.setdefault(dev, [0, 0])
                count[0] += good
                count[1] += 1
                self.valid_all[dev] = self.valid_all.get(dev, 0) + good
        self.watch_for_loss(t_ns, any_tracker_valid(self.api, self.devices, poses))
        self.polls += 1

    def watch_for_loss(self, t_ns: int, any_valid: bool) -> None:
        """SteamVR can die without a quit event; then every tracker just stays at 0 %."""
        if any_valid:
            self.last_valid_ns, self.lost_warned = t_ns, False
        elif (self.last_valid_ns is not None and not self.lost_warned
              and t_ns - self.last_valid_ns >= self.api.lost_warn_s * 1e9):
            self.lost_warned = True  # once for each loss
            start_new = "\n" if self.line_open else ""
            self.line_open = False
            say(f"{start_new}\a!!! WARNING: NO TRACKER HAS BEEN VALID FOR {self.api.lost_warn_s:.0f} s. "
                "Is SteamVR still running? Are the stations on and in view? Still recording. !!!")

    def rate_hz(self) -> float:
        span = (self.last_ns - self.first_ns) / 1e9
        return (self.polls - 1) / span if span > 0 else 0.0

    def check_chaperone(self) -> int | None:
        """Chaperone state now; changes go into vive.json."""
        if self.api.chaperone is None:
            return None
        state = int(self.api.chaperone.getCalibrationState())
        seen = self.info["chaperone"]
        if not seen or seen[-1]["state"] != state:
            seen.append({"t_pc_ns": self.clock(), "state": state})
        if state == self.api.c.ChaperoneCalibrationState_Warning_BaseStationMayHaveMoved:
            self.stations_moved = True
        return state

    def update_info(self) -> None:
        self.info["devices"] = self.devices.list
        self.info["stations_listed"] = bool(self.devices.of("station"))
        self.info["rate_reached_hz"] = round(self.rate_hz(), 2)
        self.info["longest_pause_ms"] = round(self.longest_ns / 1e6, 3)
        if self.info["universe_id"] is None:
            self.info["universe_id"] = universe_id(self.api, self.devices)

    def show_line(self, elapsed: float, state: int | None) -> None:
        parts = [f"{elapsed:6.0f} s"]
        if self.seconds:
            parts = [f"{elapsed:4.0f}/{self.seconds:.0f} s "
                     f"{min(100, 100 * elapsed / self.seconds):3.0f}% "
                     f"left {max(0, self.seconds - elapsed):.0f} s"]
        for dev, (valid, rows) in self.valid_last.items():
            parts.append(f"{self.devices.name(dev)} {100 * valid / max(rows, 1):3.0f}%")
            self.valid_last[dev] = [0, 0]
        parts.append(f"{self.rate_hz():.0f} polls/s")
        if state == self.api.c.ChaperoneCalibrationState_Warning_BaseStationMayHaveMoved:
            parts.append("stations moved")
        try:
            sys.stderr.write("\r" + " | ".join(parts) + "   ")
            sys.stderr.flush()
            self.line_open = True
        except OSError:
            pass  # the terminal is gone; keep recording until the signal arrives

    def announce_new_trackers(self) -> None:
        for device in self.devices.of("tracker"):
            if device["dev"] not in self.warned_new:
                self.warned_new.add(device["dev"])
                start_new = "\n" if self.line_open else ""
                self.line_open = False
                say(f"{start_new}Recording tracker {device['serial']} "
                    f"({device['role'] or 'no role from rig.json'}).")

    def check_rate(self, elapsed: float) -> None:
        reached = self.polls / elapsed
        if reached < MIN_POLL_HZ:
            raise Stop("polls", f"Only {reached:.0f} polls/s in the first {elapsed:.1f} s, at least "
                                f"{MIN_POLL_HZ:.0f} are needed. Close other programs, plug the PC "
                                "into power, then run again.")

    def loop(self) -> str:
        """Poll until the end. Returns how it ended."""
        poses, event = self.api.new_poses(), self.api.new_event()
        period = 1.0 / POLL_HZ
        start = next_poll = time.perf_counter()
        next_second = start  # the first poll writes the station rows
        rate_checked = False
        while True:
            now = time.perf_counter()
            elapsed = now - start
            if not rate_checked and elapsed >= RATE_CHECK_S:
                self.check_rate(elapsed)
                rate_checked = True
            if self.stop_signal:
                return "ctrl_c"
            if self.seconds is not None and elapsed >= self.seconds:
                if not rate_checked and elapsed >= 0.5:
                    self.check_rate(elapsed)
                return "seconds"
            if steamvr_is_quitting(self.api, event):
                return "steamvr_quit"
            second = now >= next_second
            if second:
                self.devices.read_again()  # in case a slot changed hands between two polls
            self.one_poll(poses, with_stations=second)
            if second:
                next_second += 1.0
                state = self.check_chaperone()
                self.announce_new_trackers()
                if rate_checked:
                    self.update_info()
                    self.files.flush(self.info)
                if self.polls > 1:  # one poll has no rate yet
                    self.show_line(elapsed, state)
            next_poll += period
            wait = next_poll - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            elif wait < -period:
                next_poll = time.perf_counter()  # after a stall do not fire a burst of polls

    def header(self, clock_name: str, step_ns: int) -> None:
        api = self.api
        zero = api.vr.getRawZeroPoseToStandingAbsoluteTrackingPose().m
        now_ms = int(time.time() * 1000)
        self.info = {
            "started_unix_ms": now_ms,
            "started_utc": datetime.fromtimestamp(now_ms / 1000, timezone.utc).isoformat(),
            "clock": clock_name,
            "clock_step_ns": step_ns,
            "steamvr_version": api.vr.getRuntimeVersion(),
            "openvr_version": api.openvr_version,
            "tracking_universe": "TrackingUniverseRawAndUncalibrated",
            "rate_asked_hz": POLL_HZ,
            "rate_reached_hz": 0.0,
            "prediction_s": 0.0,
            "devices": [],
            "stations_listed": bool(self.devices.of("station")),
            "universe_id": universe_id(api, self.devices),
            "zero_pose": [[float(zero[r][c]) for c in range(4)] for r in range(3)],
            "chaperone": [],
            "longest_pause_ms": 0.0,
            "ended": None,
        }

    def run(self) -> str:
        """Record, and close the files however the loop ends."""
        names = ("SIGINT", "SIGTERM", "SIGHUP", "SIGBREAK")
        old = {s: signal.signal(s, self.on_signal)
               for s in (getattr(signal, n, None) for n in names) if s is not None}
        ended = "error"
        try:
            ended = self.loop()
            return ended
        except Stop:
            ended = "stop"
            raise
        finally:
            # A `polls` stop leaves nothing; anything else keeps what was recorded.
            if ended != "stop":
                self.close_files(ended)
            for number, handler in old.items():
                signal.signal(number, handler)

    def close_files(self, ended: str) -> None:
        """`ended` is "error" after a crash; the rows recorded so far are still written."""
        self.info["ended"] = ended
        try:
            self.update_info()
        except Exception as error:  # SteamVR may be gone; the rows must still reach the disk
            say(f"\nWarning: could not ask SteamVR at the end ({type(error).__name__}: {error}).")
        self.files.close(self.info)

    def summary(self) -> str:
        """One line: length, rate, valid share of each tracker over all polls, station warning."""
        shares = []
        for device in self.devices.of("tracker"):
            share = 100.0 * self.valid_all.get(device["dev"], 0) / max(self.polls, 1)
            role = f"{device['role']} " if device["role"] else ""
            shares.append(f"{role}{device['serial']} {math.floor(share * 10) / 10:.1f}%")
        seen = {d["serial"] for d in self.devices.list}
        shares += [f"{role} {serial} not seen" for serial, role in self.devices.roles.items()
                   if serial not in seen]
        moved = "unknown" if self.api.chaperone is None else "yes" if self.stations_moved else "no"
        length = (self.last_ns - self.first_ns) / 1e9
        return (f"{length:.1f} s, {self.rate_hz():.0f} polls/s, valid: {', '.join(shares)}, "
                f"stations moved: {moved}")


def record(args: argparse.Namespace, roles: dict[str, str], open_api: Callable) -> None:
    folder = os.path.abspath(args.out)
    new_folder = prepare_folder(folder, args.force)
    api = None
    try:
        api = open_api()
        clock, clock_name = pick_clock()
        clock = coarsen(clock, api.clock_step_ns)
        step = smallest_step_ns(clock)
        if step > MAX_CLOCK_STEP_NS:
            raise Stop("clock", f"The PC clock jumps in steps of {step / 1000:.0f} us, the limit is "
                                f"{MAX_CLOCK_STEP_NS / 1000:.0f} us. Record on another PC "
                                "(Linux is the tested choice).")
        fine_sleep_on_windows()
        devices = Devices(api, roles)
        say("Looking for trackers and base stations ...")
        had_valid = wait_for_devices(api, clock, devices, list(roles))
        check_devices(devices, had_valid)
        if not devices.of("station"):
            say(NO_STATION_WARNING)
        seen = {d["serial"] for d in devices.list}
        for serial, role in roles.items():
            if serial not in seen:
                say(f"Warning: the {ROLE_NAMES[role]} tracker {serial} is not seen. It is not in "
                    "the log until it is switched on.")
        recorder = Recorder(api, devices, clock, folder, args.seconds)
        recorder.header(clock_name, step)
        say(f"Folder: {folder}", sys.stdout)
        say("Recording. Stop with Ctrl-C.")
        ended = recorder.run()
        report_end(folder, ended, recorder)
    except BaseException:
        if new_folder and os.path.isdir(folder) and not os.listdir(folder):
            os.rmdir(folder)
        raise
    finally:
        if api is not None:
            api.shutdown()


def report_end(folder: str, ended: str, recorder: Recorder) -> None:
    why = {"ctrl_c": "Ctrl-C", "seconds": "the time is over", "steamvr_quit": "SteamVR is closing"}
    say(f"\nStopped: {why[ended]}. {recorder.polls} polls, longest pause "
        f"{recorder.longest_ns / 1e6:.0f} ms. The files are complete.")
    if ended == "steamvr_quit":
        say("SteamVR quit, so this take may be too short. Start SteamVR again before the next one.")
    if recorder.polls > 1 and recorder.rate_hz() < MIN_POLL_HZ:
        say(f"Warning: below {MIN_POLL_HZ:.0f} polls/s over the whole log.")
    if recorder.info["universe_id"] is None:
        say("Warning: SteamVR gave no universe ID.")
    if not recorder.devices.of("station"):
        say(NO_STATION_WARNING)
    say(f"Folder: {folder} | {recorder.summary()}", sys.stdout)


# ---------------------------------------------------------------- --list

def rig_lines(serial: str) -> str:
    """The exact text for rig.json, one choice for each place the tracker can sit."""
    return "\n".join([
        f"  if it is on the right gripper, in \"right\":     \"tracker_serial\":\"{serial}\",",
        f"  if it is on the left gripper,  in \"left\":      \"tracker_serial\":\"{serial}\",",
        f"  if it is on the head,          in \"head\":      \"tracker_serial\":\"{serial}\",",
        f"  if it is on the camera stand,  in \"reference\": \"tracker_serial\":\"{serial}\""])


def list_devices(rig: str | None, roles: dict[str, str], open_api: Callable) -> None:
    api = open_api()
    try:
        clock, _ = pick_clock()
        devices = Devices(api, roles)
        say("Looking for trackers and base stations ...")
        had_valid = wait_for_devices(api, clock, devices, list(roles))
        valid: dict[int, int] = {}
        polls, poses = 0, api.new_poses()
        end = time.perf_counter() + api.list_s
        while polls == 0 or time.perf_counter() < end:
            poll_poses(api, clock, poses)
            devices.update(poses)
            for device in devices.list:
                pose = devices.pose_of(device["dev"], poses)
                valid[device["dev"]] = valid.get(device["dev"], 0) + is_valid(api, pose)
            polls += 1
            time.sleep(0.02)
        print_table(devices, valid, polls, rig)
        had_valid = had_valid or any(valid.get(d["dev"], 0) for d in devices.of("tracker"))
        check_devices(devices, had_valid)
        if not devices.of("station"):
            say(NO_STATION_WARNING)
        for device in devices.of("tracker"):
            print(f"\nTracker {device['serial']}:")
            print(rig_lines(device["serial"]))
    finally:
        api.shutdown()


def print_table(devices: Devices, valid: dict[int, int], polls: int, rig: str | None) -> None:
    print(f"{'serial':<18} {'class':<10} {'model':<24} {'valid':<9} now in rig.json")
    for device in devices.list:
        share = valid.get(device["dev"], 0) / polls
        word = "yes" if share > 0.99 else "no" if share == 0 else f"{share:.0%}"
        field = "-"
        if device["class"] == "tracker":
            if device["role"]:
                field = f"{device['role']}.tracker_serial"
            else:
                field = "not filled in yet" if rig else "unknown (add --rig rig.json)"
        print(f"{device['serial']:<18} {device['class']:<10} {device['model']:<24} {word:<9} {field}")
    sys.stdout.flush()


# ---------------------------------------------------------------- command line

def positive_seconds(text: str) -> float:
    value = float(text)
    if not (value > 0 and math.isfinite(value)):
        raise argparse.ArgumentTypeError("must be a number above 0")
    return value


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record Vive Tracker poses from a running SteamVR.",
        epilog="Example: python log_vive.py --out takes/still_1/vive --rig rig.json --seconds 600")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--out", help="folder for vive.csv, stations.csv, vive.json (takes/NAME/vive)")
    what.add_argument("--list", action="store_true", help="show the devices and the rig.json lines")
    parser.add_argument("--rig", help="rig.json, to name the trackers (right, left, head, reference)")
    parser.add_argument("--seconds", type=positive_seconds, help="stop by itself after this time")
    parser.add_argument("--fake", help="JSON scene file instead of SteamVR, for tests")
    parser.add_argument("--force", action="store_true", help="overwrite an existing log")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    open_api = (lambda: fake_api(args.fake)) if args.fake else real_api
    try:
        roles = load_roles(args.rig, recording=not args.list)
        if args.list:
            list_devices(args.rig, roles, open_api)
        else:
            record(args, roles, open_api)
    except Stop as stop:
        say(f"STOP [{stop.code}]: {stop.text}")  # stderr, as vb/stop.py
        return 2
    except KeyboardInterrupt:
        say("\nStopped before the recording began; nothing was written.")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
