#!/usr/bin/env python3
"""Record one take: tracker log and head camera together, in the order of the guide (step 10).

    python3 record_take.py calib_right          # then follow the prompts; Enter stops

Writes takes/NAME/vive/ and takes/NAME/camera/S_.../ in the project folder, and prints the session path.
Tracker log starts, 5 s later the camera; on stop: camera first, 5 s later the tracker log.
--no-camera records the trackers only.
At the end the take is synced by itself: takes/NAME/synced/ gets sync.csv and synced_poses.csv. The raw files stay.
"""
import argparse, signal, subprocess, sys, threading, time
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
PROJECT = TOOLS.parent.parent


class Child:
    """A recorder in its own session (so Ctrl+C reaches only this script), with its output watched."""

    def __init__(self, name, cmd):
        self.name, self.lines = name, []
        self.proc = subprocess.Popen(cmd, cwd=PROJECT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, start_new_session=True)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        buf = b""
        while chunk := self.proc.stdout.read1(4096):
            *done, buf = (buf + chunk).replace(b"\r", b"\n").split(b"\n")
            for raw in done:
                line = raw.decode(errors="replace").strip()
                self.lines.append(line)
                if any(k in line for k in ("STOP", "WARNING", "Warning", "Error", "INCOMPLETE", "FAILED", "Saved", "valid:")):
                    print(f"  [{self.name}] {line}", flush=True)

    def wait_for(self, text, timeout):
        end = time.time() + timeout
        while time.time() < end:
            if any(text in line for line in self.lines):
                return True
            if self.proc.poll() is not None:
                return False
            time.sleep(0.1)
        return False

    def stop(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)

    def finish(self):
        code = self.proc.wait()
        self.thread.join(5)
        return code


def fail(child, *others):
    for c in (child, *others):
        c.stop()
    for c in (child, *others):
        c.finish()
    sys.exit(f"{child.name} did not start:\n" + "\n".join(child.lines[-8:]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="take name, for example calib_right")
    ap.add_argument("--no-camera", action="store_true", help="trackers only")
    ap.add_argument("--exposure-ms", type=float, default=10.0)
    a = ap.parse_args()
    take = PROJECT / "takes" / a.name
    if (take / "vive").exists() or (take / "camera").exists():
        sys.exit(f"{take} already holds a take. Choose another name.")

    signal.signal(signal.SIGINT, signal.default_int_handler)
    print("Starting the tracker log (about 15 s) ...", flush=True)
    log = Child("trackers", [str(PROJECT / ".venv/bin/python"), "-u", "-B", "log_survive.py",
                             "--out", f"takes/{a.name}/vive", "--rig", "rig.json"])
    camera = None
    try:
        if not log.wait_for("Stop with Ctrl-C", 40):
            fail(log)
        if not a.no_camera:
            time.sleep(5)
            camera = Child("camera", ["python3", "-u", "-B", str(TOOLS / "record_head.py"), "--keep-mjpeg", "--out",
                                      str(take / "camera"), "--exposure-ms", str(a.exposure_ms)])
            if not camera.wait_for("Recording.", 20):
                fail(camera, log)
            print("Camera started. Wait 20 s ...", flush=True)
            time.sleep(20)
        print("\n>>> GO. Press Enter when the take is finished.\n", flush=True)
        input()
    except (KeyboardInterrupt, EOFError):
        print("\nStopping ...")
    camera_code = 0
    if camera:
        camera.stop()
        time.sleep(5)          # the camera converts on its own meanwhile
    log.stop()
    log_code = log.finish()
    if camera:
        print("Converting the video ...", flush=True)
        camera_code = camera.finish()
    sessions = sorted((take / "camera").glob("S_*"))
    print(f"\nTracker log: {take / 'vive'}")
    if sessions:
        print(f"Camera session: {sessions[-1]}")
    if log_code or camera_code:
        sys.exit("SOMETHING FAILED: read the lines above and record again under a new name.")
    if sessions:
        print("Syncing camera and trackers ...", flush=True)
        r = subprocess.run(["python3", "-B", str(TOOLS / "soft_sync.py"), a.name, "-o", str(take / "synced/sync.csv")])
        if r.returncode:
            print("SYNC NEEDS A CHECK: read the lines above. The raw recording is complete and can be synced again.")
    print("Take complete.")


if __name__ == "__main__":
    main()
