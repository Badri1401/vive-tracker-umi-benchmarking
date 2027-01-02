#!/usr/bin/env python3
"""Record the head stereo camera (USB, side by side) into a session folder the UMI scripts read.

    python3 record_head.py --seconds 180              # or stop with Ctrl+C

Writes S_YYYYMMDD_HHMMSS/ with video.h265, h265_frame_meta.csv, stereo_calibration.bin and
recording.json. Use the system python3 (needs GStreamer's gi), not the project's .venv.

NOT the StereoRX recorder. Two differences:
 * Picture times are when the picture reached this computer (CLOCK_MONOTONIC_RAW), not the start of the
   exposure. The fixed delay between the two is taken out by the twist sync; its jitter is not.
 * Without --calibration, stereo_calibration.bin holds NOMINAL lens values (not measured). They are
   only the starting point of calib_camera.py. Never use them as a real calibration.
"""
import argparse, glob, json, shutil, signal, struct, subprocess, sys, time, zlib
from pathlib import Path

import gi
gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst  # noqa: E402

WIDTH, HEIGHT, FPS = 3840, 1200, 30
COLUMNS = "video_frame,sensor_idx,side,frame_id,valid_flags,exposure_us,frame_pts_us,exposure_start_pts_us"


def find_camera():
    """The video node of the stereo camera: the first one that offers 3840x1200 MJPEG."""
    for dev in sorted(glob.glob("/dev/video*")):
        out = subprocess.run(["v4l2-ctl", "-d", dev, "--list-formats-ext"], capture_output=True, text=True).stdout
        if "MJPG" in out and f"{WIDTH}x{HEIGHT}" in out:
            return dev
    sys.exit(f"No camera with {WIDTH}x{HEIGHT} MJPEG found. Is it plugged in?")


def usb_serial(dev):
    out = subprocess.run(["udevadm", "info", dev], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if "ID_SERIAL_SHORT=" in line:
            return line.split("=", 1)[1].strip()
    sys.exit(f"{dev} has no USB serial number.")


def control(dev, name, value=None):
    if value is None:
        out = subprocess.run(["v4l2-ctl", "-d", dev, "-C", name], capture_output=True, text=True, check=True).stdout
        return int(out.split(":")[1].split()[0])
    subprocess.run(["v4l2-ctl", "-d", dev, "-c", f"{name}={value}"], check=True, capture_output=True)


def nominal_calibration(serial):
    """Version 2 file with round numbers for this camera type (about 112 degrees, lenses 60.6 mm apart)."""
    def cam(name, extra=""):
        return (f"{name}:\n  camera_model: pinhole\n  distortion_coeffs: [0, 0, 0, 0, 0]\n"
                f"  intrinsics: [652.0, 652.0, 960.0, 600.0]\n  resolution: [{WIDTH // 2}, {HEIGHT}]\n{extra}")

    rows = "".join(f"  - [{r}]\n" for r in ("1, 0, 0, -0.0606", "0, 1, 0, 0", "0, 0, 1, 0", "0, 0, 0, 1"))
    text = ("# NOMINAL values written by record_head.py, NOT a measured calibration\n"
            + cam("cam0") + cam("cam1", "  T_cn_cnm1:\n" + rows)).encode()
    head = b"ZXCZ" + struct.pack("<II", 2, len(text)) + serial.encode().ljust(52, b"\0")
    return head + text + struct.pack("<I", zlib.crc32(head + text))


def capture(dev, folder, seconds):
    """Writes video.mjpeg and returns the time of each written picture, in microseconds."""
    Gst.init(None)
    pipe = Gst.parse_launch(
        f"v4l2src device={dev} ! image/jpeg,width={WIDTH},height={HEIGHT},framerate={FPS}/1 "
        f"! queue max-size-buffers=120 max-size-bytes=0 max-size-time=0 "
        f"! filesink name=out location=\"{folder / 'video.mjpeg'}\"")
    times, bad = [], [0]
    log = open(folder / "times_us.txt", "w", buffering=1)

    def probe(pad, info):
        buf = info.get_buffer()
        ok, data = buf.map(Gst.MapFlags.READ)
        whole = ok and data.data[:2] == b"\xff\xd8" and b"\xff\xd9" in bytes(data.data[-64:])
        if ok:
            buf.unmap(data)
        if not whole:          # a cut picture is left out; the time jump shows that it is missing
            bad[0] += 1
            return Gst.PadProbeReturn.DROP
        # On the clock of the tracker log (CLOCK_MONOTONIC_RAW); GStreamer stamps with CLOCK_MONOTONIC.
        raw = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW) - time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        times.append((pipe.get_base_time() + buf.pts + raw) // 1000)
        log.write(f"{times[-1]}\n")
        return Gst.PadProbeReturn.OK

    pipe.get_by_name("out").get_static_pad("sink").add_probe(Gst.PadProbeType.BUFFER, probe)
    loop = GLib.MainLoop()
    failed = []

    def on_message(bus, msg):
        if msg.type == Gst.MessageType.ERROR:
            failed.append(msg.parse_error()[0].message)
            loop.quit()
        elif msg.type == Gst.MessageType.EOS:
            loop.quit()

    bus = pipe.get_bus()
    bus.add_signal_watch()
    bus.connect("message", on_message)

    def finish():
        pipe.send_event(Gst.Event.new_eos())
        return False

    last = [0, 0]

    def watchdog():
        last[1] = last[1] + 1 if len(times) == last[0] else 0
        last[0] = len(times)
        if last[1] >= 5:
            failed.append("no picture for 5 s")
            loop.quit()
        return True

    def status():
        print(f"\r{len(times)} pictures, {bad[0]} broken ", end="", flush=True)
        return True

    GLib.unix_signal_add(GLib.PRIORITY_HIGH, signal.SIGINT, finish)
    GLib.timeout_add_seconds(1, status)
    GLib.timeout_add_seconds(1, watchdog)
    if seconds:
        GLib.timeout_add(int(seconds * 1000), finish)
    pipe.set_state(Gst.State.PLAYING)
    print("Recording. Ctrl+C to stop.")
    loop.run()
    pipe.set_state(Gst.State.NULL)
    print()
    log.close()
    return times, bad[0], failed[0] if failed else None


def convert(mjpeg, video):
    """The Jetson's hardware encoder; libx265 (many times slower) if that fails."""
    cmd = ["gst-launch-1.0", "-q", "filesrc", f"location={mjpeg}", "!", "jpegparse", "!",
           "nvv4l2decoder", "mjpeg=1", "!", "nvvidconv", "!", "video/x-raw(memory:NVMM),format=NV12", "!",
           "nvv4l2h265enc", "bitrate=40000000", "insert-sps-pps=true", "idrinterval=30", "maxperf-enable=1", "!",
           "video/x-h265,stream-format=byte-stream", "!", "filesink", f"location={video}"]
    if subprocess.run(cmd, capture_output=True).returncode == 0 and video.stat().st_size:
        return
    print("Hardware encoder failed, using libx265 (slow) ...")
    subprocess.run(["ffmpeg", "-y", "-nostdin", "-v", "error", "-stats", "-f", "mjpeg", "-framerate", str(FPS),
                    "-i", str(mjpeg), "-vsync", "passthrough", "-pix_fmt", "yuv420p", "-c:v", "libx265",
                    "-preset", "ultrafast", "-crf", "18", "-x265-params", "bframes=0:log-level=error",
                    "-f", "hevc", str(video)], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, help="stop by itself after this long")
    ap.add_argument("--exposure-ms", type=float, default=10.0, help="fixed exposure: 10 indoor, 1 for fast moves")
    ap.add_argument("--out", type=Path, default=Path.home() / "vive_recordings/head")
    ap.add_argument("--device", help="default: the camera that offers 3840x1200")
    ap.add_argument("--calibration", type=Path, help="the camera's real stereo_calibration.bin, if you have it")
    ap.add_argument("--keep-mjpeg", action="store_true")
    a = ap.parse_args()

    dev = a.device or find_camera()
    serial = usb_serial(dev)
    folder = a.out / time.strftime("S_%Y%m%d_%H%M%S")
    folder.mkdir(parents=True)
    need = 16e6 * (a.seconds or 300)
    if shutil.disk_usage(folder).free < need + 5e9:
        sys.exit("Not enough free disk space.")

    exposure_100us = max(1, round(a.exposure_ms * 10))
    before = control(dev, "auto_exposure")
    try:
        control(dev, "auto_exposure", 1)                        # manual, so the exposure time is known
        control(dev, "exposure_time_absolute", exposure_100us)
        times, broken, error = capture(dev, folder, a.seconds)
    finally:
        try:
            control(dev, "auto_exposure", before)
        except subprocess.CalledProcessError:
            print("Could not restore auto exposure: is the camera still connected?")
    if len(times) < 2:
        sys.exit(f"No pictures recorded. {error or ''}")

    exposure_us = exposure_100us * 100
    with open(folder / "h265_frame_meta.csv", "w") as f:
        f.write(COLUMNS + "\n")
        for v, t in enumerate(times):
            for eye, side in enumerate(("left", "right")):
                f.write(f"{v},{eye},{side},{v},31,{exposure_us},{t},{t}\n")
    if a.calibration:
        shutil.copy(a.calibration, folder / "stereo_calibration.bin")
    else:
        (folder / "stereo_calibration.bin").write_bytes(nominal_calibration(serial))

    print("Converting to H.265 ...")
    mjpeg, video = folder / "video.mjpeg", folder / "video.h265"
    convert(mjpeg, video)
    count = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                                "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(video)],
                               capture_output=True, text=True, check=True).stdout.strip().rstrip(","))
    if count != len(times):
        sys.exit(f"FAILED: {count} pictures in the video, {len(times)} times. video.mjpeg is kept in {folder}.")
    if not a.keep_mjpeg:
        mjpeg.unlink()

    steps = [b - c for b, c in zip(times[1:], times)]
    late = sum(abs(s - 1e6 / FPS) > 0.3 * 1e6 / FPS for s in steps)
    info = {"recorder": "record_head.py (not StereoRX)", "camera_serial": serial, "pictures": len(times),
            "seconds": (times[-1] - times[0]) / 1e6, "broken_pictures_left_out": broken,
            "time_steps_off_by_more_than_30_percent": late, "exposure_us": exposure_us,
            "time_meaning": "host arrival time, CLOCK_MONOTONIC_RAW, not exposure start",
            "camera_error": error,
            "calibration": str(a.calibration) if a.calibration else "NOMINAL, not measured"}
    (folder / "recording.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"\n{len(times)} pictures in {info['seconds']:.1f} s, {broken} broken, {late} uneven time steps")
    print(f"Saved {folder}")
    if error:
        sys.exit(f"INCOMPLETE: the camera stopped ({error}). Do not use this take.")


if __name__ == "__main__":
    main()
