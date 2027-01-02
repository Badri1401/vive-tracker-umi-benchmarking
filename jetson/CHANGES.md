# What changed: 30 December 2026 to 2 January 2027

Compared with commit `4e29a15`. The new files are in `jetson/`, except `log_survive.py`, which sits beside `log_vive.py`.

**The final result is the benchmark of tasks 0 to 3 on 2 January.** Everything before it was preparation.

## What was done, day by day

| Date | Work |
|---|---|
| 30 December | libsurvive and the live tracker dashboard on the Jetson |
| 31 December | third tracker `cam` paired; base stations calibrated; marker size measured; recorders for trackers and head camera; real sticker places found and the gripper view added; first runs with the camera on a stand and on the head |
| 1 January | lens calibration refitted from three recordings (provisional); `cam` measured again at the start of every recording; trial run with square and test tubes |
| 2 January | camera delay measured per tracker and the 90 ms soft-sync built into the recorder; benchmark planned, recorded (tasks 0 to 3) and reported |

## Software

**No file of the original code was changed.** Only `.gitignore` and `README.md` (a pointer to this folder) are edited.

| Changed | What |
|---|---|
| `jetson/rig.json` (new) | our values: marker size 37.96 mm (caliper) instead of 38.0 for all ten markers. The original `rig.json` is unchanged, because two of the project's tests need its 38.0 mm. Serial numbers are left empty |
| `.gitignore` | also ignores files read from recordings |
| `README.md` | a pointer to the `jetson` folder near the top |

| Added | Why |
|---|---|
| `log_survive.py` | records the trackers through libsurvive on the Jetson; the original `log_vive.py` needs SteamVR |
| `record_head.py` | records the head camera on the Jetson; the original expects StereoRX `S_...` sessions |
| `record_take.py` | records camera and trackers together |
| `raw_read.py`, `fast_read.py` | find the markers, using the original detector |
| `head_run.py` (with `track.py`, `head.py`, `head_report.py`, `solve_view.py`) | compares camera and Vive, and measures the delay |
| `soft_sync.py` | corrects the camera delay (90 ms) and pairs each picture with the trackers; runs by itself after each recording |
| `trim_take.py` | ends a take before the head mount is taken off |
| `camera_delay.py`, `tracker_delay.py`, `stream_delays.py` | measure the delay of each tracker |
| `bench.py`, `bench_stats.py`, `bench_check.py`, `bench_report.py` | the benchmark of tasks 0 to 3 and its report |
| `live_tracker/` | live dashboard, with a 3D view of the grippers and their stickers |
| `ffmpeg_wrapper.sh`, used as `.venv/bin/ffmpeg` | the Jetson's ffmpeg is older than the project expects |

| Method | Original | This setup |
|---|---|---|
| Tracking software | SteamVR | libsurvive |
| Where markers sit on the cube | CAD design, checked by `cube_layout.py` | measured from recordings |
| Tracker-to-cube offset | 30 + 20 poses, `calib_offsets.py` | fitted from two cube recordings |
| Camera-to-tracker on the head | separate calibration | measured again from the opening of every recording |
| Clock matching | wrist twists, `sync.py` | both on one computer clock, one fixed delay (90 ms) |
| Lens calibration | two board recordings that must pass | one board recording plus two head-worn ones; provisional |
| Report | `compare.py` pass or fail | own error figures, no pass or fail |

## Hardware

### ArUco stickers on the cubes

Nine of the ten stickers differ from `MARKERS.md`. They are firmly fixed, and the software uses their real places.
"Inner" faces the other gripper. Turns are as seen looking straight at the face.

| Gripper | ID | Original face | Real face | Turned from that face's design direction |
|---|---|---|---|---|
| Right | 20 | inner | **back** | 90 deg anticlockwise |
| Right | 21 | back | **outer** | 180 deg |
| Right | 22 | top | top | 90 deg clockwise |
| Right | 26 | outer | **inner** | no |
| Right | 29 | under | under | no (matches) |
| Left | 23 | inner | **top** | 180 deg |
| Left | 24 | back | **inner** | 180 deg |
| Left | 25 | top | **outer** | 90 deg clockwise |
| Left | 27 | outer | **back** | 90 deg anticlockwise |
| Left | 30 | under | under | 90 deg clockwise |

Because of this, the original `cube_layout.py` stops, and the original scripts would give wrong gripper poses unless the real places are used. The measured places are in `tools/cube_model.json` (first fit) and `tools/cache/setup_v2.json` (used for the results, with the tracker-to-cube offsets). Both `rig.json` files and `MARKERS.md` still show the design faces.

### Everything else

| Item | Original guide | This setup |
|---|---|---|
| Computer | Linux PC with SteamVR | Jetson Orin NX only |
| Base stations | 2, over 2 m high, on walls or heavy poles | 2, about 1.20 m high, on light tripods, 1.80 m apart |
| Head test | 4 stations for a pass or fail | 2 stations |
| Trackers | VIVE Tracker 3.0 on each gripper, one as reference | same, named `R`, `L` and `cam` |
| `cam` tracker | on the camera stand, then on the head | on the head mount with the camera |
| Tracker axes | CAD mount frame | libsurvive's frame is turned 180 deg about z and shifted about (-2, 32, 2) mm |
| Head camera | recorded through StereoRX | stereo camera, 1920x1200 per eye, read directly over USB |
| Gripper cameras | not used by the benchmark | disconnected |
| Calibration board on the table | fixed during fixed-camera takes | removed; not used for a head-worn run |
