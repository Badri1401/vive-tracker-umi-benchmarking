# Vive Tracker against marker cube, on the UMI gripper

> **Jetson version and first results (2 January 2027):** see [jetson/README.md](jetson/README.md) for the results of tasks 0 to 3 and what is different there. On those cubes the ArUco stickers are not in the design places.

How exactly does the head camera find the UMI gripper from its marker cube? This project answers that with a **Vive Tracker 3.0** on the same gripper as the comparison. It can also give the gripper position from the Vive when the cube is hidden.

> **At the rig, open [`GUIDE.html`](GUIDE.html)** in a browser: download the repository first, then double-click the file or type `xdg-open GUIDE.html`. GitHub shows only its source text. It leads you through everything step by step: all prerequisites on top, 15 steps with tick boxes, **moving 3D pictures of the real gripper**, every command to copy, and what to do for every STOP message. It works offline.

**State, 30 Dec 2026.** The software is tested with made-up recordings whose true answer is known. It has **not yet run on the real rig**. What is still unproven is listed [below](#not-proven-yet).

![The camera reads the cube, the base stations reach the tracker, both answers meet at the gripper base](docs/img/idea.gif)

## Contents

1. [What you need](#what-you-need)
2. [Install and try it without hardware](#install-and-try-it-without-hardware)
3. [How it works](#how-it-works)
4. [The real run, in short](#the-real-run-in-short): steps, what each one needs, commands
5. [Scripts](#scripts)
6. [Files that come out](#files-that-come-out)
7. [When is it good enough?](#when-is-it-good-enough)
8. [Markers](#markers)
9. [What this test cannot tell](#what-this-test-cannot-tell)
10. [Not proven yet](#not-proven-yet)
11. [Tests](#tests)
12. [Folder](#folder)
13. [Privacy](#privacy)
14. [Sources](#sources)

## What you need

| Thing | Number | Note |
|---|---|---|
| UMI gripper V11 with marker cube | right and left | the bracket also fits V13 by calculation |
| Vive Tracker 3.0 | 3 | right gripper, left gripper, camera stand |
| SteamVR Base Station 2.0 | 2 | both in the **front** corners of the room, higher than 2 m, fixed so that they cannot move |
| Head camera (stereo, 1920 × 1200 for each eye, 30 pictures/s) | 1 | the recorder that writes `S_…` sessions; no VR headset is needed |
| Vive bracket, 3D print | 1 right, 1 left | `design/bracket/*_PRINT.stl`, matt black PLA, 100 % infill |
| Screw M4 × 16 mm, socket head | 4 | **never longer:** a longer one hits the claw |
| Screw 1/4"-20 × 1/2" | 2 | **never longer:** it would hit the bottom of the tracker |
| `prints/PRINT_A4_glossy.pdf`, printed at 100 % | 1 | page 1: ten cube markers, page 2: calibration board |
| Linux PC with SteamVR, Python 3.10 or newer, ffmpeg, poppler-utils | 1 | Valve names Ubuntu 20 or newer as an example |

Also: a heavy table, a heavy stand for the camera, a steel ruler, a stiff flat plate for the board, three USB-C data cables, a Steam account and the StereoRX decryption kit. The full list to tick off is in part 0 of the guide.

## Install and try it without hardware

The repository is public: no GitHub account is needed. Without git, use "Code", "Download ZIP" on the GitHub page.

```bash
git clone https://github.com/Badri1401/vive-tracker-umi-benchmarking.git
cd vive-tracker-umi-benchmarking
sudo apt install ffmpeg poppler-utils python3-venv
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
source .venv/bin/activate
python demo.py
```

`demo.py` makes recordings with a known answer, runs the whole chain on them and writes `demo_out/report.html`. It takes about one minute and 350 MB of memory. At the end it shows how far the result is from the known answer.

## How it works

```
      Vive world W                              head camera C (left lens)
           │                                         │
           │ T_W_G  from the Vive                    │ T_C_Q  from the markers
           ▼                                         ▼
   tracker on gripper G ──── T_G_Q, fitted ───► marker cube Q ──── from CAD ───► gripper base B

   camera on a stand:   T_W_G · T_G_Q              =  T_W_C · T_C_Q
   camera on the head:  inv(T_W_H) · T_W_G · T_G_Q  =  T_H_C · T_C_Q
```

`T_A_B` is the pose of B seen from A. Two poses are unknown: where the camera stands in the Vive world (`T_W_C`) and where the cube sits seen from the tracker (`T_G_Q`). Both are found from 30 still poses, then tested on 20 **other** poses from a separate recording. Both ways must then give the same position of `base_link`; the difference is the result.

- **Clocks.** The camera and the PC share no clock. You twist the gripper quickly at the start and at the end; the turning speed of both systems is laid on top of each other. A third burst in the middle is only a test: it must fit within 2 ms.
- **Camera.** The calibration file inside the camera was wrong by more than 2 pixels on 5 of 6 cameras we checked. So we calibrate the head camera ourselves on a ChArUco board, and test it on a second recording.
- **Marker size.** Blur and bright paper make printed markers look too small, about 3 % in five real pictures. The software measures this for each marker and removes it.
- **No help from the Vive.** The cube pose is computed from the pictures alone. A missing cube pose counts as a miss.
- **It stops.** If a station, the camera stand or a tracker moved, if a file is damaged or if inputs do not belong together, there is no result, but a message in the form `STOP [code]: what happened, what to do`.

## The real run, in short

The guide explains each step, with moving pictures. This is the order, and what must be ready before each step.

| Step | What you do | Ready before | You have afterwards |
|---|---|---|---|
| 1 | Install the software, run `demo.py` | Linux PC, internet | a working chain on made-up data |
| 2 | Print and measure markers and board | printer, steel ruler, flat plate | ten markers on the cubes, the board on its plate |
| 3 | Fit brackets and trackers | step 2, two printed brackets, screws | two grippers, all markers uncovered |
| 4 | Fix the base stations | wall mounts or strong clamps | two stations in the front corners |
| 5 | SteamVR without a headset, pair the trackers | steps 1 and 4, Steam account | three trackers and two stations, valid |
| 6 | Fill in `rig.json` | steps 2 and 5, one decrypted recording | serial numbers and marker sizes |
| 7 | Still test, knock test | steps 4 to 6 | proof that the Vive stands still |
| 8 | Calibrate the head camera | steps 1 and 2, decryption kit | `calib/head_camera_<serial>.json` |
| 9 | Build the stand | steps 3 to 8 | a measuring place nobody touches |
| 10 | Learn how one take goes | step 9 | |
| 11 | Check takes | steps 9 and 10 | `calib/cube_<hand>.json`, checks passed |
| 12 | 30 poses to solve, 20 to test, each hand | step 11 | `calib/stand.json`, passed |
| 13 | Benchmark takes | step 12, nothing touched since | all takes processed |
| 14 | Report and URDF | steps 12 and 13 | `out/report.html`, `out/poses.csv`, URDF |
| 15 | Head test, later | four stations and a head bracket | |

**Step 3, fitting the bracket**

![Fitting the bracket and the tracker, step by step](docs/img/bracket.gif)

**Step 10, one take from start to end.** The twists match the two clocks.

![One take: logger, camera, wait, home, twists, work, twists, work, twists, home, stop](docs/img/take.gif)

**Step 12, the still poses**

![Thirty still poses in different places and directions](docs/img/poses.gif)

**The commands**

```bash
# trackers and stations
python log_vive.py --list
python log_vive.py --out takes/still_1/vive --seconds 600
python check_still.py --still takes/still_1/vive

# which head camera is it? (camera_serial in rig.json)
python -c "from vb.rig import load_stereo; print(load_stereo('<S_…-decrypted>/stereo_calibration.bin').serial)"

# is rig.json complete? which tracker is which?
python -m vb.rig rig.json
python log_vive.py --list --rig rig.json

# head camera, two board recordings
python calib_camera.py --board A4 --square-mm 30.0 --marker-mm 22.0 --check-mm 180.0 \
  --fit <S_recording_1-decrypted> --test <S_recording_2-decrypted> --out calib

# where the markers really sit on the cube
python cube_layout.py --session <layout session> --rig rig.json --stereo calib/head_camera_SERIAL.json --hand right --out calib

# every take: log first, then process
python log_vive.py --out takes/NAME/vive --rig rig.json
python process_take.py --take takes/NAME --session <S_…-decrypted> --stage stand

# offsets, from 30 poses, tested on 20 others
python calib_offsets.py --stage stand --fit takes/calib_right takes/calib_left --test takes/test_right takes/test_left \
  --expected-fit 30 30 --expected-test 20 20 --out calib/stand.json

# result
python compare.py --calib calib/stand.json --take takes/slow_right_1 takes/slow_right_2 --out out
python make_urdf.py --calib calib/stand.json --out out
```

Replace the 30 and 20 by the number of poses you really made. If SteamVR lists no station, add `--stations 2` to `calib_offsets.py` and `compare.py`.

## Scripts

| Script | What it does | Writes |
|---|---|---|
| `log_vive.py` | Records trackers and stations from SteamVR. Needs only the package `openvr` | `takes/<name>/vive/` |
| `check_still.py` | Still test, knock test, lasers on and off, home placements, tracker refit, ruler test, direction test | message, pass or STOP |
| `calib_camera.py` | Calibrates both lenses of the head camera on the board, tests on a second recording | `calib/head_camera_<serial>.json` |
| `cube_layout.py` | Measures where each marker really sits on the cube | `calib/cube_<hand>.json` |
| `read_cube.py` | Finds the markers in every picture and computes the cube pose | `cube.csv`, `cube.json` |
| `sync.py` | Matches the two clocks from the twists | `sync.json` |
| `process_take.py` | Runs `read_cube.py` and `sync.py` for one take | as above |
| `calib_offsets.py` | Finds and tests the two unknown poses | `calib/stand.json` or `calib/head.json` |
| `compare.py` | Compares cube and Vive, gives one gripper position for each picture | `out/report.html`, `out/poses.csv` |
| `make_urdf.py` | Puts tracker, cube and camera frames into the V11 URDF | `out/umi_v11_<hand>_vive.urdf` |
| `make_prints.py` | Makes the calibration boards and `MARKERS.md`, reads every PDF back | `prints/` |
| `demo.py` | The whole chain on made-up recordings | `demo_out/` |

`read_cube.py` needs time: about 2.5 to 4 minutes for one minute of video on our laptop (measured on a recording of 49 s: 119 s with 3 processes, 180 s with 1). It takes up to 3 processes and about 1 GB of memory by itself; `--workers 1` uses less memory.

`python <script> --help` shows all options. You edit two files by hand: `rig.json` (serial numbers and measured marker sizes) and, once, the line `DISTANCE_CONFIRMED` in `vb/limits.py` (guide, end of step 11). `python -m vb.rig rig.json` shows what is still missing in it.

## Files that come out

`out/report.html` starts with the answer in one sentence, then the warnings, then the tables.

`out/poses.csv` has one row for each picture and hand:

| Columns | Meaning |
|---|---|
| `take`, `video_frame`, `t_us`, `t_pc_us`, `hand`, `segment` | take, picture number, camera time, PC time, hand, part of the take (`home`, `burst`, `task`, `outside`) |
| `source` | `cube`, `vive` or `none`: where the position in this row comes from |
| `x, y, z, qx, qy, qz, qw` | pose of `base_link` in the Vive world, metres and quaternion |
| `cube_status`, `n_markers`, `rms_px`, `vive_valid` | how good each source was in this picture |
| `cube_…`, `vive_…` | both poses, when both exist |
| `diff_base_mm`, `diff_tip_mm`, `diff_deg` | difference between the two, at the base and at the fingertips |
| `speed_mm_s`, `turn_deg_s`, `distance_m` | how fast the gripper moved and how far it was from the camera |

All file formats: [`SPEC.md`](SPEC.md), section 4.

## When is it good enough?

Measured on the test poses, at `base_link`. Fixed before the first recording. Each hand must pass on its own.

| Test | Typical pose (median) | 9 of 10 poses | No pose above |
|---|---|---|---|
| Camera on a stand | 2 mm and 1° | 4 mm and 2° | 10 mm |
| Camera on the head, 4 stations | 4 mm and 1° | 7 mm and 2° | 10 mm |
| Camera on the head, 2 stations | only a report, no pass or fail | | |

What a rig without any fault should show, from our simulation (typical / 9 of 10): on the stand 1.3 / 2.1 mm with two stations; on the head 5.8 / 10.2 mm with two stations and 2.8 / 4.8 mm with four. All other limits are in `vb/limits.py`; those marked "proposal" must be confirmed on the first real recordings.

## Markers

Dictionary `DICT_4X4_50`, black square 38.0 mm. Sides as the person holding the gripper sees them.

| Side of the cube | Right gripper | Left gripper | Top edge points |
|---|---|---|---|
| Back | 21 | 24 | up |
| Top | 22 | 25 | to the fingertips |
| Inner (towards the other hand) | 20 | 23 | up |
| Outer | 26 | 27 | up |
| Under, to the forearm | 29 | 30 | away from the gripper base |

- **Never use 28**, and never the same number twice on the rig.
- Keep 17, 18, 37, 48 and 49 away from the rig: they show up as false readings.
- Calibration board: `DICT_5X5_100`, IDs 0 to 23, 8 × 6 squares.

More: [`MARKERS.md`](MARKERS.md).

## What this test cannot tell

- It shows how well cube and Vive **agree**. It is not the absolute accuracy.
- **In motion the Vive is not a ruler.** A study measured about 11 mm of error at 50 mm/s with two stations, and 0.44 mm on each axis standing still. So the still poses judge the cube; the moving parts only show how much the two systems disagree.
- A cube that is glued on slightly turned stays hidden, because the fitted offset swallows it.
- A constant delay between the camera and the Vive is removed by the clock match and stays unknown. The numbers do not describe live control.
- The cube is read by `read_cube.py`, not by the software used in production.

## Not proven yet

- SteamVR without a headset: do the stations and the world number (`universe_id`) appear in the log?
- Does SteamVR report a station that was pushed? The knock test (guide, step 7) answers it.
- The poll rate of the logger on the real PC.
- Reading a real V11 cube: there is no two-eye recording of it yet.
- The fit of the printed bracket on gripper and tracker.
- The distance check (both eyes against marker size) on a real camera, and how soft its pictures are. Until it is switched on, every result carries the red line `distance_unconfirmed`. The chapter "Red lines" of the guide explains every red line.
- All limits marked "proposal".
- Two trackers with exchanged serial numbers can pass the clock match in a short take in which both grippers move (seen in the simulation at 40 s; the longer takes stopped with `serials_swapped`). Step 5 of the guide avoids it: plug in one tracker at a time and write its number on it.

## Tests

```bash
python -m pytest tests -q -n 4 -m "not video"     # logic, made-up recordings
python -m pytest tests -q -n 2 -m video           # draws and reads videos, slower
```

`tests/fake.py` makes the recordings. It imports nothing from `vb/`, so a mistake in the library cannot hide in the test data. Every STOP message has a planted fault that must trigger it (`SPEC.md`, section 6). `tests/run_full_video.py` runs one whole chain with drawn videos: pictures, cube, clocks, offsets, report, URDF. On our laptop it took 16 minutes (30 December 2026) and passed. Against the known truth the trackers were off by 0.21 and 0.29 mm, the camera by 0.30 mm, and the gripper position from the cube typically by 0.26 mm, 9 of 10 below 0.67 mm (653 pictures). Vive noise, picture noise and motion blur are simulated in it, but a real camera and a real Vive can behave worse, so do not expect these numbers on the rig. Tests on our own real recordings are skipped on other computers.

If pytest fails with `No module named 'yaml'` or names `launch_testing`, a ROS installation is on your `PYTHONPATH`: run it as `PYTHONPATH= python -m pytest …`.

## Folder

| Path | Content |
|---|---|
| `GUIDE.html` | the step-by-step guide with moving pictures; one file, works offline |
| `docs/` | what the guide is made of, and its checks: [`docs/README.md`](docs/README.md) |
| `rig.json` | serial numbers and marker sizes: **fill this in** |
| `prints/` | markers and calibration boards as PDF: [`prints/README.md`](prints/README.md) |
| `design/` | bracket STL and STEP, V11 frames, URDF and meshes (copies, do not edit): [`design/README.md`](design/README.md) |
| `vb/` | shared library: [`vb/README.md`](vb/README.md), names in [`vb/API.md`](vb/API.md) |
| `tests/` | tests and made-up recordings: [`tests/README.md`](tests/README.md), [`tests/FAKE.md`](tests/FAKE.md) |
| `PLAN.md` | goal, method, takes, reasons |
| `SPEC.md` | exact behaviour of every script: formulas, file formats, limits, faults |
| `REVIEW.md` | how the plan was reviewed, scores, devil's advocate |
| `checks/README.md` | which file supports which number |

## Privacy

Recordings, decrypted videos, calibration results, reports and keys are kept out of git by `.gitignore`. **Never add the decryption key of the recordings:** it opens every session of the fleet.

## Sources

- HTC, *VIVE Tracker (3.0) Developer Guidelines* v1.1: pin, screw, field of view, antenna distance.
- Tracker shape in the pictures: `i2rt` by I2RT Robotics, MIT licence, `design/meshes/vive_tracker_LICENSE.txt`.
- *Sensors* 2023, 23(2), 725: error of the Vive Tracker with 2 and 4 stations, still and moving.
- Valve, OpenVR documentation and header `openvr.h`; `openvr` for Python.
- OpenCV: ArUco, ChArUco, `calibrateRobotWorldHandEye`.
- Details and links: `PLAN.md` and `SPEC.md`.
