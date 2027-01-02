# Jetson setup and first benchmark

The benchmark on a Jetson Orin NX with libsurvive instead of SteamVR: a head-worn stereo camera reads the ArUco cube on each gripper, and three Vive trackers give the reference.

- **Final result:** [benchmark report, tasks 0 to 3](reports/benchmark_round1/Benchmark_report.pdf), recorded 2 January 2027. [Plan](reports/Benchmark_plan.pdf)
- Background only: [trial run of 1 January](reports/Final_run_report.pdf), made before the benchmark
- **Changes from the original, including the ArUco stickers:** [CHANGES.md](CHANGES.md)

## What is different from `main`

| Topic | `main` | Here |
|---|---|---|
| ArUco stickers | design places | nine of ten on another face or turned (next section) |
| Marker size | 38.0 mm | 37.96 mm, by caliper, in `jetson/rig.json` |
| Computer and tracking | Linux PC with SteamVR | Jetson Orin NX with libsurvive |
| Recording | `log_vive.py` and StereoRX | `log_survive.py` and `jetson/tools/record_take.py`, both on one clock |
| Time sync | wrist twists, `sync.py` | fixed 90 ms soft-sync, applied after every recording |
| Sticker places and tracker offsets | from CAD and 30 + 20 poses | measured from recordings of our cubes |
| Head tracker to camera | separate calibration | measured at the start of every recording |
| Base stations | over 2 m high; 4 for a head test verdict | 2, about 1.20 m high |
| Report | `compare.py`, pass or fail | `bench.py`, error figures without a verdict |

No original code is changed. Only `.gitignore` and a pointer in the main `README.md` are edited; everything else is new. Full list, with every sticker and script: [CHANGES.md](CHANGES.md). Line by line: [compare with main](https://github.com/Badri1401/vive-tracker-umi-benchmarking/compare/main...jetson-benchmark).

## Important: the ArUco stickers are not where this project expects them

Nine of the ten stickers on our cubes sit on another face, or are turned, compared with `MARKERS.md` and `rig.json`. They are firmly fixed.

| Gripper | Back | Outer | Top | Inner | Under |
|---|---|---|---|---|---|
| Right, design | 21 | 26 | 22 | 20 | 29 |
| **Right, ours** | **20** | **21** | 22 (turned) | **26** | 29 |
| Left, design | 24 | 27 | 25 | 23 | 30 |
| **Left, ours** | **27** | **25** | **23** | **24** | 30 (turned) |

- **Scripts in `jetson/tools` are safe:** the benchmark uses the places measured on our cubes, in `jetson/tools/cache/setup_v2.json`.
- **Do not use the original scripts on recordings of our grippers** (`process_take.py`, `read_cube.py`, `calib_offsets.py`, `compare.py`). They assume the design places and would give wrong gripper poses. `cube_layout.py` notices the difference and stops.
- **Do not use `setup_v2.json` for other grippers.** With stickers in the design places, or a tracker mounted differently, it must be measured again.
- Changing the face names in `rig.json` is not enough, because that file cannot say how far a sticker is turned. The turns are in [CHANGES.md](CHANGES.md).

## Final result: tasks 0 to 3, one round

| Camera against Vive, typical / 9 of 10 under | Right | Left |
|---|---|---|
| Position | 5.2 / 8.5 mm | 6.2 / 10.2 mm |
| Rotation | 1.6 / 4.0 deg | 4.6 / 6.1 deg |
| Camera delay behind the tracker log | 88 to 90 ms | 88 to 91 ms |
| Timing error remaining after the 90 ms soft-sync | up to 1.6 ms | up to 2.4 ms |
| Within 10 mm of Vive (cube not seen counts as a miss) | 90% | 82.5% |

Provisional: one round, two base stations, and a lens calibration that did not pass the project's own limit. Vive is the reference, not the truth. The left gripper has a constant turn of about 4 degrees that is not corrected in this table. Used live, the camera's answer is about 320 ms late.

### By task

Each pair is typical / 9 of 10 under.

| Task | What was done | Score | Right, mm | Left, mm | Right, deg | Left, deg | Delay R / L |
|---|---|---|---|---|---|---|---|
| 0 Basic motions | lines, turns, circles and figure 8s in the air | - | 5.7 / 9.8 | 6.2 / 11.1 | 1.6 / 3.7 | 4.6 / 6.1 | 88 / 88 ms |
| 1 Test tubes | six tubes moved in one rack, handed over in the air | 4 of 6 | 5.6 / 8.3 | 5.6 / 10.4 | 1.8 / 5.7 | 4.7 / 5.8 | 90 / 91 ms |
| 2 Lego blocks | one block in each gripper, joined and pulled apart | 5 of 5 | 4.0 / 6.6 | 5.9 / 9.9 | 1.0 / 2.1 | 4.3 / 5.5 | 90 / 88 ms |
| 3 Fast blocks | ten blocks moved to another box and back, fast | 20 of 20 | 4.7 / 7.7 | 6.7 / 9.5 | 1.9 / 4.6 | 4.7 / 6.5 | 90 / 88 ms |

- **Sync:** 90 ms works for both grippers in every task. The head tracker is 4 to 6 ms off, just past our 5 ms target in the test tube task.
- **Speed:** fast movement does not make the position worse.
- **Left gripper:** removing its constant turn (about 4 deg) brings its typical rotation from 4.6 to 1.4 deg. It does not change its position difference, whose cause is not known.
- **Against the guide's simulation** (head camera, two stations: 5.8 / 10.2 mm, 1.1 / 1.6 deg): position is better on the right and about equal on the left; rotation is worse on both.
- **Head tracker fit:** its place on the camera is fitted on both grippers, which do not fully agree. Fitted on the right only, the right gives 4.0 / 7.7 mm and the left 8.0 / 15.2 mm.
- **Lens calibration:** about 59% of left and 17% of right readings lie in picture regions where its check had few points.
- **Not done:** the 10-minute still test (two 3-minute ones instead), the offset poses and `compare.py`. This is not an official pass.
- **Joined Lego blocks:** the distance between the grippers stayed steady to about 1 to 2 mm on both paths.
- **Task 3:** the right gripper comes from a repeat (`bench_fast_1b`), because in the first recording the camera pointed too low and saw its cube in only 74% of pictures.
- **Against the guide:** it has no pass or fail for a head camera with two stations. Its limit for four stations (4 / 7 mm, 1 / 2 deg) is not met.

## Use

1. Build libsurvive in `~/libsurvive` and calibrate the base stations. Set up this project's `.venv` as in the main README. If ffmpeg is older than 5.1, copy `ffmpeg_wrapper.sh` to `.venv/bin/ffmpeg` and make it executable.
2. Copy `jetson/rig.json` over `rig.json` and put your tracker and camera serial numbers in it (`right`, `left`, `reference`, `head`). Do not commit the filled-in file.
3. Record. Wait for GO, and press Enter to stop. Soft-sync runs by itself:

       python3 jetson/tools/record_take.py my_take

   Synced poses are in `takes/my_take/synced/synced_poses.csv`. The 90 ms is for this camera; measure it again for another one.
4. Analyse, from `jetson/tools` with the `.venv` active. The opening is the first part, with the grippers resting and the head looking around:

       python raw_read.py my_take --step 3 --jobs 5
       python bench.py my_take OPENING_SECONDS STOP_SECONDS out.npz

`bench_stats.py`, `bench_check.py` and `bench_report.py` are written for the five takes of this benchmark. The live dashboard goes in `~/libsurvive/tools/live_tracker`.

## Not in this repository

The code does not hold recordings. The tracker recordings, soft-synced poses, marker corners and calibration of tasks 0 to 3 are a separate download (99 MB): [benchmark data](https://github.com/Badri1401/vive-tracker-umi-benchmarking/releases/tag/benchmark-tasks-0-to-3). Its `START_HERE.md` gives the commands that reproduce these results. The original videos are not published.

Earlier experiments, kept for the record: `a4_test.py`, `evaluate.py`, `fast_read.py`, `find_faces.py`, `head.py`, `head_report.py`, `provisional_calib.py`, `report_take.py`, `still_precheck.py`. Some of their parts are used by the scripts above.
