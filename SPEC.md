# SPEC: Vive against marker cube, software

Version 5, 30 Dec 2026, after review round 4. Build contract for the code in `VIVE_BENCHMARK/`. Goal, takes and what the user does are in `PLAN.md` and `GUIDE.html`. If code and this file disagree, this file wins. If this file and a measured fact disagree, the fact wins and this file is corrected first.

**Needed on the computer:** `VIVE_BENCHMARK/.venv/bin/python` (3.10; opencv 4.12.0, numpy 2.2.6, scipy 1.15.3, matplotlib, reportlab, tqdm, openvr 2.12.1401, mujoco 3.3.7, trimesh, pytest), and the programs `ffmpeg` with libx265, `ffprobe`, `pdftoppm`. All are installed here. Nothing else.

## 0. Rules for every file

1. **Units:** metres, radians, seconds or µs/ns inside the code. Millimetres and degrees only in names that say so (`_mm`, `_deg`) and in printed text. CAD files are in mm and are converted once, on loading.
2. **Names:** `T_A_B` is a 4×4 matrix, the pose of B seen from A: `p_A = T_A_B @ p_B`. No other naming for poses. Quaternions are x, y, z, w.
3. **No silent guesses.** Missing or contradictory input ends the run through `vb.stop.Stop(code, text)`: prints `STOP [code]: text`, one or two sentences that say what to do, exit code 2, no result file. All codes are in section 6, and every code has a planted fault there. A pose that is not measured is not written as a number.
4. **No help from the reference:** `read_cube.py` and `cube_layout.py` never open a Vive file.
5. Every number in a report comes from the files named in that report, with their SHA-256. Test data is never fit data; the code checks this by SHA-256.
6. Input is a **decrypted** session folder. Never write into it. Outputs go to `--out`. Never overwrite without `--force`.
7. A script that can run longer than a few seconds shows a live bar on stderr (`tqdm`): done, total, %, rate, time left.
8. Memory: under 700 MB per process, ffmpeg included. Pictures are read one at a time. `cv2.setNumThreads(4)`. x265 always with `pools=1:frame-threads=1:rc-lookahead=0:bframes=0:ref=1` (311 MB; the normal settings took 768 MB).
9. Every limit is in `vb/limits.py` with one comment: where it comes from, or `proposal`. No limit is written anywhere else. Reports print the limits they used.
10. Every script has `--help` with one example. Comments explain why, in plain English.

## 1. Facts the code relies on

| Fact | Value | Checked in |
|---|---|---|
| Encrypted | the recorder writes `video.h265.srx`, `stereo_calibration.bin.srx`, …; the decryption kit makes `<session>-decrypted/` with the plain files | `StereoRX-Client-Decryption-Kit-2026-08-11/CLIENT-README.md` |
| Head video | `video.h265`, raw HEVC, 3840 × 1200: two pictures of 1920 × 1200 side by side, 30 pictures/s | ffprobe |
| Eyes | **first half = left eye = `cam0`**, `sensor_idx` 0, `side`=`left`. Near points are shifted further to the right in the first half than far points: −7 px against −48 px in recording "head 25 Sep A", where the lens centres differ by −48 px | `checks/eye_order_far_near.txt`; same result on 6 cameras in the review |
| Timing file | `h265_frame_meta.csv`, one row per eye and picture. `video_frame` = number of the picture in the decoded video, from 0 | 1145 packets = 1145 decoded = highest + 1 |
| Time of a picture | when `valid_flags` = 31: `frame_pts_us` = `exposure_start_pts_us` = start of the exposure on the camera's own clock. Middle = `frame_pts_us + exposure_us/2` | 3 recordings, difference 0 |
| Start of a recording | rows with `valid_flags` = 3: no exposure value, `frame_pts_us` is another moment (line start, about 10 ms later), the eyes differ by 8 to 13 ms. **No time may be used.** 6 of 66 recordings start like this, all from the 7 with wrist cameras; it lasted 0.6 to 10 s, once 71.7 s | `checks/picture_times_all_recordings.txt` |
| Gaps | 14 of 66 recordings have jumps in time, 12 in the first 4 s, 2 at about 41 and 44 s | same |
| **After a gap the picture times can be wrong by one or two whole pictures** | +35 ms and +70 ms against the head gyro, in both eyes, until the end of the clip; before the gap +2 ms. Equal picture counts do not show it | `checks/picture_times_against_gyro.txt` |
| Double row | `video_frame` 31 of recording "head 25 Sep A" has `frame_id` 142 and 143 | same session |
| Head sensor: whole picture at once or line by line? | **not known.** Line by line would make the time depend on the height in the picture | open question |
| Calibration file, version 2 | bytes 0-3 `ZXCZ`, uint32 version, uint32 text length n, serial (zero-padded) up to byte 64, n bytes of YAML, uint32 CRC32 (zlib) over everything before it, header included | 4 sessions |
| In the YAML | `cam0`, `cam1`: `intrinsics` [fx, fy, cx, cy], `distortion_coeffs` 5 numbers for OpenCV (k1, k2, p1, p2, k3), `resolution`; `cam1.T_cn_cnm1` = `T_C1_C0` in metres, x = −0.0606; `cam0.T_cam_imu` | recording "1 Dec" |
| Calibration file, version 1 | same 64-byte header, then 112 little-endian doubles, then the CRC32. K0 [0:9], D0 [9:17] (8 numbers, OpenCV order), K1 [17:26], D1 [26:34], R [34:43], T [43:46] in **mm**; R, T = `T_C1_C0`. The rest is not used | CRC and det R = 1 on 2 files, `checks/eye_order.txt` |
| **The stored calibration often does not fit the pictures** | median miss 0.53, 2.33, 2.72, 2.73, 9.04 and 11.21 px on six cameras; 0.3 to 0.7 px after correcting a rotation of 0.1 to 1.6°. So 5 of 6 are off by more than 2 px | `checks/stereo_calibration_fit.txt` |
| Vive poses | OpenVR, right-handed, y up, metres. Valid = connected and `bPoseIsValid` and `eTrackingResult` = 200. The pose has no time stamp of its own | `openvr.h` |
| Vive world | `TrackingUniverseRawAndUncalibrated`: "coordinate system defined by the driver. It has Y up". It does not depend on SteamVR's room setup; `T_W_C` takes up the constant. The header adds "You usually don't want this one", meant for games. I2RT uses `Standing` | `openvr.h`, `vive_tracker.py` |
| Vive tracker frame | origin at the 1/4" screw on the mounting face, z out of the mounting face away from the dome, y towards the pogo pins | I2RT `i2rt/yumi/README.md` |
| PC clock | Linux: `time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)`, not adjusted by NTP. Windows: `time.perf_counter_ns()`; `time.monotonic_ns()` there has 15.6 ms steps in Python 3.10 | Python 3.13 release notes, `man clock_gettime` |

## 2. Markers

Read back from the real print sheets (`UMI/V11_FINAL/vendor_package/UMI_V11_gripper_3D_print/MARKER_STICKERS_print_at_100_percent.pdf` and page 1 of `prints/PRINT_A4_glossy.pdf`) at 600 dpi: ten markers, each once, side 37.97 to 38.01 mm. Dictionary **DICT_4X4_50**, black square **38 mm**, white pad 44 mm, so only 3 mm of white around the marker. Faces as the wearer sees them, x to the wearer's right.

| Face (frame name in `frames_V11.json`) | Right gripper | Left gripper | Top edge of the print points to |
|---|---|---|---|
| back (`cube_back`) | 21 | 24 | up |
| top (`cube_top`) | 22 | 25 | fingertips |
| inner side | 20 (`cube_left`) | 23 (`cube_right`) | up |
| outer side | 26 (`cube_right`) | 27 (`cube_left`) | up |
| under, towards the forearm (`cube_under`) | 29 | 30 | backwards, away from the gripper base |

**All other IDs near the rig**

| IDs | Where | Rule |
|---|---|---|
| 0, 1 (DICT_4X4_50) | claw stickers in the clip of 29 Dec | ignored |
| 0 to 16 (as noted in December, dictionary to be confirmed) | lab ChArUco board | grippers out of the picture while recording this board |
| 2 to 19 | standard sheets | keep off the rig |
| 17, 18, 37, 48, 49 | nowhere on the rig | seen as **false readings** in the review and in my own search (17 and 49 in videos without cubes, 17 and 37 in `checks/real_cube_recording.txt`, 18 and 48 in drawn views of the new board). Never print them for this rig |
| 0 to 5 | older cubes, still seen in recording "old cubes 15 Dec" | not on the V11 rig |
| 28 | nowhere | never use: misread 3 times in 445 records |
| 31 to 36, 38 to 47 | free | |
| tagStandard41h12: 0, 1 and 2000 to 2005 | table and old grippers | another family, not read here |
| **DICT_5X5_100, 0 to 23** | new calibration board made here | another dictionary. None of its false 4×4 readings was a cube ID |

The pose of each face comes from `frames_V11.json`, never typed in by hand. Marker frame: origin at the marker centre, x to the right edge, y to the top edge, z out of the sticker. OpenCV gives the corners as top-left, top-right, bottom-right, bottom-left: `(-s,+s,0), (+s,+s,0), (+s,-s,0), (-s,-s,0)` with `s` = half the side.

## 3. Shared library `vb/`

### 3.1 `vb/stop.py`, `vb/limits.py`
`Stop(code, text)`; `run_main(fn)` that prints it and returns exit code 2. `limits.py`: the table of section 7 as constants, each with its source comment.

### 3.2 `vb/geom.py`
`make(R,t)`, `inv(T)`, `exp_so3`, `log_so3`, `quat_from_R`, `R_from_quat`, `pose_error(A,B) -> (metres, radians)` from `inv(A)@B`, `mean_pose(list, weights=None)` (rotation: SVD of the mean matrix), `interp_poses(t, T, ok, t_new, max_gap) -> (T_new, ok_new)` (linear and slerp; not ok when either neighbour is not ok, further apart than `max_gap`, or outside the range), `turn_between(t, T, t0, t1) -> rad/s` over given windows, `YUP_TO_ZUP` = `[[1,0,0],[0,0,-1],[0,1,0]]`.

### 3.3 `vb/rig.py`
- `load_rig(path) -> Rig` from `rig.json` (4.1), the frames file and the CAD tracker pose (`tracker_in_cube` = `T_Q_G`, `tracker_in_base` = `T_B_G`). Checks: IDs unique over both hands, 0 to 49, not 28; each face exists; IDs equal those in the frames file for that hand; tracker serials different.
- `Rig.T_Q_M(hand, id)`, `Rig.T_B_Q`, `Rig.T_B_G_cad(hand)`, `Rig.T_G_Q_cad(hand)`, `Rig.side_m(id)`, `Rig.size_measured(hand)`, `Rig.hand_of(id)`, `Rig.use_layout(path)` (then `T_Q_M` comes from `calib/cube_<hand>.json` and `Rig.layout_source` says so).
- `load_stereo(path) -> Stereo(K0,D0,K1,D1,T_C1_C0,size,serial,source,T_C0_IMU or None)` from `stereo_calibration.bin` version 1 or 2, or from our own `head_camera_<serial>.json`. Wrong CRC: stop `crc`; unknown version: stop `version`. Version 1 has no picture size: only for tests, `read_cube.py` refuses it with `size`. `EgoSession` compares the serial in the stereo file with the one in the recording's own calibration file; different: stop `serial`.

### 3.4 `vb/ego.py`
`EgoSession(folder, stereo)`
- Only `.srx` files there: stop `encrypted`. Picture size different from the calibration: stop `size`. No scaling.
- **Time of a picture:** only if there is exactly one row per eye, both `valid_flags` = 31, `exposure_us` > 0, `exposure_start_pts_us` = `frame_pts_us`, and the eyes differ by less than 200 µs. Then `t_us` = mean over both eyes of `frame_pts_us + exposure_us/2`. Otherwise none. **Nothing is filled in.**
- Gap = a jump between two pictures that both have a time. A bad start and the hole behind it are not a gap. The first 10 pictures after a gap get no time: in recording "head 25 Sep B" the visible jump comes 3 pictures after the last gap in the file.
- **Clean stretches:** a stretch ends at a double or single row, when time does not increase, or when the time step differs from the step in `video_frame` by more than 0.3 picture periods. A picture without a time inside a stretch does not end it if the pictures before and after agree. `main_stretch` = the longest one. Only pictures in it are used. A constant slip inside one stretch goes into the clock offset (5.7). A slip in the middle of a stretch has not been seen; the middle burst and the delay per 30 s (5.9) would show one.
- Counts: packets (ffprobe `-count_packets`) = highest `video_frame` + 1, and after a full read decoded pictures = the same. Needed, but not proof: stop `count` if not equal.
- `summary()`: pictures, seconds before the first valid time, stretches with start, end, length, share without a time, median exposure.
- `frames(start, stop, step)` gives `(video_frame, t_us or None, left_eye, right_eye)`, grey, one at a time.

`first_half_is_left(pictures)` for tests without cube or board: median raw shift of matches in the lowest quarter of the picture (near) minus the highest quarter (far); positive = first half is the left eye.

`check_stereo(stereo, left, right)` on 5 or more pictures spread over the main stretch, features matched between the eyes, `first half = cam0`:
- median distance from the epipolar line above 1.0 px: stop `calibration_misfit` with the value, "run calib_camera.py for this camera". Fewer than 200 matches: `not checked`, written into the output.

`check_distance(cube poses)`, run by `read_cube.py`: over all pictures with two or more markers in both eyes, median of (mean depth of the triangulated corners / mean depth of the same corners from the left-eye pose) − 1. **Absolute value** above 0.5 %: red line in the report; above 1.0 %: stop `distance_mismatch`, "lens pair moved or marker size wrong: measure the markers, then run calib_camera.py". Until the limits are confirmed on the first V11 recording with our own calibration (`DISTANCE_CONFIRMED` in `limits.py`, False at first; the tests set it to True) there is no stop, only the red line `distance_unconfirmed`, which `calib_offsets.py` also writes into its result and every report shows. It is set to True by hand in `limits.py`, with date and value in the comment, when one `layout` recording for each hand is within ±0.5 %, read with our own passed calibration, all ten markers measured and both ruler tests passed. Fewer than 50 such pictures: `not checked`, red line in the report. **Why:** `check_stereo` hardly sees a lens that is turned **sideways** against its file: 0.1° leaves the epipolar miss at 0.30 px but makes the cube wrong by 3.8 mm. Here it shows as 1.4 %. A marker error and a lens turn of opposite sign can cancel, so the caliper stays required. Very soft pictures (blur about 1.5 px) shift this value by up to −1 %; the blur of the real camera is measured on the first V11 video before `DISTANCE_CONFIRMED` is set.

`check_eye_order(poses_left_only, poses_right_only)` from the cube (2 or more markers in each eye) or the board: median x of `T_1_X · inv(T_0_X)` must be −60 ± 10 mm. +60 ± 10 mm: stop `eyes_swapped`. Anything else: stop `calibration_misfit`. Fewer than 20 pictures, or `--eyes left`: `not checked`.

### 3.5 `vb/vive_io.py`
`load_vive(folder, rig) -> Vive` with, per role (`right`, `left`, `head`, `reference`): `t_us, T_W_X, ok`; `T_W_X = make(YUP_TO_ZUP,0) @ M`. Also station poses, universe ID, zero-pose matrix, clock name and step. Rows with `call_us` above 2000 are dropped and counted. A pose that repeats bit for bit for more than 50 ms while "valid" (`frozen`) is counted and warned about; it is set not ok only if the tracker moved faster than 10 mm/s just before. Whether a truly still tracker repeats its pose is not known. Missing role: stop `role_missing`.
`same_world(a, b)`: universe ID equal, and each station seen in both has the same pose relative to every other within 2 mm and 0.2°, and the same absolute pose within the same limits. Otherwise stop `world_moved` with station serial and distance. **Not known is not the same as moved:** whether SteamVR gives a universe ID and valid station poses without a headset is not known. `same_world` returns a list of red lines: universe ID missing in both logs: "universe ID not checked"; no station with a pose in either log: "stations not checked, only home, board and reference tracker protect this take". Missing in only one of the two, or both known and different: stop. The same limits hold **inside** a log: every second against the median of the first 5 s; that median is the log's own value. **Reference tracker** (optional, stand stage): the third tracker, clamped to the camera stand. If its serial is in `rig.json` and it is in the log, `reference_motion(vive)` gives the largest shift and turn of its 1 s medians against the median of the first 5 s, with the time. Above 1.5 mm or 0.3° [proposal]: red line in `calib_offsets.py` and `compare.py`, "camera stand or a station moved at … s". Never a stop, never used in a pose: with 2 stations its own error is about as large as the limit. Without it the line says "no reference tracker". On the head only the head takes and `head.json` are compared: the world of `stand.json` does not matter, because only `T_G_Q` comes from it.

### 3.6 `vb/cube_pose.py`
Everything `read_cube.py` and `cube_layout.py` share: detector settings, pose of a cube from corners, sigma.
- Detector: `CORNER_REFINE_SUBPIX`, `cornerRefinementWinSize` 5, `relativeCornerRefinmentWinSize` 0.3 (OpenCV's spelling). A fixed window of 5 px was wrong by 1.05 px at 0.5 m; with 0.3 it was 0.29 px.
- **Edge shift.** Blur and bright white move every black-white edge into the black, so markers look too small: 0.3 to 5 % on drawn markers, about 3 % on five real head pictures (`checks/corner_methods.txt`). Another corner method (`CORNER_REFINE_APRILTAG`) does not cure it (still about 2 % on the real ones). It is measured and removed for each marker: warp the marker to 361 × 361 pixels with its corners at 60 and 300. Find the 50 % points of the outer edge on **all four sides**; this needs no white cell. Measure the border b only where the inner cell is white, on any side (**IDs 26 and 30 have one side without any**, so a rule "white cells on all four sides" would never correct them). With side S and border b in the same units the shift is s = 0.6 · (S/6 − b), one value for each marker. Put each side on its 50 % points, move it outwards by s, and intersect the sides again. Black level for the 50 % points: **one for each marker**, the 10th percentile of the darkest border values of its 16 profiles (a level for each cell leaves up to −1.8 %). Left on drawn markers, ten IDs, 27 kinds of picture: −0.80 to +0.09 %, so `EDGE_REST_PERCENT` = −0.22 (`checks/reviewers/camera/r5b.txt`). Markers without an outer edge on all four sides or with fewer than two border values (often steep or small ones) get the median shift in px of the corrected markers in the same picture and eye; if there are none, they are used as found. **They only help out:** if two or more markers of the same cube were measured on their own (both eyes counted together), the pose uses only those. **Tilted markers need their own shift in each direction:** blur is the same in all directions of the picture, but a tilted marker is shorter in one of them. One shift for all four sides leaves the short direction too small (−0.2 to −0.4 px on half a side at 60 to 80°, blur 0.8 px) and makes the long one too large (+0.2 to +0.3 px). That alone turns the cube by 0.5 to 0.8°, while the same poses with right corners and 0.1 px noise give 0.04 to 0.12° (`checks/corner_error_by_tilt_before.txt`). So: (1) the shift is **one length in picture pixels** for each marker; each border value is turned into pixels with the scale of its side, and the shift goes back into the warped marker with that scale. (2) Black **and white** level are one value for each marker (10th percentile): in the short direction a white cell is about a pixel wide and never looks fully white. (3) Each side gets a fitted line, not one offset, because the corners found by OpenCV can be skewed. (4) `EDGE_REST_PERCENT` is now 0. On drawn cubes never used for tuning the angle is then 0.04 to 0.13° at blur 0.8 px and 0.11 to 0.28° at 1.5 px (`checks/corner_error_by_tilt_after.txt`). The numbers further up in this point (−0.22, one shift in warped units) are the history of the older rule. Both kinds are counted for each ID; with this method it is rare on cubes turned up to 30° (8 of 2055 drawn markers, `checks/reviewers/camera/r5d.txt`). `cube.json` holds the median shift in px and in % of the side. `cube_layout.py` uses the same corners. Working example: `est4()` in `checks/reviewers/camera/r4b.py`. (The older `est()` in `checks/bias_real.py` has a mistake of one pixel; do not copy it.)
- Pose: all corners of one cube in both eyes, corner error in pixels through the full lens model, robust loss (soft-L1, 1 px), analytic or numeric Jacobian. Start: SQPnP with two or more markers in one eye, both IPPE solutions with one marker. Two different markers, one in each eye: IPPE starts from both.
- `rms_px` = root of the mean squared error **per corner coordinate**. `sigma` from the Jacobian with the larger of 0.2 px and `sqrt(sum of squares / (numbers − 6))`.

## 4. Files

### 4.0 Take folder
One recording = one folder, `takes/<name>/`:
```
takes/calib_right/vive/{vive.csv,stations.csv,vive.json}   from log_vive.py --out takes/calib_right/vive
takes/calib_right/{cube.csv,cube.json}                     from read_cube.py --out takes/calib_right
takes/calib_right/sync.json                                from sync.py
takes/calib_right/note.txt                                 optional: who, which hand, what went wrong
```
`<take>` in every command means this folder. A take without camera has only `vive/`. The camera session stays where it is; `cube.json` holds its path and SHA-256. Results of calibrations go to `calib/`, reports to `out/`.

### 4.1 `rig.json`
```
{"design":"V11","frames_file":"design/frames_V11.json","vive_cad_file":"design/frames_vive.json",
 "dictionary":"DICT_4X4_50",
 "right":{"tracker_serial":null,"markers":{"20":{"face":"cube_left","side_mm":38.0,"measured":false}, ...}},
 "left":{...},
 "head":{"tracker_serial":null,"camera_serial":null},
 "reference":{"tracker_serial":null},
 "ignore_ids":[0,1]}
```
`null` = not known yet. A script that needs the value stops (`rig_field`) and names the field. `measured` is `"caliper"`, `"bars"` or `false`. `"bars"` = size from the two printed bars of the same sheet (guide, step 2), only for stickers cut from that sheet; it is enough for `DISTANCE_CONFIRMED`, because both ruler tests must pass as well. The report names which one it was. Reports carry a red line as long as a used marker has `measured: false`.

### 4.2 Vive log, folder with `vive.csv`, `stations.csv`, `vive.json`
- `vive.csv`, numbers only, one row per **tracker** and poll, also when not valid: `poll, t_pc_ns, call_us, dev, connected, valid, result, activity, m00..m23` (12 numbers, rows of the 3×4 matrix, raw universe, y up, as delivered), `vx,vy,vz,wx,wy,wz`. `t_pc_ns` = middle of the call. `dev` = index into the device list in `vive.json`.
- `stations.csv`: the same columns for the base stations, once a second.
- `vive.json`: wall-clock start, clock name, smallest clock step, SteamVR and openvr version, poll rate asked and reached, prediction 0, device list (dev, serial, class, model, role), universe ID (`Prop_CurrentUniverseId_Uint64`), zero-pose matrix (`getRawZeroPoseToStandingAbsoluteTrackingPose`, for information), chaperone state once a second with changes, longest pause between polls, how it ended (`ctrl_c`, `seconds`, `steamvr_quit`).

### 4.3 `cube.csv` and `cube.json`
One row per picture and hand: `video_frame, t_us, hand, status, ids, n_markers, n_eyes, rms_px, x,y,z,qx,qy,qz,qw` (`T_C_Q`, C = cam0, metres), `sigma_mm, sigma_deg, alt_ratio`.
`status`: `ok`; `one_marker` (pose given, one marker only); `ambiguous` (one marker, second solution nearly as good, no pose); `high_error` (pose given, never used for calibration or sync); `duplicate_id`; `none`; `no_time` (outside the main stretch or no valid time).
`cube.json`: inputs with SHA-256, `EgoSession.summary()`, epipolar miss, eye order result, layout source, counts per status, and with `--board` the pose of the board `T_C_Board` at the start and at the end.

### 4.4 `sync.json`
`t_pc_us = a_us + b * (t_ego_us - t0_ego_us)`; bursts (start, end, offset, match value); `middle_error_ms`; `passed` true, false or **null** (no middle burst); drift in ppm; coarse match and distance to the second peak; stage, hands used; inputs with SHA-256.

### 4.5 `calib/stand.json`, `calib/head.json`, one file per stage
- `stand.json`: `T_W_C` (one for both hands), for each hand `T_G_Q`; `world` (universe ID, station poses), `board` (`T_C_Board`); per value: uncertainty from leaving poses out, distance to CAD, number of poses, spread of the turns; `differences` if both hands were also solved alone; `test` results; inputs with SHA-256, date.
- `head.json`: `T_H_C`, the `stand.json` it is based on (SHA-256; `T_G_Q` comes from there), the rest as above.

### 4.6 `poses.csv`
`video_frame, t_us, t_pc_us, hand, segment` (`home`, `burst`, `task`, `outside`): `burst` = the three bursts ± 0.3 s; `home` as in 5.6; `task` = between start and end burst, without the middle burst; `outside` = the rest, never counted, `source` (`cube`, `vive`, `none`), `source_changed`, `x,y,z,qx,qy,qz,qw` (`T_W_B`), `cube_status, n_markers, rms_px, vive_valid`, both poses (`cube_x..`, `vive_x..`), `diff_base_mm, diff_tip_mm, diff_deg, speed_mm_s, turn_deg_s, distance_m`.

## 5. Scripts

### 5.1 `make_prints.py`
- `prints/charuco_A3.pdf`: 8 × 6 squares of 45 mm, markers 33 mm. `prints/charuco_A4.pdf`: 8 × 6 squares of 30 mm, markers 22 mm, for use up to 0.7 m. DICT_5X5_100, IDs 0 to 23, 35 inner corners. Bars: 200 mm in x **and** y on A3, 150 mm in x and 200 mm in y on A4. The A4 board exists already: page 2 of `prints/PRINT_A4_glossy.pdf`, made and read back by `prints/make_a4_glossy.py`; page 1 has the ten cube markers. `make_prints.py` reuses that file's drawing functions, it does not draw the board a second way. Vector drawing. `setLegacyPattern(False)`.
- Page 1 of `prints/PRINT_A4_glossy.pdf` is the sticker sheet; it is read back too.
- Reads every PDF back at 300 dpi: IDs, each once, sizes (limit 0.1 mm). Writes `MARKERS.md` from the frames file and the read-back, never from a typed list; the text of section 2 for the other IDs.

### 5.2 `calib_camera.py --board A3|A4 --square-mm --marker-mm --fit <session> --test <session> --out`

**Corners of the board, everywhere (5.2 and `--board` in 5.3):** `CharucoDetector` of OpenCV 4.12 gives corners that are +0.49 px off in x and y, measured on drawn boards; `cv2.cornerSubPix` afterwards brings it to 0.00 px (`checks/charuco_half_pixel.txt`). So all scripts take board corners only from `vb/board.py` `find_board_corners()`, which always refines.
- `--board lab` also needs `--squares-x --squares-y --dictionary --legacy yes|no`. Measured square and marker size have no default.
- Takes sharp, still pictures spread over the image (moved less than 0.5 px since the picture before), at most 60. **All four corner cells filled in each eye, and at least 10 of 12 cells (4 × 3) overall**, else stop `coverage` with a small map. Filled = 20 or more board corners from 3 or more pictures. The same rule for the second half of the test clip.
- Fits each eye with 5 numbers (as the factory) and with the 8-number model (`CALIB_RATIONAL_MODEL`), then `stereoCalibrate` with fixed lenses.
- Error on a test picture = corner error, both eyes together, after solving only the board pose. The first half of the test clip chooses between 5 and 8 numbers (8 only if better by more than 5 %). **The second half gives the reported numbers**, also for the factory file.
- Passes: RMS over all corners below 0.5 px, and the mean error vector in each of the 12 cells shorter than 0.3 px.
- Length check, not circular: `--check-mm` = the distance between the outermost corners along x (6 squares) measured with a **steel ruler**, not derived from `--square-mm`. Triangulated length within 0.5 %. Otherwise stop `scale`: measure the board again. Baseline against the factory file: red line above 0.5 mm, stop `scale` above 1.5 mm.
- **Second calibration:** the chosen model is fitted to the test recording alone as well. In each eye the focal lengths must agree within 0.3 % and the centre within 2 px, else stop `lens_unstable`. At least 50 pictures **from 50 different board places** in each fit (one picture for each place; a new place = the board corners moved by 30 px on average or the board turned by 5° [proposal]), else stop `coverage`. Several pictures of one place repeat the same error: with 50 pictures from only 12 places 80 % of good calibrations would be refused. One repeat is allowed. The board error cannot see a centre that is wrong in both eyes (`checks/board_test_blind_spots.txt`). The standard deviations from `calibrateCameraExtended` are reported. This second fit is used for nothing else.
- Writes `calib/head_camera_<serial>.json`; `source` = `own5` or `own8`.

### 5.3 `read_cube.py --session --rig --stereo --layout <calib/cube_*.json>…|cad --out [--eyes both|left] [--board A3|A4 --square-mm --marker-mm] [--overlay N]`
- Runs `check_stereo` first. Finds markers in both eyes, only IDs in `rig.json`.
- Same ID twice in one eye, centres 1.5 sides or more apart: `duplicate_id` for that hand and picture. In more than 5 pictures: stop `duplicate_id`, names the ID.
- Poses as in 3.6. One marker in both eyes: both solutions kept to the end; `ambiguous` if the worse error is less than 2 × the better. One marker in one eye only: always `ambiguous` (the 2 × rule let 13 wrong answers of 142 through).
- `high_error` above 1.0 px.
- After the run `check_eye_order`.
- `--board`: pose of the board taped to the table, mean over the first and the last 30 good pictures of the main stretch, using only board corners seen at both ends (a hand may cover some). Needed for every take of the stand stage.
- `--overlay N`: N pictures with the drawn cube edges, for the eye.
- `--find-only`: only markers and IDs, no poses, no calibration needed: which IDs in how many pictures, in which eye, unknown IDs, double IDs. For the first cube video, before our own calibration exists.
- A stop after the run (`duplicate_id`, `distance_mismatch`, `eyes_swapped`) leaves no `cube.csv` behind; the numbers go into `cube_failed.json`.

### 5.4 `cube_layout.py --session <own recording for this> --rig --stereo --hand --out`
- Real place of every sticker: joint fit of all marker poses and cube poses to the corners in both eyes, pictures with two or more markers, 20 or more for each pair used, from different directions.
- Only markers that are linked to each other through shared pictures, in one group (the largest). Others keep the CAD place, `measured: false`. The free choice of frame: best fit of all measured corners to their CAD places.
- Runs `check_stereo` first and writes the `check_distance` value.
- Shift above 3 mm or 3°: stop `sticker`, wrong face or size.
- Writes `calib/cube_<hand>.json` with the SHA-256 of the recording. That recording may not be used as a test.

### 5.5 `log_vive.py --out [--rig] [--list] [--seconds] [--fake <file>]`
- **One file, Python standard library and `openvr` only**, so it can be copied alone to the Vive PC (Linux or Windows). Own small progress line.
- 250 polls/s with prediction 0 s, all trackers, clock as in section 1. Smallest clock step above 100 µs: stop `clock`. Fewer than 200 polls/s reached in the first 2 s: stop `polls`.
- Live line: each role or serial, valid % over the last second, polls/s, elapsed, "stations moved" if the chaperone state is 101.
- Writes at least once a second. Ctrl-C closes cleanly. On `VREvent_Quit`: `acknowledgeQuit_Exiting`, close the files, say so.
- `--list`: serial, class, model, valid or not, and which field of `rig.json` to fill.
- `--fake`: replays a file instead of OpenVR, for the tests.
- If no station is listed but a tracker has a valid pose, it records and warns: whether SteamVR lists the stations without a headset is not known. `same_world` then cannot compare the stations; the report carries the red line "stations not checked".

### 5.6 `check_still.py`
- `--still <log>`: 1 s medians. Limits in section 7, for position **and** angle.
- `--ruler <log> --cube <cube.csv> --marks 0,100,200,300 --direction across|away`: the run of 12 neighbouring still stretches of 1 s or more whose steps follow the marks (0, 100, 200, 300, three times), each step within 5 mm in the Vive log. The run of the cube is searched **in its own list in the same way**, each step within 10 % of its length (a cube list often has fewer still stretches, because the logger starts before the camera; 10 % keeps a wrong marker size inside, so that it ends as "slope fails"). No such run, or more than one, in either list: stop `ruler_count`. Stretches before and after (home) do no harm. Slope against the ruler for Vive and cube, each on its own clock, no sync needed. `away`: angle between the movement and the camera's z axis above 25°: stop `ruler_direction`; `across`: below 65°: the same stop.
- `--refit <log> --control <log>`: exactly 6 still stretches of 3 s or more within 20 mm of the first = five changes, else stop `refit_count`. Shift = `inv(T_W_G before) · T_W_G after` of neighbours, largest of the five. Control: one still log of 60 s, six means of 5 s, 10 s apart, same calculation.
- `--placements <log>`: ten placements in "home" = still stretches of 3 s or more **within 20 mm of the median position of all of them**; not exactly ten: stop `placement_count`. The gripper may lie elsewhere before and after. Writes `calib/home.json`: limit = 3 × RMS scatter, at least 1 mm and 0.3°, at most 3 mm and 1°. Until then 1.5 mm and 0.5°.
- `--home <take>`: **home** = the still stretch of 3 s or more within the 8 s before the start burst, and the one within the 8 s after the end burst; one missing: stop `home_missing`. Still here always means the gripper's speed in the Vive world. Vive in both stages; cube only on the stand, because on the head the camera moves. Reported separately.
- `--axes <take>`: six still places with five movements between them: fingertips, back, right, back, up. The 1st, 3rd and 5th are checked, each at least 100 mm long and within 20° of +y, +x, +z in `base_link`, for cube and Vive, each in its own list, else stop `axes`. Still stretches before and after are left out as in the ruler test.
- `--knock <log>`: the stations of one log against each other over time (guide, step 7).
- `--lasers <session on> <session off>`: share of pictures with markers found and mean brightness of the brightest 0.1 % of the pixels, for both.
- `--bar <log>`: pose of the two trackers to each other against its median. Bar of 150 to 300 mm. No pass or fail; written to `calib/bar.json` by speed group and shown in the report as "Vive alone at this speed". Delay between the two from their turning speeds, above 3 ms: stop `tracker_delay`.

### 5.7 `sync.py --take <take> --stage stand|head [--hand right|left] [--bursts t1 t2 t3]`
- Turning speed of `T_C_Q` against `T_W_G` (stand) or `inv(T_W_H) T_W_G` (head). Only `ok` cube poses with two or more markers.
- **Coarse, offset unknown:** turning speed = turn between two times 33 ms apart, on a 100/s grid, the same for both signals. Only shifts with the whole camera stretch inside the Vive log; none: stop `log_short`. Best match over the whole stretch at least 0.80, every other peak more than 0.1 s away at least 0.05 lower; else stop `no_match`. With wrong match and two trackers in the log, try the other one: if it fits, stop `serials_swapped`.
- **Bursts** in the Vive turning speed: 8 or more peaks in a row above 100°/s, 0.15 to 0.40 s apart [proposal]. Peak = local maximum of the 33 ms turning speed that stands out by at least 50°/s (`scipy.signal.find_peaks`, `prominence`). On the head: gripper relative to head. Start = first group, end = last group, middle = the group nearest to half time, between 25 and 75 % of the take. More than three groups: all listed, only these three used. `--bursts t1 t2 t3` sets them by hand and is written into `sync.json`. Fine match of each within ±50 ms of the coarse answer, both speeds over the **same windows** (from picture to picture, up to 70 ms), step 0.2 ms.
- Line through the start and end burst. The middle burst is only a test: `passed` = within 2 ms.
- Stop: match of a burst below 0.9 (`burst`), start or end burst missing or before the main stretch (`burst`), drift above 100 ppm + 3 ms / time between start and end burst (`drift`).
- `started_unix_ms` in the session's `meta.json` and the start time in `vive.json` (both UTC) more than 10 minutes apart: warning "two different takes?". Never used for the match.

### 5.8 `calib_offsets.py --stage stand|head --fit <take>… --test <take>… --expected-fit N… --expected-test M… [--skip <take>:<time>]…`
- A take = cube, vive and sync files. Not `passed`: stop `sync`. Different world between any of them: stop `world_moved`. Same SHA-256 in fit, test, layout or camera calibration: stop `reused`; the check follows the whole chain `head.json`, `stand.json`, `cube_<hand>.json`, `head_camera_<serial>.json`. Stand: a take without `T_C_Board`: stop `board_missing`; board moved more than 1.5 mm or 0.2° between any two of the takes or within one: stop `camera_moved`.
- The same in all takes, else stop `mixed_inputs`: SHA-256 of the stereo file, for each hand in the take the SHA-256 of its layout, and from `rig.json` only the values that are used: design, dictionary, and for each hand in the take tracker serial, marker IDs, faces and `side_mm`; among head takes also the head tracker serial. (The whole file must not be compared: the head serial is filled in later.) Stereo source `factory`, or an own calibration that did not pass: stop `calibration_not_own`. `compare.py` checks the same against `stand.json`.
- **Still poses:** the bursts ± 0.3 s are left out first (two means 0.5 s apart look equal in a twist of 2 per second). Speed = difference of two 0.25 s means, 0.5 s apart, divided by 0.5 s (from sample to sample even a perfect hold would fail). Still = 1 s or longer, gripper relative to camera in Vive, on the stand below 10 mm/s and 2°/s, on the head below 30 mm/s and 5°/s (a worn head was never below 2°/s for 1 s in 4 recordings; set again after the first head recording). Only between the first and the last burst. Neighbouring stretches less than 10 mm and 5° apart are one pose (this joining is used only here, never in `check_still.py`). `--expected-fit` and `--expected-test` take one number per take, in the same order as the takes. More poses in a recording than its own number: stop `pose_count`, with the time of each. `--skip` leaves out a stretch that was not a pose; it is printed in the report. In a test take it works only while there are more stretches than `--expected-test`, so a bad pose cannot be removed. Vive is first interpolated to the picture times, then both are averaged over the same pictures. Averages of the cube pose (`ok`, two or more markers, at least 15 pictures) and of the Vive pose. On the head `inv(T_W_H)·T_W_G` is averaged sample by sample.
- At least 20 poses to fit (with 15, a quarter of the good sets with 2 stations fails the uncertainty limit). Stand only, each hand on its own: rotation vectors relative to the mean, mean removed, singular values / √N. **Second value below 10°: stop `turning`**, with the axis that is missing. The third is printed. On the head `T_G_Q` is known, so turning is not needed; it is also solved freely there and the difference printed, red line above 3 mm or 1° (tracker moved on its bracket).
- First answer: `calibrateRobotWorldHandEye` (SHAH) as in the table of `PLAN.md` step 4. Then all poses together, stand: unknown `T_W_C` and `T_G_Q` per hand; head: only `T_H_C`, with `T_G_Q` from `stand.json`. Position difference at the cube / 1 mm and turn difference / 0.4°, soft-L1. Both hands: `T_W_C` is also solved for each hand alone; more than 3 mm apart at 0.5 m in front of the camera: red line. First and final answer more than 20 mm or 5° apart: stop `no_agreement` (gross check only).
- Uncertainty of `T_G_Q` (head: `T_H_C`) by leaving out one pose at a time; above the limit: stop `uncertain`.
- Against CAD: each of x, y, z of `T_G_Q` within 3 mm and the full rotation `inv(R_CAD)·R` within 5°; else stop `cad`. Within 10° of a 90° or 180° turn: "tracker axes turned". This does **not** find a wrong marker size.
- **Test poses:** fewer than 90 % of `--expected-test` usable: failed; lost ones are listed. Limits in section 7, at `base_link`.

### 5.9 `compare.py --calib --take … --out`
- Refuses: `mixed_inputs`, `calibration_not_own` (as in 5.8), sync not `passed`, `world_moved`, reused recordings (whole chain as in 5.8), stand stage without the board (`board_missing`) or with the board moved more than 1.5 mm or 0.2° since the calibration or within the take (`camera_moved`), home moved more than the limit (`home_moved`).
- Vive at the picture times by interpolation, neighbours at most 12 ms apart and both valid. The cube is never interpolated.
- `T_W_B` from the cube: `T_W_C · T_C_Q · T_Q_B`, on the head `T_W_H · T_H_C · T_C_Q · T_Q_B`. From Vive: `T_W_G · T_G_Q · T_Q_B`. `diff_base` at `base_link`, `diff_tip` at the finger pads (67.5 mm in front, 18 mm below).
- `source`: cube if `ok` with two or more markers, else Vive if valid, else `none`. Or forced. No smoothing; every switch marked. A jump at a switch above the 90 % value of the calibration test is counted and shown.
- `speed_mm_s` from Vive at `base_link` over 100 ms around the picture; on the head relative to the camera. No Vive: `unknown`.
- **Statistics on `task` only** (home and twists are easy and were used for the clock). One HTML file, no internet:
  1. Main number: share of **all** pictures with a valid Vive pose in which the cube pose exists **and** differs by less than 2, 5 and 10 mm at the base. `ok` and `one_marker` count as a cube pose; `high_error`, `ambiguous`, `duplicate_id`, `none` and `no_time` are misses. The same poses are used for all other numbers. Next to each share: what a faultless set-up reaches in the simulation (`tests/expected_shares.json`).
  2. Typical, 90 %, 95 %, worst difference: base, tip, angle.
  3. By speed (0-50, 50-250, 250-1000, above 1000 mm/s), distance (0.1 m steps) and markers seen: number of pictures, share with cube, with Vive, with both, count of each status, the differences. `high_error` pictures separately.
  4. Longest gap of each system.
  5. For each take, then median and range over takes. Pictures of one take are not independent, so no error bars from their number. Number of people and takes on top. **Every take in the folder is listed:** used, refused with its code, or left out by hand with the reason.
  6. Remaining delay between the systems in `task`: Σ(v·d) / Σ(v·v), v = Vive velocity, d = cube position minus Vive position, mean removed; per take and speed group, and per 30 s of the take. The sign is checked with a planted delay. Shown, never corrected. Red line above 3 ms **and** above 3 times its own scatter between pieces of 10 s. (Sliding the two speeds over each other gave 58 % false alarms at 15 mm/s; this gave none and found a planted 5 ms.)
  7. Middle-burst error × speed in mm, for each speed group.
- **Fixed sentences in every report:**
  - Hidden from this comparison: (a) how the cube sits on the gripper (`T_Q_B` is CAD); (b) constant camera errors: marker size, focal length, picture centre, which end up in `T_W_C` or `T_H_C`; (c) Vive errors that are the same in all poses. It measures how well the two agree, not the absolute accuracy.
  - The clocks were matched by motion. A constant delay between the systems is removed by this and is unknown. These numbers do not describe real-time use.
  - Moving: disagreement of two systems, not the error of the cube.
  - The cube was read by `read_cube.py`, not by the production pipeline.
  - Stage and number of stations. A station counts if at most 2 of the `stations.csv` rows of the take are not valid, or at most 1 %, whichever allows more (one row per second: a single bad row in 60 s is already more than 1 %). On the head fewer than 4 means report only. On the stand fewer than 2 means report only, with a red line.

### 5.10 `make_urdf.py`
- `out/umi_v11_right_vive.urdf`, `_left_`: the V11 URDF plus `vive_mount` (`design/bracket/Vive_Mount_*_in_place.stl`, mm, base axes, scale 0.001) and `vive_tracker` (75 g). The left file uses the left bracket and left saddle. `out/umi_head.urdf`: `head_tracker`, `head_camera_left` (= cam0), `head_camera_right`, `head_imu` (from `T_cam_imu`, comment: lever arm is a board constant, uncertain by 12 to 20 mm). Without `head.json` it is not written.
- `T_B_G` = `T_B_Q · inv(T_G_Q)`, measured, or CAD with the comment "CAD, not measured".
- Reads the file back, multiplies the joints and compares (0.01 mm, 0.001°); loads it in MuJoCo.

### 5.11 `process_take.py --take <take> --session <session> --stage stand|head [--no-sync]`
For the person at the rig: one command for each recording. Calls `read_cube.py` and then `sync.py` with the files in `rig.json` and `calib/` (`head_camera_<serial>.json`, `cube_<hand>.json` if there, else CAD places), `--board` for the stand stage with the measured sizes kept in `calib/board.json` (written by `calib_camera.py`: board name, square, marker, squares in x and y, dictionary, legacy). It has **no own calculation** and prints the two commands it runs. It stops at the first stop. `--no-sync` for takes without twists (`layout`, `ruler_*`, `axes`).

## 6. Stop codes and the planted faults that must cause them

`tests/fake.py` makes takes with known truth in exactly the same files as a real one. **It imports nothing from `vb/`:** poses with scipy, pictures with cv2 and numpy. Two outputs: `poses` writes `cube.csv` directly (0.2 px equivalent, seconds) **together with a real timing file that goes through `EgoSession`**, so faults in the times cannot be skipped, and `video` writes a session folder (version 2 calibration, HEVC, timing file). Normal settings: clock offset 5000 s, drift 50 ppm, Vive 250/s with two errors on every axis: the still error of the study (0.435 mm and 0.460°, or 0.171 mm and 0.220°), which **stays the same while the gripper is still and changes smoothly over 1 s while it moves**, plus shaking of 0.05 mm and 0.06° at each sample [proposal; replaced by the value measured in `still_1`]. As random noise at each sample alone, averaging would remove it, and 42 % of good takes would fail the clock test. `T_G_Q` = CAD + up to 2 mm and 1.5°, stickers off by up to 0.5 mm and 0.7° in the face plane, motion blur from 4 sub-exposures, blur of 0.6 to 1.5 px, picture noise, gamma 2.2 and clipped white (switchable), stage `stand` or `head`, both hands or one.

**Still error of the Vive in made-up takes:** a new one after every movement to another place. The same place (home at the start and end, the ten placements, the refit) keeps its own error and gets only a quarter of a new one on top. The quarter is an assumption [I]: the study gives the error over many places, not the repeatability at one place. The first real `placements` recording shows the true value.

| Planted fault | Script | Stop code or result |
|---|---|---|
| Only `.srx` files | ego | `encrypted` |
| 5.7 s of flag-3 rows, then a hole of 3.2 s, start burst inside | sync | `burst` |
| Hole in the middle, times one picture off afterwards | sync | `burst` (a needed burst is outside the main stretch) |
| Double timing row | ego | new stretch |
| Fewer pictures than rows | ego | `count` |
| Damaged calibration file | rig | `crc` |
| Stereo pair turned by 0.5° **up** against its file | read_cube | `calibration_misfit` |
| Right lens turned by +0.1° **and** by −0.1° sideways against its file (drawn video, blur 0.8 to 1.0 px) | read_cube | `distance_mismatch` both times |
| Over-exposed white, gamma 2.2, no other fault (drawn video, blur 0.8 to 1.0 px) | read_cube | no stop, cube median within 2 mm |
| Halves exchanged | read_cube | `eyes_swapped` or `calibration_misfit` |
| Same ID on both cubes | read_cube | `duplicate_id` |
| Sticker on the wrong face | cube_layout | `sticker` |
| Marker 40 mm instead of 38 | read_cube; check_still `--ruler` | `distance_mismatch`; slope fails |
| Focal length 1 % off | check_still `--ruler … away` | slope fails |
| Board never in one corner, in the fit clip or in the second half of the test clip; 60 pictures from only 12 places | calib_camera | `coverage` |
| Square size typed 1 % wrong | calib_camera | `scale` |
| Tracker frame turned by 90° | calib_offsets | `cad` |
| Serials exchanged | sync | `serials_swapped` |
| Calibration poses turned about one axis only | calib_offsets | `turning` |
| Take read with another stereo file, or with CAD places instead of the layout | calib_offsets, compare | `mixed_inputs` |
| Factory file used for a take | calib_offsets, compare | `calibration_not_own` |
| Stereo file of another camera | ego | `serial` |
| Same recording for fit and test | calib_offsets, compare | `reused` |
| Vive log starts 15 s late | sync | `log_short` or `no_match` |
| Vive log of another take | sync | `no_match` |
| Three equal bursts, still poses | sync | right offset, or `no_match`; never a wrong offset |
| Middle burst missing | sync, compare | `passed` null; compare: `sync` |
| Vive delay jumps by 10 ms before the middle | sync | `passed` false, and `a_us`, `b` = the line through start and end burst within 0.1 ms |
| Constant Vive delay of 15 ms | compare | **not found**; the fixed sentence is in the report |
| Delay that grows with speed | compare | red line for the remaining delay |
| Clock steps of 15.6 ms | log_vive | `clock` |
| Polling pause of 200 ms, Vive drop-outs, frozen pose | vive_io | those times not ok, counted |
| Station moved 5 mm between calibration and take | compare | `world_moved` |
| Camera stand moved 5 mm | compare | `camera_moved` |
| Camera stand moved between two calibration takes | calib_offsets | `camera_moved` |
| Stand take without the board | calib_offsets | `board_missing` |
| Lens centre 10 px wrong in the test clip only | calib_camera | `lens_unstable` |
| Ruler at 45° to the viewing axis | check_still | `ruler_direction` |
| One hold broken in two; one hold too many | calib_offsets | one pose; `pose_count` |
| Pushes in the wrong order | check_still | `axes` |
| Drift of 150 ppm in a take of 5 min | sync | `drift` |
| Home moved by 6 mm at the end; no home at the end | compare | `home_moved`; `home_missing` |
| Cube and Vive poses paired in the wrong order | calib_offsets | `no_agreement`, `uncertain` or `cad`; `no_agreement` also in a direct test of the function with two different answers |
| Replay with 150 polls/s | log_vive | `polls` |
| A step of the demo fails | demo | `demo_step` |
| No `openvr`, SteamVR not running, no tracker, damaged replay file, folder that cannot be made | log_vive | `openvr_missing`, `no_steamvr`, `no_tracker`, `fake_file`, `out_dir` |
| No station listed: no tracker valid; at least one tracker valid | log_vive | `no_station`; warning only, `stations_listed` false in `vive.json` |
| Serial `null` in `rig.json` | log_vive, calib_offsets | `rig_field` |
| Head log without the head tracker | sync | `role_missing` |
| Video of another size | ego | `size` |
| 20 poses with 4 × the noise of 2 stations | calib_offsets | `uncertain` |
| Unknown calibration version | rig | `version` |
| Two trackers on the bar 10 ms apart | check_still | `tracker_delay` |
| One ruler stop missing; 5 refit stretches; 9 placements | check_still | `ruler_count`; `refit_count`; `placement_count` |
| Good refit, good placements (the gripper lies elsewhere for 4 s at the start and at the end), good axes take | check_still | must pass |
| Good ruler take with home before and after, and 3 s still before the camera starts | check_still | must pass |
| Output exists already, no `--force` | all | `exists` |
| Unmeasured markers | compare | red line |
| `DISTANCE_CONFIRMED` still False, lens turned by 0.1° sideways | read_cube, calib_offsets, compare | no stop; red line `distance_unconfirmed` with the value in every report |
| Station pushed by 20 mm in the middle of a log | vive_io | `world_moved` |
| Universe ID and stations missing in all logs; missing in one log only | calib_offsets, compare | red lines, no stop; `world_moved` |
| Reference tracker shifts by 5 mm in the middle of a stand take | compare | red line with the time, no stop |
| Head take in another Vive world than `stand.json` | calib_offsets, compare | must pass |
| Head tracker serial filled in after the stand calibration | calib_offsets, compare | must pass, not `mixed_inputs` |

## 7. Limits (`vb/limits.py`)

| Limit | Value | Where it comes from |
|---|---|---|
| Still tracker, 10 min, 1 s medians | 1 mm and 0.2° from the overall median; halves differ less than 0.5 mm and 0.1°; no step above 0.5 mm or 0.1°; valid 99.9 % | proposal, confirm on the first recording |
| Home, start against end | 1.5 mm and 0.5°, or `calib/home.json` | proposal; 3 × scatter of 10 placements |
| Ruler slope | 0.5 % | simulated, both eyes: no fault never fails; focal length 1 % off fails 100 % away from the camera, 0 % across; marker 2 % larger 99 % across and 89 % away; **marker 1 % larger is not found** |
| Distance, both eyes against marker size, absolute, 50 pictures or more | red line 0.5 %, stop 1.0 % | proposal, confirm on the first V11 recording. Simulated: no fault within 0.10 % (random noise only); lens 0.05° sideways 0.7 %, 0.1° 1.4 %; marker 1 % larger 0.65 %, 40 instead of 38 mm above 3 % |
| Refit | 1 mm and 0.5°; control 0.5 mm and 0.25° | proposal |
| Epipolar miss | 1.0 px | proposal; good camera 0.5 px, bad ones above 2 px |
| Board, second half of the test clip | 0.5 px; 0.3 px mean per cell; length 0.5 %; baseline red line 0.5 mm, stop 1.5 mm | proposal; factory baselines run from 59.6 to 61.0 mm |
| Coarse match, distance to second peak | 0.80, 0.05 | simulated, 1000 takes, no wrong offset accepted |
| Burst: peaks | 8 above 100°/s, standing out by 50°/s, 0.15 to 0.40 s apart, middle at 25 to 75 % | proposal; five twists at 2/s give 10 peaks 0.25 s apart |
| Burst match, drift | 0.90, 100 ppm + 3 ms / length | proposal; measured drift between two cameras 50 ppm |
| Middle burst | 2 ms | simulated: worst without fault 1.4 ms in 30 takes (`checks/sim_sync.txt`), 2.1 ms in 200 (`checks/reviewers/timing/r2_noise.txt`) |
| Second turning value | 10° | simulated: 15 to 22 when done as planned; about 3 or less with one axis (`checks/sim_calibration.txt`) |
| Uncertainty of `T_G_Q` (stand), `T_H_C` (head) | 1.5 mm and 0.4°, 2.5 mm and 0.4° | simulated: 20 good poses never fail; `T_H_C` 0.6 to 2.2 mm (`checks/reviewers/calibration/r3.txt`) |
| **Stand, test poses, at `base_link`** | median 2 mm and 1° (agreed by the user, 30 Dec); 9 of 10 below 4 mm and 2°; none above 10 mm | a set-up without fault passes 100 % (2 and 4 stations, 200 simulated each) |
| **Head, 4 stations** | median 4 mm and 1°; 9 of 10 below 7 mm and 2° | passes 98 % |
| **Head, 2 stations** | no pass or fail, report only | median 5.8 mm even without any fault |
| Vive neighbours for interpolation | 12 ms | at 30 ms a twist is wrong by up to 0.54° |
| Bar test, delay between the trackers | 3 ms | proposal. The pose itself has no limit: the still error alone gives 0.5° (4 stations) or 1.0° (2) |
| Second lens calibration | 0.3 % focal length, 2 px centre | simulated, two good fits: 50 places 2 % stopped with 0.2 px corner noise, 11 % with 0.35 px (`checks/reviewers/camera/r4d.txt`); that is why one repeat is allowed |
| Still pose | stand 10 mm/s and 2°/s, head 30 mm/s and 5°/s, over 0.5 s; 1 s, 15 pictures; two holds are one below 10 mm and 5° | proposal; the head values after the first recording |
| Poses to fit; usable test poses | 20; 90 % of `--expected-test` | simulated; proposal |
| First against final answer | 20 mm, 5° | gross check |
| Against CAD | 3 mm per axis, 5° | proposal |
| Right against left `T_W_C` | 3 mm at 0.5 m, red line | simulated: 2.3 mm at most without fault (`checks/reviewers/calibration/r3.txt`) |
| Sticker against CAD | 3 mm, 3° | proposal |
| Station moved; board moved; reference tracker moved (red line) | 2 mm and 0.2°; 1.5 mm and 0.2°; 1.5 mm and 0.3° | proposal |
| Vive log | call 2000 µs, frozen 50 ms, clock step 100 µs, 200 polls/s | proposal |
| Picture times | step within 0.3 picture periods, eyes within 200 µs | measured: 14 to 27 µs normally |
| Cube pose | `high_error` 1.0 px; one marker: second answer 2 × worse; same ID 1.5 sides apart | proposal; 2 × rule simulated |
| Eye order; coverage | 60 ± 10 mm; 4 corners and 10 of 12 cells | proposal |
| Ruler directions; pushes | 25° and 65°; 20° | simulated: at 30° 97 % of lens faults are found, at 45° 47 % (`checks/reviewers/calibration/r2.txt`) |
| Counts | distance check 50 pictures; feature check 200 matches; double ID 5 pictures; after a gap 10 pictures; sticker pairs 20 pictures; home 3 s within 8 s | proposal |
| Remaining delay in the task | 3 ms and 3 × its scatter, red line | simulated: no false alarm at 15 mm/s (`checks/reviewers/timing/r2_delay.txt`) |

Which stored output belongs to which number: `checks/README.md`. "9 of 10 below" = `np.percentile(x, 90)`. "None above 10 mm" holds on the stand and on the head.

## 8. Tests (`tests/`, pytest)

Fast tests: each file about 1 minute, all together with `-n 4`; the planted faults share one good take. Tests with a video are marked `video`, clips of 12 s, each under 90 s. `tests/run_full_video.py` runs one whole chain with video once, with a progress bar, outside pytest.

1. **Conventions, against something that is not our own code:** ID, corner order and "top edge" of each face by drawing with `cv2.aruco.generateImageMarker`; quaternions against scipy; z-up by hand-written vectors; `T_Q_G` against `tracker_in_base` and `cube`.
2. **Real data on this disk** (skipped with a message if missing): both sessions of `exposure problem/`: version 1 calibration, CRC, times, stretches, double row, `first_half_is_left` on recording "head 25 Sep A"; recording "1 Dec" timing: 164 pictures without a time; the epipolar miss of recording "head 25 Sep A" leads to `calibration_misfit`; the five pictures in `UMI/field_checks/cube_marker_check_20261217/five_frames/*_raw.png`: IDs as listed in the test, and all five show a repeated ID. **recording "old cubes 15 Dec"** (old cubes, IDs 0 to 5, 38 mm not measured): IDs 0 to 5 are found in both eyes, and its factory file leads to `calibration_misfit`.
3. **Whole chain on made-up poses,** stand and head: offsets back within 1.5 mm and 0.6° (stand), clock within 2 ms, test poses pass the limits.
4. **Made-up video,** 12 s: cube pose against the truth at 0.3 to 0.65 m: median below 1 mm and 0.4° with blur 0.8 px, below 2.5 mm and 0.9° with blur 1.5 px (a correct program reached 0.3 mm, 0.21° and 1.3 mm, 0.61° in `checks/reviewers/calibration/r9.txt`); times equal to the truth within 50 µs. Drawn single markers, **all ten IDs**, other random seeds than those that set the constant, 300 to 650 mm, blur 0.6 to 1.5 px, normal, clipped and gamma 2.2, every ID corrected in at least 90 % of the pictures up to 40° tilt: size error after the edge correction within ±0.5 % in every case, at blur 1.5 px and 650 mm within ±0.8 %, and ±0.3 % in the median.
5. **Every row of section 6.** The right code, and no result file.
6. **Coarse search:** the ten kinds of take in `checks/sim_sync.py`. Never a wrong offset without a stop.
7. **Break the code on purpose,** one at a time, by monkeypatching; at least one test of 1 to 6 must fail each time: exposure/2 left out, times shifted by one picture, `T_G_Q` inverted, quaternion w first, eyes exchanged, z-up with the wrong sign, corner order turned by 90°, middle burst used in the fit.
8. **No help from the reference:** `read_cube.py` gives the same bytes with and without a Vive folder next to it, and neither it nor `cube_layout.py` imports `vb.vive_io`.
9. URDF read-back and MuJoCo.
10. **Report numbers against a hand-made `poses.csv`:** 100 task pictures with valid Vive: 40 differ by 1 mm, 20 by 4 mm, 10 by 8 mm, 10 by 50 mm, 20 have no cube pose; plus 50 home pictures at 0 mm and 10 task pictures without Vive. Must give 40 %, 60 % and 70 %, typical 2.5 mm, worst 50 mm, 110 task pictures.
11. **Segments:** a take where the cube is 50 mm off only during the 20 s wait gives the same report numbers as without.

## 9. Not in this version, and not proven

- Head bracket (needs photos), live view, wrist cameras, the production cube reader `aruco_cap.py` (not on this laptop).
- **No recording of a V11 cube in both eyes was found on this disk**, only one of the older cubes (recording "old cubes 15 Dec", `checks/real_cube_recording.txt`). It proves finding markers, not the pose: `read_cube.py` stays unproven on V11 until the user records one minute (guide, step 11, `layout_right`).
- `log_vive.py` against a real SteamVR: only on the Vive PC.
