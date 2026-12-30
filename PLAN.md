# Plan: check the marker-cube tracking with Vive trackers

30 Dec 2026, version 5. The user approved version 1. Four rounds of review then found mistakes in it; section 0 lists what changed. Nothing is measured on the real rig yet.

How to set up and record, step by step: `GUIDE.html`. How the software must behave: `SPEC.md`. Scores and criticism: `REVIEW.md`.

Tags: **[L]** our own files or recordings, **[S]** public source, **[C]** calculated or simulated, **[I]** my reasoning, not tested, **[U]** unknown.

## 0. What changed since version 1

| Version 1 said | Now | Why |
|---|---|---|
| Vive when still: 0.43 mm in total | 0.44 mm **on each axis** | the study gives errors per axis [S1]. All expected differences are larger now |
| Head test with 2 stations passes at 5 mm | no pass or fail, only a report | even a faultless set-up gives 5.8 mm [C] |
| Start twisting after 5 s | **wait 20 s first** | in 6 of the 7 recordings with wrist cameras the first pictures have no usable time [L] |
| nothing about gaps | a take with a gap between the twists is thrown away | after a gap the picture times were wrong by 35 and 70 ms [L] |
| Factory calibration is a good start | **our own calibration is required** | it missed by more than 2 px on 5 of 6 cameras [L] |
| 118 ± 3 mm finds a wrong marker size | it does not. The caliper and a new distance check do | a 5 % wrong marker changes this length by only 1.4 mm [C] |
| Ruler: within 1 mm per 100 mm | within 0.5 %, across **and** away from the camera | the old limit let exactly the dangerous error through |
| nothing about a lens pair that has turned a little | distance from both eyes against distance from the marker size, checked in every take | 0.1° sideways makes the cube wrong by 3.8 mm; the board error does not see it, the ruler only once a day [C] |
| nothing about how sharp edges look | the software corrects every marker for blur and brightness | on five real head pictures the markers looked about 3 % too small [L]. With one eye that is 15 mm at 0.5 m [C] |
| Middle twists within 3 ms | 2 ms, and a failed test stops the take | a 6 ms fault shows as only 3.6 ms in this test, so many would have passed |
| Pass on the typical value only | also 9 of 10 poses, and the worst | otherwise 9 of 20 poses may be badly wrong |
| Room set-up in SteamVR | not needed: we use Vive's raw world | re-running it would move the world |

## 1. Goal

Get the gripper's position and direction from two independent systems, the **marker cube seen by the head camera** and the **Vive tracker**, in the same axes and on the same clock, and measure how far apart they are.

| # | Your point | How I read it | Step |
|---|---|---|---|
| 1 | Get either camera cube or Vive | One output file. The pose can come from the cube or from Vive, and says which | 6 |
| 2 | Verify relative pose of camera and Vive | Measure the fixed offsets: tracker to cube, and Vive to head camera. Test them on poses not used to find them | 4 |
| 3 | Get to same orientation | Both poses in the gripper's own axes, and both in one world with z up | 4 |
| 4 | Make URDF | Add the tracker, head camera and head tracker, with measured values | 5 |
| 5 | No shake of base station | Fixed mounting, plus a still test that proves it | 1 |
| 6 | Software sync for Vive and ego camera | Match both clocks by motion, at the start and the end of each take | 3 |
| 7 | Calibrate on ArUco board, ego camera only | Head stereo pair on a ChArUco board. Wrist cameras are not touched | 2 |
| 8 | Vive on head camera and on gripper | Three trackers. First without the head tracker, then with it | 7 |

## 2. The main decision: camera on a stand first, then on the head

A tracker on the head also has a small angle error. That angle is stretched over the distance to the cube and grows into millimetres. With the camera on a stand there is no head tracker, and this error is not there.

Vive when still, error on each axis [S1]: 2 stations 0.435 mm and 0.460°, 4 stations 0.171 mm and 0.220°.

What this alone does to our comparison, still poses, 0.3 to 0.65 m from the camera, at the gripper base [C, `checks/sim_calibration.txt`]:

| Set-up | Typical | 9 of 10 poses below |
|---|---|---|
| Stand, 2 stations | 1.3 mm, 0.7° | 2.1 mm, 1.2° |
| Stand, 4 stations | 0.7 mm, 0.4° | 1.1 mm, 0.6° |
| **Head, 2 stations** | **5.8 mm, 1.1°** | **10.2 mm, 1.6°** |
| Head, 4 stations | 2.8 mm, 0.5° | 4.8 mm, 0.8° |

**So:** two stations are enough for the stand test. The head test needs four; with two it only gives a rough picture.

**This is a best case.** The study moved the tracker only ±100 mm and ±30° with the two stations opposite each other. We move about 0.6 m with both in front. Movement, stickers and time errors are not in the table.

## 3. What we already have

**Head camera** [L]
- Stereo pair, 1920 × 1200 per eye, 30 pictures/s, H.265, lenses 60.6 mm apart, about 112° wide. First half of the picture = left eye.
- Every good picture has the start of its exposure on the camera's own clock. The IMU uses the same clock.
- Exposure is 10 ms with the "indoor" profile and 1 ms with "outdoor".
- Recordings are encrypted (`.srx`). The decryption kit is on this laptop.
- A factory calibration is in every recording, but it often does not fit the pictures.

**Marker cube on V11** [L, `V11_FINAL/description/frames_V11.json`]: ArUco DICT_4X4_50, black square 38 mm, **five** markers per cube.

| Face | Right gripper | Left gripper | Top edge of the print points to |
|---|---|---|---|
| back | 21 | 24 | up |
| top | 22 | 25 | fingertips |
| inner side | 20 | 23 | up |
| outer side | 26 | 27 | up |
| under (towards the forearm) | 29 | 30 | backwards, away from the base |

**28 is never used.** All other IDs near the rig are in `SPEC.md` section 2, later in `MARKERS.md`.

**Vive bracket** [C, `VIVE_MOUNT/`]: one per V11 gripper, on the printer. Tracker to cube centre 118.0 mm in the CAD. This is only a starting value.

**Software:** the V11 URDF, and I2RT's tested tracker reader for use without a headset [S2]. The pipeline script that reads the cube (`aruco_cap.py`) is not on this laptop, so I write a small separate reader.

**Missing:** I found no recording of a V11 cube seen by both eyes, only one of the older cubes. One minute of it is the first thing I need (guide, step 11, `layout_right`).

## 4. What is needed

| Item | Stand test | Head test |
|---|---|---|
| Vive Tracker 3.0 | 1 (2 for both hands) | 3 |
| Base Station 2.0 with power supply | 2 | 4 |
| Wall screws or strong clamps for the stations | yes | yes |
| Bracket with M4 × 16 and 1/4"-20 × 1/2" screws | yes | yes |
| Head tracker bracket (to be designed) | no | yes |
| Heavy stand or clamp for the head camera | yes | no |
| Clamp or cradle that holds the gripper at different angles | yes | yes |
| Straight edge, steel ruler of 300 mm or more, caliper | yes | yes |
| ChArUco board, A3 or A4, on a stiff flat plate | yes | yes |
| Heavy table; screwed blocks as "home" for the gripper | yes | yes |
| PC with SteamVR, x86-64, and long USB-C cables | yes | yes |
| Decryption kit and a way to copy the recordings | yes | yes |

**Which PC.** Best: another PC with free disk space and 16 GB of RAM or more [I]. This laptop has 7.1 GB of RAM and 2.4 GB free on the system disk [L], so only if there is no other, with Steam on the second disk; not tested. libsurvive is lighter, but its own README says its accuracy is still being worked out [S3], so it is not our reference.

**Wired or wireless.** On a USB cable a tracker needs no dongle and no pairing [S2]. Wired for the stand test, dongles for the head test.

## 5. Order of work

| | You | Me |
|---|---|---|
| Now, while the bracket prints | guide, steps 2 and 8: 1 minute of cube video, board, marker sizes, stations | scripts, tested on made-up data with known errors |
| Bracket printed | parts B and C | calibrate, check, report |
| Stand test passed | photos and sizes of the head camera | head bracket, URDF, combined output |
| Head bracket printed | part D | final comparison and report |

**Rule:** if a step fails its check, we stop there and fix it.

## 6. The steps

### Step 1. Base stations that do not move (point 5)

- Each station on a wall, a beam or a clamped heavy pole. No light tripod where people walk; the study itself names vibration as a possible error [S1].
- Above head height (HTC: more than 2 m), tilted 25 to 35° down, within 7 m, no bright light, no mirrors. **Each station on its own channel** [S5].
- Two go in the two **front** corners. HTC advises opposite corners [S5]. In our model the body then hides the left tracker: seen by both stations in 28 % of poses, against 94 % with both in front [C]. That model shows visibility, not accuracy.
- With four stations, add the two rear corners.

**Test:** tracker still on a heavy table for 10 minutes; someone walks around in the second half.
**Passes when:** every second stays within 1 mm and 0.2° of the middle value, both halves agree within 0.5 mm and 0.1°, no step above 0.5 mm or 0.1°, pose valid 99.9 % of the time.

The software also compares the stations with each other and stops if one has moved by more than 2 mm or 0.2° since the calibration. Whether SteamVR reports a knocked station at all is not known; the knock test (guide, step 7) shows it. Until then "home" and the board on the table are the protection.

### Step 2. Head camera calibration (point 7)

- Our own calibration is required. It is made on the ChArUco board, at 1920 × 1200, both eyes, with the normal recorder.
- Two recordings: 3 minutes to calibrate, 3 minutes to test, each with at least 60 stops in different places. Board near and far, tilted up to 45°, and in **all four corners** of both pictures.
- Every cube marker is measured with the caliper: **1 % wrong marker size gives 5 mm wrong distance at 0.5 m** if only one eye sees the marker, about 1.6 mm with both [C].

**Passes when (test recording, second half):** error below 0.5 px, no part of the picture off by more than 0.3 px on average, a length on the board measured with a steel ruler comes out within 0.5 %, the two lenses are as far apart as in the factory file within 1.5 mm, and **a second calibration made from the test recording alone gives the same lens**: focal length within 0.3 %, centre within 2 px.

Board markers come from another dictionary (DICT_5X5_100, 0 to 23). A board in DICT_4X4_50 must not contain 20 to 30.

### Step 3. One clock (point 6)

Vive is timed by the PC, the pictures by the camera. Nothing links the two, and they drift apart: 50 millionths between two of our cameras, **30 ms in 10 minutes** [L]. At 0.5 m/s, 1 ms is 0.5 mm.

**In every take**
1. Start the Vive logger first and stop it last, with 5 s to spare on both sides.
2. Start the camera and **wait 20 s**. On rigs with wrist cameras 6 of 7 recordings start with unusable pictures; 20 s was enough in 6 of 7, one needed 72 s [L]. The software checks it. If it refuses a take for this reason, wait 90 s from then on.
3. Home for 5 s.
4. **Five quick twists of the wrist**, about two per second, cube clearly in view.
5. The task. In the middle, five twists again; they are only for testing.
6. Five twists, home for 5 s.

**How it works:** the cube and the tracker sit on the same gripper, so they turn at the same speed. The software slides one speed over the other. This needs no calibration. On the head it uses the gripper's turning relative to the head.

**Passes when:** the middle twists fit within 2 ms. If not, or if there is a gap in the recording between the first and last twist, the take is thrown away.

On made-up data with an unknown offset: 500 of 500 good takes matched correctly, 0 of 500 bad ones accepted. Without a fault the middle test showed at most 1.4 ms in 30 takes [C, `checks/sim_sync.txt`].

**What this cannot see:** if Vive is always late by the same time, the match swallows it. A 15 ms delay passed every check in the simulation. So our numbers are not valid for real-time control. The report shows any delay that is left in the task itself.

### Step 4. Relative pose and same axes (points 2 and 3)

`T_A_B` means "pose of B seen from A".

| Name | What it is | Axes |
|---|---|---|
| W | Vive world | SteamVR has y up; we turn it so that z is up |
| C | left head camera | x right in the picture, y down, z forward |
| Q | cube centre | from the V11 URDF |
| B | gripper base (`base_link`) | x to the wearer's right, y to the fingertips, z up |
| G | gripper tracker | origin at the 1/4" screw, z out of the mounting face, y towards the pogo pins (USB-C side) [S2] |
| H | head tracker | same as G |

**What is solved**
- Stand: `T_W_G(t) · T_G_Q = T_W_C · T_C_Q(t)`, unknown **T_G_Q** (tracker to cube) and **T_W_C** (Vive to camera). One `T_W_C` for both hands.
- Head: `inv(T_W_H(t)) · T_W_G(t) · T_G_Q = T_H_C · T_C_Q(t)`. `T_G_Q` is kept from the stand; unknown is only **T_H_C** (head tracker to camera).

The first answer comes from OpenCV's `calibrateRobotWorldHandEye`:

| OpenCV | Ours |
|---|---|
| `world2cam` (input) | `T_C_Q(t)` |
| `base2gripper` (input) | `T_W_G(t)` on the stand, `inv(T_W_H) · T_W_G` on the head |
| `base2world` (output) | `T_Q_G`, the inverse of `T_G_Q` |
| `gripper2cam` (output) | `T_C_W` on the stand, `T_C_H` on the head |

Then one fit over all still poses: position difference at the cube divided by 1 mm, turn difference divided by 0.4°, single bad poses count less.

**First: where the stickers really are.** They are put on by hand. A separate one-minute recording, turning the gripper slowly so that every neighbouring pair of faces is seen, gives their real places.

**Takes:** 30 still poses to calibrate, 20 others in a separate recording to test. Turned about **30° each way** from the normal pose in all directions, at least two markers in view.

| Check | Limit |
|---|---|
| Cube against Vive on the 20 test poses, at `base_link` | typical 2 mm and 1°, 9 of 10 below 4 mm and 2°, none above 10 mm |
| Tracker to cube against CAD | x, y, z each within 3 mm, direction within 5°. Finds wrong axes, **not** a wrong marker size |
| Ruler: 0, 100, 200, 300 mm, three times, across the picture and away from the camera | slope within 0.5 % for each system. One repeat is allowed; both results go into the report |
| Tracker taken off and put back, five times, gripper clamped | below 1 mm and 0.5°. The control, without taking it off, must itself be below 0.5 mm and 0.25°, otherwise the test says nothing. If the shift is larger, calibrate again after every refit |
| Axes: push the gripper towards its fingertips | +y in `base_link` |

A faultless set-up passed the first line in all 200 simulated cases, with 2 and with 4 stations [C].

**Same axes, final form:** both systems give `T_W_B`:
- from Vive: `T_W_G · T_G_Q · T_Q_B`
- from the cube: `T_W_C · T_C_Q · T_Q_B` (head: `T_W_H · T_H_C · T_C_Q · T_Q_B`)

**What this comparison hides.** `T_W_C` is fitted, so it swallows constant camera errors [C]:

| Planted fault | The comparison shows | The cube is really wrong by |
|---|---|---|
| Marker 1 % larger | 0.6 mm | 1.6 mm |
| Focal length 1 % off | 0.7 mm | 4.1 mm |
| Picture centre off by 10 px, both eyes | 2.0 mm | 9.8 mm |
| Right lens turned 0.1° sideways | 1.9 mm | 3.9 mm |

Also hidden: a cube that sits slightly turned on the gripper (`T_Q_B` is CAD), and Vive errors that are the same everywhere. So we measure **how well the two agree**, not the absolute accuracy. What catches them: the caliper catches a wrong marker size; the ruler pointing **away** from the camera catches a focal length that is 1 % off, and a marker error only from about 2 %. A picture centre that is wrong in **both** eyes is caught by none of them, not even by the board test (10 px wrong shows as only 0.29 px there [C, `checks/board_test_blind_spots.txt`]). Only a second, separate calibration limits it, so step 2 does one. A lens pair that has turned sideways is caught, and a marker size wrong by 1 % is usually warned about (only the caliper is sure), by comparing the distance from both eyes with the distance from the marker size; the software does this in every take, warns above 0.5 % and stops above 1 %. Until the first V11 recording has confirmed these limits it only warns, and every report says so.

### Step 5. URDF (point 4)

1. **Gripper:** the V11 URDF plus `vive_mount` (bracket mesh) and `vive_tracker` (75 g [S4]). One file per hand: the bracket is mirrored, the tracker is not.
2. **Head:** a small URDF with `head_tracker`, `head_camera_left`, `head_camera_right`, `head_imu`.
3. Measured values come from the calibration files; the CAD value stays in a comment.

**Passes when:** it loads in MuJoCo, and the tracker to cube pose read back equals step 4 to 0.01 mm.

### Step 6. Either source, one output (point 1)

One row per picture and hand: both poses, both errors, and `source` = `cube`, `vive` or `none`.
- **Automatic choice:** the cube if two or more markers are seen and the corner error is below 1 px, otherwise Vive if valid, otherwise `none`. No invented poses, no smoothing. Every switch is marked.
- **For the benchmark the cube never gets help from Vive.** Otherwise we would compare Vive with itself.

**Passes when:** at a switch the pose does not jump by more than the "9 of 10" value of the step 4 test.

### Step 7. Tracker on the head camera (point 8)

1. You send photos and sizes of the head camera. I design a bracket: on the camera housing, not on the strap; not in either picture; no metal within 30 mm of the tracker's antenna [S4]; free view up and to the front.
2. **Bar test:** both trackers screwed to one stiff bar, moved for 1 minute at task speed. Trackers 150 to 300 mm apart. No pass or fail: the result is printed next to the moving takes as "Vive alone at this speed". A delay between the two trackers above 3 ms stops the head test.
3. Repeat step 4 with the camera on the head. Move the head between the poses, but **for each pose hold head and gripper still for 3 s**.

**Passes when, 4 stations:** typical 4 mm and 1°, 9 of 10 below 7 mm and 2°. A faultless set-up passes in 98 % [C]. With 2 stations: report only.

## 7. The benchmark takes

Only after steps 1 to 4 have passed. First camera on the stand, later the same on the head.

| Take | What | Why |
|---|---|---|
| A | 20 still poses | accuracy |
| B | slow, medium and fast movement, 1 min each | difference against speed |
| C | cube partly hidden, one marker only, picture edge, 0.3 to 0.8 m | where the cube fails |
| D | three real tasks, 2 min each | what to expect in real use |
| E | the same tasks without tracker | do the extra 110 g change how people move? Compared: task time and path length from the cube. Half of the repeats do E before D |

Every take three times, both hands, more than one person if possible. The fast part of B with 1 ms and 10 ms exposure: at 0.5 m/s and 0.5 m distance 10 ms smears a marker by 6.5 px [C].

**Report**
- Main number: in what share of **all task pictures with a valid Vive pose** does the cube give a pose that is within 2, 5 and 10 mm of Vive? A picture without a cube pose is a miss.
- Typical, 90 %, 95 %, worst difference, at the base and at the fingertips; by speed, distance and markers seen. Only the task counts, not home and twists.
- For each take, then the middle and the range over takes.

**How to read it**
- **Still poses** show how well the two agree.
- **Moving poses** show how much they *disagree*. The study reports for Vive itself 2.8 mm at 12.5 mm/s and 11.1 mm at 50 mm/s with two stations, 0.6 and 4.2 mm with four [S1]. It does not say how its two time lines were matched, so part of that may be timing [I].

## 8. Files

`rig.json` (serial numbers, measured markers), `MARKERS.md`, `prints/`, `calib/` (camera, stickers, `stand.json`, `head.json`), and for each take the Vive log, `cube.csv`, `sync.json`, `poses.csv` and one report. Exact content: `SPEC.md` section 4. Trackers are recognised by **serial number** (LHR-…), never by order [S2]. Raw recordings are never changed.

## 9. What can go wrong

| Risk | How we notice | What we do |
|---|---|---|
| Station lasers (infrared) show in the head camera [U] | 1 minute stations on, 1 minute off, **before anything else** | move the stations out of the picture |
| Same IDs on both cubes. In December: 67 sessions on one rig, 2 on another [L] | the reader stops | new stickers, table in section 3 |
| Glossy stickers | markers missing at good distance | matt stickers |
| Wrong marker size, lens or board size | caliper, distance check, ruler, board test | measure again |
| White paper too bright in the picture | markers look too small; the software reports the correction | less light on the cube, matt stickers |
| Tracker shifts on its bracket | home, refit test | tighten, calibrate again |
| Someone knocks a station or the camera stand | stations compared with each other; board taped to the table and seen at home | throw the take away |
| Hand or body hides the tracker | share of valid Vive poses | four stations |
| Tracker goes to sleep when still [U] | activity is logged | switch off power saving in SteamVR |
| A SteamVR update asks for a headset again | it does not start | set `requireHmd` to `false` again [S2] |
| Good numbers only because tested on the same data | the software compares file fingerprints and refuses | separate recording |

## 10. Checklist

- [ ] Part A: cube video, lasers on and off, markers and board measured
- [ ] Step 1: tracker still for 10 min
- [ ] Step 2: board, own calibration passed
- [ ] Bracket printed and fitted; pin and 1/4" screw tried by hand first
- [ ] Step 3: middle twists within 2 ms
- [ ] Step 4: test poses, ruler, refit, axes; right and left
- [ ] Step 5: URDF loads and agrees
- [ ] Step 6: no jump when switching
- [ ] Step 7: head bracket, bar test, checks repeated
- [ ] Section 7: takes A to E, report

## 11. What I need from you

1. ~~How many trackers and base stations do you have?~~ **Answered 30 Dec: 3 trackers, 2 base stations.** That is enough for the stand test with both hands (pass or fail). **The third tracker goes on the camera stand** as a fixed reference: it shows if the camera or a station moved during a take. On top of a base station it would be of little use: that station cannot see it, and with only one station left its position is weak [I]. The head test (step 7) gives a report without pass or fail; for a verdict on the head it needs two more stations. Do not buy them before the stand test has passed.
2. ~~Which PC can run SteamVR?~~ **Answered 30 Dec: Linux.** Still open: which computer (it must run SteamVR, x86-64), its RAM and free disk space.
3. Lab board: squares, square size, marker size, IDs. Otherwise print one of the two new ones.
4. Photos of the head camera and its holder from the front, side and top, with a ruler in the picture.
5. Which recording head camera (serial number)? No VR headset is needed. The camera is the eye that sees the cube; its calibration belongs to that one camera.
6. ~~Is 2 mm and 1° enough?~~ **Answered 30 Dec: yes.** All other limits here are **my proposals**.

## 12. Not known yet

- Everything about real parts: bracket, pin fit and screw depth are untested.
- Whether SteamVR smooths fast motion, whether its raw world works without any room set-up, and whether a still tracker goes to sleep.
- Whether the head sensor takes the whole picture at once or line by line. Line by line would shift the time with the height in the picture.
- Whether SteamVR reports a new pose when a station is knocked (guide, step 7).
- Vive's error in our room, and the clock drift between PC and camera.
- Whether all five markers are on your printed cubes, in the right place.
- What the first seconds after a gap do in newer recorder versions. We avoid the question by refusing gaps.

## Sources

- **[S1]** Static and Dynamic Accuracy and Occlusion Robustness of SteamVR Tracking 2.0 in Multi-Base Station Setups, Sensors 2023, 23(2), 725: https://www.mdpi.com/1424-8220/23/2/725. Values: "mean in all directions", RMSE, tables 2 and 3, read through a web reader. The 4-station angle includes one bad run; without it 0.086°
- **[S2]** I2RT: `docs/guides/steamvr-vive-tracker-setup.md`, `i2rt/yumi/vive_tracker.py`, `i2rt/yumi/README.md`. Local copy: `UMI/iterations/gripper_research_20261218/06_citation_maps_and_validation/sources/repos/167_D13/i2rt-robotics__i2rt/`
- **[S3]** libsurvive README: https://github.com/collabora/libsurvive
- **[S4]** HTC VIVE Tracker (3.0) Developer Guidelines v1.1 (see `VIVE_MOUNT/README.md`)
- **[S5]** HTC SteamVR Base Station 2.0 manual: https://www.adorama.com/col/productManuals/HTC99H12160.pdf
- **[L]** `checks/picture_times_all_recordings.txt`, `checks/picture_times_against_gyro.txt`, `checks/eye_order.txt`, `checks/stereo_calibration_fit.txt`, `mocap_fsync/headset_sync_sheet.html`, `UMI/field_checks/cube_marker_check_20261217/REPORT.md`
- **[C]** `checks/sim_calibration.py`, `checks/sim_sync.py`, `VIVE_MOUNT/`
