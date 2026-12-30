# vb: public names

T_A_B = 4x4 pose of B seen from A (`p_A = T_A_B @ p_B`). Metres, radians; quaternions x, y, z, w.
Frames: C = cam0, Q = cube, M = marker, G = tracker, B = base_link, W = Vive world (z up).
"Stops" = `vb.stop.Stop(code, text)`.

Real-data tests read `tests/local_recordings.json` (not in git); data root: `--data-root`, else
`VIVE_BENCHMARK_DATA`, else its `data_root`.

`python -m vb.rig rig.json` shows what is in the file and what is still open (exit code 1).

## stop, limits
- `Stop(code, text)`, has `.code`, `.text`. `run_main(fn) -> int`: 2 on Stop, else fn's result or 0.
- `limits.NAME`: every limit, unit in the name. Read at run time; tests may set `DISTANCE_CONFIRMED = True`.

## geom
- `make(R, t)`, `inv(T)`, `exp_so3(w)`, `log_so3(R)`, `quat_from_R(R)` (w >= 0), `R_from_quat(q)`, `YUP_TO_ZUP`
- `pose_error(A, B) -> (m, rad)`; `mean_pose(poses, weights=None) -> T` (ValueError if empty)
- `interp_poses(t, T, ok, t_new, max_gap) -> (T_new, ok_new)`: t, t_new, max_gap in one unit; not ok = NaN
- `turn_between(t, T, t0, t1) -> rad/s` (array). Seconds. NaN poses = not measured. No gap limit.

## rig
- `load_rig(path) -> Rig` (stop `rig_field`). Files named in rig.json are relative to its folder.
- `Rig`: `design, dictionary, ignore_ids, data` (raw rig.json), `serials` {right,left,head,reference: str|None},
  `layout_source` {hand: "cad"|path}, `T_B_Q`
- `ids(hand=None) -> list`, `hand_of(id) -> str|None`, `face(id)`, `side_m(id)` (m)
- `T_Q_M(hand, id)` (stop `rig_field` if the ID is not on that hand), `T_B_G_cad(hand)`, `T_G_Q_cad(hand)`
- `size_measured(hand) -> False | "bars" | "caliper"` (worst of the five markers)
- `use_layout(path)` (stop `rig_field`). File cube_layout.py must write (markers not listed keep CAD):
  `{"hand":"right","markers":{"21":{"T_Q_M":[[4x4, metres]], ...}}, ...}`
- `Stereo(K0, D0, K1, D1, T_C1_C0, size, serial, source, T_C0_IMU)`: size = (w, h) of one eye, None for v1
- `load_stereo(path) -> Stereo`: `.bin` v1/v2 or `.json` (stops `crc`, `version`, `encrypted` for .srx)
  head_camera JSON keys = the Stereo field names; T in metres 4x4; `T_C0_IMU` may be null.
  It does not check a "passed" flag: the scripts read that from the JSON themselves.

## ego
- `read_timing(csv_path) -> Timing(pictures, t_us, stretches, main_stretch, gaps, double_rows,
  seconds_before_first, median_exposure_us)`; t_us camera microseconds, NaN = none. Stop `count`.
- `EgoSession(folder, stereo)`: stops `encrypted`, `count`, `size`, `serial`. Attributes `stereo, timing,
  pictures, picture_size, main_stretch` ((first, last) or None), `t_us` (main stretch only), `all_t_us`.
  Without video.h265 (made-up takes) times and summary work; `picture_size` is None.
- `.summary() -> dict` (JSON-ready: pictures, serial, seconds_before_first_time, share_without_time,
  stretches [{start, end, pictures, seconds, share_without_time}], main_stretch, gaps, ...)
- `.frames(start=0, stop=None, step=1)` yields `(video_frame, t_us|None, left, right)`, grey uint8.
  Decodes from picture 0 (no seek). Stop `count` if the video is shorter, or longer at a read to the end.
- `first_half_is_left(pictures) -> True|False|None`; a picture = side-by-side array or (first, second)
- `check_stereo(stereo, left, right) -> StereoCheck(status "ok"|"not checked", median_px, matches, pictures)`
  left, right: lists of 5+ grey pictures. Stop `calibration_misfit`. About 400 MB: collect the pictures
  first and let the `frames` generator end, then call it.
- `check_distance(cube_poses) -> DistanceCheck(status "ok"|"red"|"distance_unconfirmed"|"not checked",
  value (share), pictures, red, line)`. Print `line`, red if `red`. Stop `distance_mismatch` only when
  confirmed. "not checked" has red=True and value None.
- `check_eye_order(poses_left_only, poses_right_only) -> EyeOrder(status, x_mm, pictures)`: lists of
  `T_C0_Q` (CubePose.T_left) and `T_C1_Q` (T_right), same pictures, None allowed.
  Stops `eyes_swapped`, `calibration_misfit`.

## vive_io  (never import from read_cube.py or cube_layout.py)
- `load_vive(folder, rig) -> Vive`: stops `rig_field` (both hand serials null), `role_missing` (no file,
  no hand tracker), `world_moved` (station moved inside the log, or no stations.csv).
- vive.json keys read: `devices` [{"dev": int, "serial": str}], `universe_id`, `zero_pose`, `clock`,
  `clock_step_ns`. vive.csv and stations.csv: exactly the columns `vive_io.COLUMNS`.
- `Vive`: `vive["right"] -> Track` (stops `role_missing` / `rig_field` then), `"head" in vive`,
  `stations` {serial: T_W_S}, `universe_id, zero_pose, clock_name, clock_step_ns, warnings, bad_lines,
  meta, roles, folder`, `world() -> {"universe_id", "stations": {serial: 4x4 list}}`
- `Track(serial, t_us, T_W_X, ok, dropped_slow, frozen_runs, frozen_not_ok, pauses, longest_gap_s)`:
  t_us PC clock microseconds; not ok = NaN pose. Interpolate with `max_gap=VIVE_MAX_GAP_S * 1e6`.
- `same_world(a, b) -> list[str]`: Vive objects or `world()` dicts. The list = red lines for the report,
  empty if all was compared: "universe ID not checked" (None in both), "stations not checked, only home,
  board and reference tracker protect this take" (no station pose in either). Stop `world_moved` if
  known and different, known in only one of the two, or no common station. An empty stations.csv loads.
- `reference_motion(vive) -> None | ReferenceMotion(shift_m, turn_rad, shift_at_s, turn_at_s, red,
  first_red_s)`; None = "no reference tracker". Never stops.

## cube_pose
- `make_detector(dictionary="DICT_4X4_50") -> cv2.aruco.ArucoDetector`; `marker_corners(side_m) -> (4, 3)`
  (top-left, top-right, bottom-right, bottom-left in M)
- `find_markers(gray, dictionary="DICT_4X4_50", ids=None) -> Found(corners, raw, how, shift_px,
  shift_percent, duplicates)`: dicts by ID, pixels. `shift_px` = mean over the four sides of the outward
  move from the found corners (px), `shift_percent` = mean growth of the side; "median" markers get the
  median `shift_px` of the measured ones; `how` = "own"|"median"|"none" (count for cube.json).
  One eye. Pass `ids=rig.ids()`. An ID in `duplicates` has no corners.
- `solve_cube(rig, stereo, hand, left: Found|None, right: Found|None=None) -> CubePose`
  `CubePose(hand, status, ids, n_markers, n_eyes, T_C_Q, rms_px, sigma_mm, sigma_deg, alt_ratio,
  T_left, T_right, depth_ratio, left_out)`. status: ok, one_marker, ambiguous (T_C_Q None), high_error,
  duplicate_id, none; the caller writes `no_time`. `ids, n_markers, n_eyes` = what the pose
  USED. `left_out` = IDs seen but not used: with 2+ different IDs measured on their own (how "own", both
  eyes together) only those observations are used. T_left, T_right, depth_ratio: the same rule per eye.
  T_left = T_C0_Q and T_right = T_C1_Q from one eye alone (2+ markers in it). No stops.
  alt_ratio = second answer's rms / best, one marker only, NaN if there is no second answer.

## board  (every script takes board corners only from here)
- `make_board(square_mm, marker_mm, squares_x=8, squares_y=6, dictionary="DICT_5X5_100", legacy=False)
  -> cv2.aruco.CharucoBoard` (sizes in the board object are metres; ValueError for a bad name)
- `find_board_corners(detector, gray) -> (ids (n,) int, pixels (n, 2) float64) | None`, with
  `detector = cv2.aruco.CharucoDetector(board)`. Refines with cornerSubPix (plain detectBoard is
  +0.49 px off).
