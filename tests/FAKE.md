# tests/fake.py: made-up takes with known truth

Imports nothing from `vb/`. Run tests with `PYTHONPATH= .venv/bin/python -m pytest tests/test_fake.py` (the ROS plugins on PYTHONPATH break pytest). Two tests compare with real files: they read `tests/local_recordings.json` (keys `timing_session`, `calibration_v2_session`, each a decrypted session folder) and are skipped without it.

## Call
```python
import fake
t = fake.build(tmp, "poses30", stage="stand", hands=("right","left"), stations=4, seed=1,
               output="poses", faults=("delay_15ms",))
t["take"], t["session"], t["rig"], t["stereo"], t["layout"]["right"], t["calib"], t["truth"]
fake.write_stand(tmp, fake.Setup(0), fit=[t], test=[])   # calib/stand.json
fake.write_head(tmp, fake.Setup(0))                      # calib/head.json
fake.replay_scene(tmp/"s.json", "polls_150")             # for log_vive.py --fake
```
CLI: `python tests/fake.py --out /tmp/x --kind task --fault delay_15ms`.
Other keywords: `setup_seed` (rig, lenses, room), `n_poses`, `seconds` (kinds task, home, still, bar, layout, clip), `direction` (ruler: across|away), `blur` (px, default random 0.6 to 1.5), `exposure_us`, `noise` (1 = SPEC, 0 = none), `drift_ppm`, `reference`, `part` (board: fit|test), `board` (A3|A4), `reuse_of`, `name`.

Layout under `tmp`: `takes/<name>/{vive/,cube.csv,cube.json}`, `sessions/<name>-decrypted/`, `calib/`, `rig.json` (`rig_<name>.json` when a fault changes it), `truth/<name>/truth.json`.
`output="video"`: the session holds drawn pictures and the take only `vive/`. `output="poses"`: `cube.csv` from projected corners (0.2 px noise, both eyes) and a black video with the right packet count.

## Plan kinds
| kind | what |
|---|---|
| poses30 / test20 | home, 20 s wait, bursts, 30 / 20 holds of 2 s, middle burst halfway |
| task, home | home, bursts around free movement (90 s / 60 s) |
| ruler | 3 passes of 0,100,200,300 mm, home before and after, still before the camera; no bursts |
| axes | six still places: fingertips, back, right, back, up |
| placements | 10 times home 4 s, gripper elsewhere before and after |
| refit | 6 stills of 5 s, tracker invalid between. **Control log** = `kind="still", seconds=60` |
| still | 600 s without movement |
| bar | both trackers 200 mm apart on one bar |
| layout | 8 face pairs from two rolls, 60 s |
| clip | 12 s slow movement between poses, 0.34 to 0.62 m (for video) |
| board | 60 board places of 3 pictures; session only; `t["typed"]` = CLI values |

## Fault switches and their row in SPEC 6
| switch | row |
|---|---|
| encrypted | Only .srx files |
| gap_start / gap_middle | flag-3 rows and hole / hole, one picture off |
| double_row, fewer_pictures | Double timing row, Fewer pictures than rows |
| crc, version | Damaged file, Unknown version |
| lens_up, lens_side_plus, lens_side_minus (video) | 0.5 deg up, +-0.1 deg sideways; also row "DISTANCE_CONFIRMED still False" |
| overexposed, halves_swapped, same_id, wrong_face (video) | rows of those names |
| marker_40mm, focal_1pct | Marker 40 mm, Focal length 1 % off |
| board_no_corner, board_few_places, square_1pct, lens_centre_test | coverage (2), scale, lens_unstable (with `part="test"`) |
| tracker_90, serials_swapped, one_axis | cad, serials_swapped, turning |
| mixed_stereo, cad_layout, factory, other_camera | mixed_inputs (2), calibration_not_own, serial |
| reused (`reuse_of=`) | Same recording for fit and test (or pass one take twice) |
| vive_late, vive_other_take | log_short or no_match, no_match |
| equal_bursts, no_middle_burst, delay_jump | Three equal bursts, Middle burst missing, Delay jumps 10 ms |
| delay_15ms, delay_speed (use kind task) | Constant delay, Delay grows with speed |
| clock_coarse, polls_150 | clock, polls: use `replay_scene`; in a take they only change the files |
| vive_gaps | Pause 200 ms, drop-out 0.4 s, frozen 200 ms (kind task) |
| knock (`kind="still"`) | `check_still.py --knock`: a 90 s log, one station 20 mm aside for the middle third |
| laser_spots (video, `clip`) | `check_still.py --lasers ON OFF`: ON = this switch, OFF = the same call without it |
| station_moved, station_pushed | Station moved 5 mm, pushed 20 mm in a log |
| camera_moved | Camera stand moved 5 mm (in one calibration take = the calib_offsets row) |
| no_board | Stand take without the board |
| ruler_45, ruler_missing_stop, refit_5, placements_9, axes_order | ruler_direction, ruler_count, refit_count, placement_count, axes |
| hold_broken, hold_extra, wrong_pairing | one pose, pose_count, wrong order |
| drift_150 (kind task) | Drift 150 ppm, 5 min |
| home_moved, no_end_home | home_moved, home_missing |
| serial_null, no_head_tracker (stage head), video_size | rig_field, role_missing, size |
| noise_4x (`stations=2`), bar_delay | uncertain, tracker_delay |
| unmeasured, reference_shift, other_world, head_serial_late | red line (2), head in another world, head serial filled in later |

No switch: "Good refit, placements, axes, ruler" = the kinds without a fault. "Output exists" = run a script twice.

## truth.json
`plan`; `clock` {a_us, b, t0_ego_us, drift_ppm, offset_s}: `t_pc = a + b*(t_ego - t0)`; `line_through_start_end` = the line a burst match finds, Vive delay included; `delay_s_at_bursts`; `events` (camera times of planted Vive events); `T_G_Q` per hand; `T_W_C` (nominal; on the head `pictures.T_W_C_t`); `T_H_C`; `T_Q_B`; `T_Q_M`; `T_C_Board`; `K0 D0 K1 D1 T_C1_C0` as in the files (a lens fault is not in them); `segments` (t0, t1 in camera seconds from the first picture, label, hold, mark); `bursts`; `n_holds`, `expected_poses`; `pictures` {t_true_us, t_written_us, main_stretch, T_C_Q per hand, T_W_C_t}. Board sessions: `typed`, `places_T_C_Board`.

## Choices SPEC does not fix (key names; change here if the scripts differ)
- `head_camera_<serial>.json`: the field names of `Stereo` plus `passed`, `inputs.fit/test.sha256`.
- `cube_<hand>.json`: `markers.<id>.{face,T_Q_M,side_mm,measured}`, `inputs.session.sha256`.
- `cube.json`: `inputs.{session,video,timing,rig,stereo,layout}` with path and sha256, `ego`, `board.{start,end}.T_C_Board`, `counts`.
- `stand.json`, `head.json`: see `write_stand`, `write_head`. Station and tracker poses in them are z-up W, 4 x 4, metres.
- `ids` in cube.csv: `"21;22"`.
- Vive still error (SPEC 6): a new one at a new place; a place seen before (within 10 mm and 5 deg, still 1 s or more) keeps its own error plus a quarter of a new one. This holds for every kind (home, placements, refit, ruler marks). `calib/home.json` = the SPEC 5.6 rule (3 x RMS of ten made-up placements, 1 to 3 mm, 0.3 to 1 deg).
