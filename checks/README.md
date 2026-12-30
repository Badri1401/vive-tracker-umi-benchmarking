# Evidence: which file supports which number

In the repository, scripts and outputs that name our own recordings are left out, and so are the raw scripts of the reviewers. They are kept with the project; ask for them.

Run everything with `VIVE_BENCHMARK/.venv/bin/python`. "Simulated" means made-up data with known truth, not a recording. Scripts in `reviewers/` were written by the review agents and run again here; `.txt` = stored output.

**How to start them:** `cd checks/reviewers/<folder>` then `python <script>.py <this folder>`; the four timing scripts `r2_noise`, `r2_noise2`, `r3_a`, `r3_dist` take the `VIVE_BENCHMARK` folder instead. `sim_calibration.py` and `sim_sync.py` print their own part names.

## Measured on our own recordings

| Claim | File |
|---|---|
| 6 of 66 recordings start without valid picture times, 14 have time jumps | `picture_times_all_recordings.txt` |
| After a gap the times are off by +35 ms and +70 ms | `picture_times_against_gyro.txt` |
| First half of the picture = left eye | `eye_order_far_near.txt`, `eye_order.txt` |
| Factory stereo file misses by more than 2 px on 5 of 6 cameras | `stereo_calibration_fit.txt` |
| Markers look about 3 % too small on five real head pictures (24 markers; estimate from the black border) | `corner_methods.txt` |
| The only two-eye cube recording found (older cubes, IDs 0 to 5) | `real_cube_recording.txt` |
| A worn head was never below 2 °/s for 1 s in 4 recordings | `reviewers/timing/r2_sway.txt` |

## Simulated

| Claim | File |
|---|---|
| Limits at `base_link`, pass rates, hidden faults, turning rule, ruler slopes, distance check | `sim_calibration.txt` |
| Coarse and fine clock match, no wrong offset accepted, constant delay not found | `sim_sync.txt` |
| Random noise at each sample would fail 42 % of good takes | `reviewers/timing/r2_noise.txt`, line 2 |
| Middle burst: worst of 200 good takes 2.1 ms | `reviewers/timing/r2_noise.txt`, line 1 |
| Middle burst with slow error and shaking of 0.06, 0.12, 0.2°: 0, 4, 10 % of good takes above 2 ms | `reviewers/timing/r2_noise2.txt` |
| Sliding the speeds 58 % false alarms, regression 0 % | `reviewers/timing/r2_delay.txt` |
| Bursts are found only with a prominence of 50 °/s | `reviewers/timing/r3_a.txt` |
| Distance check with our own imperfect calibration: −0.24 to +0.14 % | `reviewers/timing/r3_dist.txt` |
| Still-pose and ruler counting | `reviewers/timing/r3_still.txt` |
| 15 poses: a quarter stopped, 20 poses: none; `T_H_C` 0.6 to 2.2 mm; right against left 2.3 mm at most | `reviewers/calibration/r3.txt` |
| Ruler at 30°: 97 % of lens faults found, at 45°: 47 %; bar test 0.5° and 1.0° from the still error alone | `reviewers/calibration/r2.txt` |
| Lens centre 10 px off in both eyes passes the board test | `board_test_blind_spots.txt`, `reviewers/calibration/r4.txt` |
| Four times the noise, 20 poses, 2 stations: always stopped | `reviewers/calibration/r7.txt` |
| Stickers off by up to 0.5 mm do not trip the distance check | `reviewers/calibration/r7.txt`, `reviewers/camera/r3.txt` |
| Second lens calibration, pictures all from different places: 25 pictures 12 % stopped, 60 pictures none (0.2 px noise) or 8 % (0.35 px) | `reviewers/camera/r3.txt` |
| 50 pictures from 50 places: 2 % (0.2 px) and 11 % (0.35 px) stopped; from 12 places 80 % | `reviewers/camera/r4d.txt` |
| Markers 26 and 30 need the rule without "white cell on every side"; all ten IDs corrected | `reviewers/camera/r4.txt`, `r4b.txt` |
| One uncorrected marker makes the cube wrong by 1.2 mm (2.4 %) or 2.2 mm (5 %) | `reviewers/camera/r4c.txt` |
| Edge correction as in version 5: every ID corrected; one black level for each marker leaves −0.80 to +0.09 %; tilts of 45 to 70° | `reviewers/camera/r5a.txt`, `r5b.txt`, `r5c.txt` |
| One shift for all four sides is wrong on tilted markers and turns the cube by 0.5 to 0.8° | `corner_error_by_tilt_before.txt` (`corner_error_by_tilt.py <blur> <seed>`) |
| OpenCV 4.12 board corners are +0.49 px off, 0.00 after `cornerSubPix` | `charuco_half_pixel.txt` |
| With the shift in picture pixels: 0.04 to 0.13° (blur 0.8 px), 0.11 to 0.28° (1.5 px), fresh random views | `corner_error_by_tilt_after.txt` |
| Whole drawn cubes, turned up to 30°: 8 of 2055 markers could not be measured; at blur 1.5 px the cube is still 1.9 to 2.6 mm off (typical) | `reviewers/camera/r5d.txt` (`r5d.py 40`) |
| Edge correction on drawn cubes; markers that cannot be measured | `reviewers/calibration/r8.txt`, `r9.txt` (40 pictures each: `r8.py 40`) |
| The cube list can have fewer still stretches than the Vive list | `reviewers/timing/r4_ruler.txt` |
| Lens turned sideways is hardly seen by the epipolar check | `reviewers/camera/yaw.txt`, `sim_calibration.txt` |
| Size error of corner methods on drawn markers, before and after the edge correction | `corner_methods.txt`, `reviewers/camera/bias_fix.txt` |

`reviewers/calibration/r5.txt` and `r6.txt` show why the correction is needed: without it a faultless rig would be stopped by the distance check.

Two notes: `sim_calibration.txt` still prints the old limit "0.5 %, stopped" for the distance check; now 0.5 % is a red line and 1.0 % the stop. `corner_methods.txt` was made with the older `est()`, which has a mistake of one pixel (+0.49 %); its numbers for the real pictures are therefore uncertain by about 0.5 %.
