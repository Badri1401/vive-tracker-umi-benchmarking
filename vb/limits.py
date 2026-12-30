"""Every limit of the software, SPEC section 7. No limit is written anywhere else.

Units are in the name (_M metres, _DEG degrees, _S seconds, _US microseconds, _PX pixels).
Read them as `limits.NAME` at run time, so that a test can change one.
"""

# Still tracker, 10 min, 1 s medians
STILL_POS_M = 0.001               # proposal, confirm on the first recording
STILL_ROT_DEG = 0.2               # proposal
STILL_HALVES_POS_M = 0.0005       # proposal
STILL_HALVES_ROT_DEG = 0.1        # proposal
STILL_STEP_POS_M = 0.0005         # proposal
STILL_STEP_ROT_DEG = 0.1          # proposal
STILL_VALID_SHARE = 0.999         # proposal

# Home, start against end (or calib/home.json)
HOME_POS_M = 0.0015               # proposal; 3 x scatter of 10 placements
HOME_ROT_DEG = 0.5                # proposal
HOME_SCATTER_FACTOR = 3.0         # SPEC 5.6: limit = 3 x RMS scatter of the placements
HOME_POS_MIN_M = 0.001            # SPEC 5.6
HOME_POS_MAX_M = 0.003            # SPEC 5.6
HOME_ROT_MIN_DEG = 0.3            # SPEC 5.6
HOME_ROT_MAX_DEG = 1.0            # SPEC 5.6
HOME_STILL_S = 3.0                # proposal (counts)
HOME_WINDOW_S = 8.0               # proposal (counts)
HOME_CLUSTER_M = 0.020            # SPEC 5.6: placements within 20 mm of their median; refit too
PLACEMENTS_COUNT = 10             # SPEC 5.6

# Ruler test
RULER_SLOPE_SHARE = 0.005         # simulated: focal length 1 % off fails, marker 1 % larger is not found
RULER_STEP_VIVE_M = 0.005         # SPEC 5.6
RULER_STEP_CUBE_SHARE = 0.10      # SPEC 5.6: keeps a wrong marker size inside, ends as "slope fails"
RULER_STILL_S = 1.0               # SPEC 5.6
RULER_AWAY_MAX_DEG = 25.0         # simulated: at 30 deg 97 % of lens faults are found, at 45 deg 47 %
RULER_ACROSS_MIN_DEG = 65.0       # simulated, same source
PUSH_MAX_DEG = 20.0               # simulated: pushes of the axes take
PUSH_MIN_M = 0.100                # SPEC 5.6

# Distance, both eyes against marker size
DISTANCE_RED_SHARE = 0.005        # proposal; simulated: lens 0.05 deg sideways gives 0.7 %
DISTANCE_STOP_SHARE = 0.010       # proposal; simulated: lens 0.1 deg sideways gives 1.4 %
DISTANCE_MIN_PICTURES = 50        # proposal (counts)
# Set to True by hand, with date and value here, when one `layout` recording per hand is within
# +-0.5 % with our own passed calibration, all ten markers measured and both ruler tests passed.
DISTANCE_CONFIRMED = False

# Refit
REFIT_POS_M = 0.001               # proposal
REFIT_ROT_DEG = 0.5               # proposal
REFIT_CONTROL_POS_M = 0.0005      # proposal
REFIT_CONTROL_ROT_DEG = 0.25      # proposal
REFIT_STILL_S = 3.0               # SPEC 5.6
REFIT_STRETCHES = 6               # SPEC 5.6

# Head camera
EPIPOLAR_STOP_PX = 1.0            # proposal; good camera 0.5 px, bad ones above 2 px
FEATURE_MIN_MATCHES = 200         # proposal (counts)
FEATURE_MIN_PICTURES = 5          # SPEC 3.4
EYE_BASELINE_M = 0.060            # proposal; factory baselines 59.6 to 61.0 mm
EYE_BASELINE_TOL_M = 0.010        # proposal
EYE_ORDER_MIN_PICTURES = 20       # SPEC 3.4

# Board, camera calibration
BOARD_RMS_PX = 0.5                # proposal
BOARD_CELL_PX = 0.3               # proposal, mean error vector per cell
BOARD_LENGTH_SHARE = 0.005        # proposal
BOARD_BASELINE_RED_M = 0.0005     # proposal
BOARD_BASELINE_STOP_M = 0.0015    # proposal
BOARD_MODEL_GAIN_SHARE = 0.05     # SPEC 5.2: 8 numbers only if better by more than 5 %
CALIB_MAX_PICTURES = 60           # SPEC 5.2
CALIB_STILL_PX = 0.5              # SPEC 5.2
CALIB_CELL_CORNERS = 20           # SPEC 5.2: a cell is filled with 20 corners ...
CALIB_CELL_PICTURES = 3           # ... from 3 pictures
CALIB_CELLS_FILLED = 10           # proposal: 10 of 12 cells, and all 4 corner cells
CALIB_MIN_PLACES = 50             # SPEC 5.2
CALIB_PLACE_MOVE_PX = 30.0        # proposal
CALIB_PLACE_TURN_DEG = 5.0        # proposal
CALIB_REPEAT_FOCAL_SHARE = 0.003  # simulated, two good fits, 50 places (reviewers/camera/r4d.txt)
CALIB_REPEAT_CENTRE_PX = 2.0      # simulated, same source
CALIB_REPEATS_ALLOWED = 1         # SPEC 7: one repeat of the test clip is allowed

# Clock match
COARSE_MIN_MATCH = 0.80           # simulated, 1000 takes, no wrong offset accepted
COARSE_PEAK_GAP = 0.05            # simulated
COARSE_PEAK_APART_S = 0.1         # SPEC 5.7
SPEED_WINDOW_S = 0.033            # SPEC 5.7: turning speed = turn between two times 33 ms apart
SPEED_GRID_HZ = 100.0             # SPEC 5.7
FINE_RANGE_S = 0.050              # SPEC 5.7
FINE_STEP_S = 0.0002              # SPEC 5.7
FINE_WINDOW_MAX_S = 0.070         # SPEC 5.7
BURST_PEAKS = 8                   # proposal; five twists at 2/s give 10 peaks
BURST_PEAK_DEG_S = 100.0          # proposal
BURST_PROMINENCE_DEG_S = 50.0     # proposal
BURST_PEAK_MIN_S = 0.15           # proposal
BURST_PEAK_MAX_S = 0.40           # proposal
BURST_MIDDLE_MIN_SHARE = 0.25     # proposal
BURST_MIDDLE_MAX_SHARE = 0.75     # proposal
BURST_MIN_MATCH = 0.90            # proposal
DRIFT_PPM = 100.0                 # proposal; measured drift between two cameras 50 ppm
DRIFT_EXTRA_S = 0.003             # proposal: plus 3 ms / length of the take
MIDDLE_BURST_S = 0.002            # simulated: worst good take 1.4 ms in 30, 2.1 ms in 200
TAKE_APART_S = 600.0              # SPEC 5.7: warning "two different takes?"

# Turning and uncertainty of the offsets
MIN_SECOND_TURN_DEG = 10.0        # simulated: 15 to 22 as planned, about 3 with one axis
UNCERT_STAND_POS_M = 0.0015       # simulated: 20 good poses never fail (T_G_Q)
UNCERT_STAND_ROT_DEG = 0.4        # simulated
UNCERT_HEAD_POS_M = 0.0025        # simulated: T_H_C 0.6 to 2.2 mm
UNCERT_HEAD_ROT_DEG = 0.4         # simulated
SOLVE_SCALE_POS_M = 0.001         # SPEC 5.8: residual scale of the joint fit
SOLVE_SCALE_ROT_DEG = 0.4         # SPEC 5.8

# Test poses, at base_link (np.percentile(x, 90) for "9 of 10")
STAND_MEDIAN_M = 0.002            # agreed by the user, 30 Dec
STAND_MEDIAN_DEG = 1.0            # agreed by the user, 30 Dec
STAND_P90_M = 0.004               # a set-up without fault passes 100 %
STAND_P90_DEG = 2.0               # same
HEAD_MEDIAN_M = 0.004             # 4 stations, passes 98 %; 2 stations: report only
HEAD_MEDIAN_DEG = 1.0             # same
HEAD_P90_M = 0.007                # same
HEAD_P90_DEG = 2.0                # same
TEST_MAX_M = 0.010                # none above 10 mm, stand and head
TEST_USABLE_SHARE = 0.90          # proposal
POSES_MIN_FIT = 20                # simulated; proposal

# Vive data
VIVE_MAX_GAP_S = 0.012            # at 30 ms a twist is wrong by up to 0.54 deg
VIVE_MAX_CALL_US = 2000.0         # proposal
VIVE_FROZEN_S = 0.050             # proposal
VIVE_FROZEN_SPEED_M_S = 0.010     # SPEC 3.5: frozen is only "not ok" if it moved faster before
VIVE_SPEED_BEFORE_S = 0.100       # proposal (library): window for "just before" a frozen run
VIVE_MAX_CLOCK_STEP_US = 100.0    # proposal
VIVE_MIN_POLLS_S = 200.0          # proposal
BAR_DELAY_S = 0.003               # proposal
STATION_POS_M = 0.002             # proposal: station moved
STATION_ROT_DEG = 0.2             # proposal
WORLD_FIRST_S = 5.0               # SPEC 3.5: the log's own value is the median of the first 5 s
BOARD_MOVED_M = 0.0015            # proposal: board / camera stand moved
BOARD_MOVED_DEG = 0.2             # proposal
REFERENCE_POS_M = 0.0015          # proposal: reference tracker moved, red line only
REFERENCE_ROT_DEG = 0.3           # proposal

# Picture times
PICTURE_STEP_TOL = 0.3            # picture periods; measured
PICTURE_PERIOD_US = 1e6 / 30      # SPEC 1: 30 pictures/s, used only if a file has no two times
EYES_MAX_DIFF_US = 200.0          # measured: 14 to 27 us normally
AFTER_GAP_PICTURES = 10           # proposal (counts)

# Cube pose
HIGH_ERROR_PX = 1.0               # proposal
AMBIGUOUS_RATIO = 2.0             # proposal; simulated
OTHER_SOLUTION_M = 0.002          # proposal (library): a second pose solution is another one only
OTHER_SOLUTION_DEG = 2.0          # proposal (library): if it differs by more than this
SAME_ID_APART_SIDES = 1.5         # proposal
DUPLICATE_MAX_PICTURES = 5        # proposal (counts)
EDGE_WHITE_PERCENTILE = 10        # tuned on drawn cubes, seeds 1 to 4 (corner_error_by_tilt)
EDGE_MIN_CONTRAST = 40            # grey levels, white against black of one marker
EDGE_REST_PERCENT = 0.0           # drawn markers, seeds 52000 and 63000: median left +0.02 %
CORNER_WIN = 5                    # SPEC 3.6
CORNER_WIN_RELATIVE = 0.3         # SPEC 3.6: fixed 5 px was wrong by 1.05 px at 0.5 m
ROBUST_SCALE_PX = 1.0             # SPEC 3.6: soft-L1
SIGMA_MIN_PX = 0.2                # SPEC 3.6

# Still pose (calib_offsets)
STILL_POSE_STAND_M_S = 0.010      # proposal
STILL_POSE_STAND_DEG_S = 2.0      # proposal
STILL_POSE_HEAD_M_S = 0.030       # proposal, set again after the first head recording
STILL_POSE_HEAD_DEG_S = 5.0       # proposal
STILL_POSE_MEAN_S = 0.25          # SPEC 5.8
STILL_POSE_APART_S = 0.5          # SPEC 5.8
STILL_POSE_MIN_S = 1.0            # proposal
STILL_POSE_MIN_PICTURES = 15      # proposal
SAME_HOLD_M = 0.010               # proposal
SAME_HOLD_DEG = 5.0               # proposal

# Offsets, gross checks
AGREE_POS_M = 0.020               # gross check: first against final answer
AGREE_ROT_DEG = 5.0               # gross check
CAD_AXIS_M = 0.003                # proposal
CAD_ROT_DEG = 5.0                 # proposal
CAD_TURNED_DEG = 10.0             # SPEC 5.8: near 90 or 180 deg means "tracker axes turned"
HANDS_APART_M = 0.003             # simulated: 2.3 mm at most without fault
HANDS_APART_AT_M = 0.5            # SPEC 5.8: measured 0.5 m in front of the camera
HEAD_FREE_POS_M = 0.003           # SPEC 5.8: T_G_Q solved freely on the head, red line
HEAD_FREE_ROT_DEG = 1.0           # same
STICKER_POS_M = 0.003             # proposal
STICKER_ROT_DEG = 3.0             # proposal
STICKER_MIN_PICTURES = 20         # proposal (counts)

# Report
SHARE_LIMITS_M = (0.002, 0.005, 0.010)  # SPEC 5.9
REMAINING_DELAY_S = 0.003         # simulated: no false alarm at 15 mm/s
REMAINING_DELAY_SCATTER = 3.0     # same
STATION_BAD_ROWS = 2              # SPEC 5.9: a station counts with at most 2 bad rows ...
STATION_BAD_SHARE = 0.01          # ... or 1 %, whichever allows more

# ------------------------------------------------------------------ sync.py and check_still.py
# Constants of agent 2c that SPEC gives no name for.  # SPEC?
COARSE_MIN_OVERLAP_SHARE = 0.5   # proposal: a shift needs Vive data for this share of the cube samples
BURST_MARGIN_S = 0.3             # SPEC 4.6 counts a burst as its peaks +- 0.3 s; used for the fine match
BURST_HAND_HALF_S = 1.25         # proposal: --bursts gives a centre; five twists at 2/s last 2.5 s
BURST_MIN_WINDOWS = 20           # proposal: fewer picture pairs in a burst give no match value
SWAP_BOTH_HANDS_GAIN = 0.01      # proposal: both cubes fit the other hand's tracker better by this much
STILL_PLANNED_S = 600.0          # SPEC 7: the still test is 10 min; shorter logs get a warning
RULER_PASSES = 3                 # SPEC 5.6: 0,100,200,300 three times
CONTROL_MEANS = 6                # SPEC 5.6: six means of 5 s, 10 s apart
CONTROL_MEAN_S = 5.0             # SPEC 5.6
CONTROL_APART_S = 10.0           # SPEC 5.6
LASER_STEP = 3                   # speed only: every third picture
LASER_BRIGHT_SHARE = 0.001       # SPEC 5.6: brightest 0.1 % of the pixels
BAR_GROUPS_MM_S = (0, 50, 250, 1000)    # SPEC 5.9 speed groups
BAR_SPEED_S = 0.1                # as SPEC 5.9: speed over 100 ms
BAR_WINDOWS = 600                # speed and memory only: windows used for the delay
BAR_MIN_TURN_DEG_S = 20.0        # proposal: below this turning (std) the delay cannot be measured

# ------------------------------------------------------------------ calib_offsets.py, compare.py, make_urdf.py
# (brief 2d: values SPEC leaves open, marked "SPEC?", or takes from 5.9 and 5.10; only that author edits here)
HAND_MOVED_M = 0.10               # SPEC? a hand takes part in a take if its tracker moves at least this far
SKIP_REACH_S = 0.5                # SPEC? how far --skip <take>:<time> may miss a stretch
BURST_PAD_US = 0.3e6              # SPEC 4.6: the segment "burst" is the burst +- 0.3 s
REPORT_SPEED_HALF_US = 50_000.0   # SPEC 5.9: speed over 100 ms around the picture
DELAY_PIECE_S = 10.0              # SPEC 5.9: scatter of the remaining delay from pieces of 10 s
DELAY_STRETCH_S = 30.0            # SPEC 5.9: remaining delay per 30 s of the take
DELAY_PIECE_MIN_PICTURES = 30     # SPEC? fewer pictures give no delay value
STATIONS_STAND_MIN = 2            # SPEC 5.9: fewer on the stand means report only
STATIONS_HEAD_MIN = 4             # SPEC 5.9: fewer on the head means report only
TRACKER_KG = 0.075                # SPEC 5.10
TRACKER_BALL_M = 0.035            # SPEC? no inertia is given: a ball of this radius, so that the URDF loads
URDF_READ_BACK_M = 0.00001        # SPEC 5.10
URDF_READ_BACK_DEG = 0.001        # SPEC 5.10
