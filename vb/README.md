# vb: the shared library

All scripts use these files. The public names are in [`API.md`](API.md), the formulas in [`../SPEC.md`](../SPEC.md).

| File | What it does |
|---|---|
| `geom.py` | poses, quaternions, mean pose, interpolation |
| `limits.py` | every limit in one place, with its source; "proposal" = confirm on the first real recording |
| `stop.py` | the `STOP [code]` messages |
| `rig.py` | reads `rig.json`, camera calibration and cube files |
| `ego.py` | reads a head camera recording: pictures, their times, gaps |
| `board.py` | finds the corners of the calibration board |
| `cube_pose.py` | markers in a picture, their true edges, pose of the cube |
| `vive_io.py` | reads a Vive log, finds pauses, frozen poses and moved stations |
| `home.py` | still stretches and the "home" place |

`T_A_B` is the pose of B seen from A. Metres and radians inside, z up.
