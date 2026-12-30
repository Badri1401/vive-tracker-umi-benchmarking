# design: parts and frames of the V11 gripper

Copies from the gripper project, so that this repository works on its own. **Do not edit them here.** Origin and check sums: [`SOURCES.md`](SOURCES.md).

| Path | What it is |
|---|---|
| `bracket/*_PRINT.stl` | the Vive bracket, one left and one right, already lying the right way for the printer |
| `bracket/*_in_place.stl`, `*.step` | the same parts in the axes of the gripper base, and as CAD |
| `bracket/FITTING_GUIDE_V11.pdf` | print settings, screws and fitting on one sheet |
| `frames_V11.json` | where cube, markers, camera and claws are in `base_link` (mm, quaternion x y z w) |
| `frames_vive.json` | where the tracker sits by design. A start value; the real place is measured by `calib_offsets.py` |
| `umi_v11_handheld.urdf`, `meshes/` | the gripper model |

![Bracket on the V11 gripper](bracket/vive_mount_V11.png)

Print: matt black PLA, 0.2 mm layers, 4 walls, 100 % infill, tree support. Screws for each gripper: 2 × **M4 × 16** (never longer, a longer one hits the claw) and 1 × **1/4"-20 × 1/2"**. The fit is checked by calculation only: fit one bracket first.
