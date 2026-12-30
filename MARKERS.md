# Markers of the rig

Written by `make_prints.py` from `design/frames_V11.json` and from the PDFs read back at 300 dpi. Do not edit. Sizes are those in the PDF, not of your print: measure the print.

## Cube markers (DICT_4X4_50), page 1 of `prints/PRINT_A4_glossy.pdf`

| Gripper | Face (frame) | Side as the wearer sees it | ID | Black side in the PDF, mm | Top edge of the print points to |
|---|---|---|---|---|---|
| right | `cube_left` | inner | 20 | 38.01 | up |
| right | `cube_back` | back | 21 | 38.01 | up |
| right | `cube_top` | top | 22 | 38.01 | fingertips |
| right | `cube_right` | outer | 26 | 37.96 | up |
| right | `cube_under` | under | 29 | 38.01 | backwards, away from the gripper base |
| left | `cube_right` | inner | 23 | 37.96 | up |
| left | `cube_back` | back | 24 | 37.96 | up |
| left | `cube_top` | top | 25 | 37.96 | fingertips |
| left | `cube_left` | outer | 27 | 37.92 | up |
| left | `cube_under` | under | 30 | 37.96 | backwards, away from the gripper base |

## Calibration boards (DICT_5X5_100, 8 x 6 squares, IDs 0 to 23, 35 inner corners)

| PDF | Square, mm | Marker, mm | Bars, mm |
|---|---|---|---|
| `prints/charuco_A3.pdf` | 45.00 | 32.99 | x 199.98, y 199.98 |
| `prints/charuco_A4.pdf` | 30.00 | 21.99 | x 150.03, y 199.98 |

Bars of the sticker sheet, mm: y 199.98, x 150.03.

## All other IDs near the rig (SPEC section 2)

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
