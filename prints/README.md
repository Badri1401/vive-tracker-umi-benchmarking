# prints: markers and calibration boards

| File | Use |
|---|---|
| `PRINT_A4_glossy.pdf` | **print this one.** Page 1: the ten cube markers. Page 2: the calibration board |
| `charuco_A4.pdf` | only the A4 board, squares 30 mm, markers 22 mm |
| `charuco_A3.pdf` | a larger board, squares 45 mm, markers 33 mm. Better if you can print A3 |
| `make_a4_glossy.py` | draws the A4 sheets |

1. Print at **100 % (actual size)**, never "fit to page".
2. Measure the bars on **each** page with a steel ruler. A4: 150.0 mm across and 200.0 mm up. More than 0.5 mm off: print again.
3. Matt paper is better than glossy: reflections made our cameras miss markers before.
4. Glue the board flat on a stiff plate.

`python make_prints.py --force` makes the boards again and reads every PDF back (numbers, sizes, places). Which marker goes on which side: [`../MARKERS.md`](../MARKERS.md), or step 2 of the guide.
