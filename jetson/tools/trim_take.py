#!/usr/bin/env python3
"""Mark where a take ends for analysis, and cut the synced tables there. The raw video and tracker log are not touched.

    python3 trim_take.py TAKE END      (END: seconds of camera time)

Writes takes/TAKE/trim.json; synced/sync.csv and synced_poses.csv end there (run soft_sync.py again for the full tables).
"""
import csv, json, sys
from pathlib import Path
T = Path(__file__).resolve().parent.parent.parent / "takes" / sys.argv[1]; end = float(sys.argv[2])
for n in ("sync.csv", "synced_poses.csv"):
    f = T / "synced" / n; L = f.read_text().splitlines(keepends=True)
    keep = [L[0]] + [x for x in L[1:] if float(x.split(",")[1]) <= end]; f.write_text("".join(keep)); print(n, len(L) - 1, "->", len(keep) - 1, "pictures")
(T / "trim.json").write_text(json.dumps({"end_s": end, "time": "seconds after the first picture", "last_picture": len(keep) - 2, "why": "head mount taken off after this"}, indent=1))
