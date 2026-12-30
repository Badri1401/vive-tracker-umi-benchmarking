"""compare.py: the report numbers against a hand-made poses.csv (SPEC 8, tests 10 and 11)."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

import compare
import fake
from test_calib_offsets import make


def hand_rows() -> list:
    """100 task pictures with Vive: 40 at 1 mm, 20 at 4 mm, 10 at 8 mm, 10 at 50 mm, 20 without a
    cube pose; 50 home pictures at 0 mm; 10 task pictures without Vive."""
    rows = []

    def add(n, segment, diff, vive=True):
        for _ in range(n):
            k = len(rows)
            row = dict.fromkeys(compare.COLUMNS, "")
            row.update(take="t1", hand="right", video_frame=str(k), t_pc_us=f"{k * 33333.3:.1f}", segment=segment,
                       cube_status="ok" if diff is not None else "none", n_markers="2" if diff is not None else "0",
                       vive_valid="1" if vive else "0", source="cube" if diff is not None else "none",
                       speed_mm_s="100" if vive else "", distance_m="0.45" if vive else "")
            if diff is not None and vive:
                row.update(diff_base_mm=str(diff), diff_tip_mm=str(diff), diff_deg="0.5")
            rows.append(row)

    add(40, "task", 1)
    add(20, "task", 4)
    add(10, "task", 8)
    add(10, "task", 50)
    add(20, "task", None)
    add(50, "home", 0)
    add(10, "task", 1, vive=False)
    return rows


def test_report_numbers(tmp_path):
    path = tmp_path / "poses.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, compare.COLUMNS)
        w.writeheader()
        w.writerows(hand_rows())
    with open(path, newline="") as f:
        s = compare.stats(list(csv.DictReader(f)))
    a = s["all"]
    assert (a["share_2mm"], a["share_5mm"], a["share_10mm"]) == (0.4, 0.6, 0.7)
    assert a["pictures"] == 110 and a["pictures_with_vive"] == 100
    assert s["differences"]["base"]["typical"] == 2.5 and s["differences"]["base"]["worst"] == 50
    assert s["by_speed"]["50 to 250 mm/s"]["pictures"] == 100
    assert s["gap_cube_s"] == pytest.approx(20 / 30, abs=0.01)
    page = compare.report(s, {"red": ["a red line"], "stage": "stand", "stations": 4, "people": "2",
                              "not_used": [("t9", "refused, STOP [sync]")], "home": {}, "home_limit": (0.0015, 0.5),
                              "notes": {}, "files": []})
    first = page.index("In 60.0 % of the 100 task pictures")
    assert first < page.index("a red line") < page.index("<table>")
    for sentence in compare.FIXED:
        assert __import__("html").escape(sentence) in page
    assert "t9" in page and "http" not in page


@pytest.mark.parametrize("stage,stations,known", [("stand", 2, True), ("stand", 4, False), ("head", 2, False)])
def test_expected_shares_only_for_the_simulated_set_up(stage, stations, known):
    page = compare.report(compare.stats(hand_rows()),
                          {"red": [], "stage": stage, "stations": stations, "people": "1", "not_used": [],
                           "home": {}, "home_limit": (0.0015, 0.5), "notes": {}, "files": []})
    assert ("not simulated for this set-up" in page) is not known


def test_headline_is_not_rounded_up_and_hands_are_apart():
    assert compare.pct1(0.996) == "99.6 %" and compare.pct1(0.99996) == "99.9 %" and compare.pct1(1.0) == "100.0 %"
    rows = hand_rows()
    bad = [dict(r, hand="left", diff_base_mm="50" if r["diff_base_mm"] else "") for r in rows]
    hands = compare.stats(rows + bad)["hands"]
    assert hands["right"]["share_10mm"] == 0.7 and hands["left"]["share_10mm"] == 0.0
    assert hands["left"]["base"]["typical"] == 50


def test_single_bad_status_is_a_miss():
    rows = hand_rows()
    for r in rows[:10]:
        r["cube_status"] = "high_error"
    s = compare.stats(rows)
    assert s["all"]["share_2mm"] == 0.3 and s["high_error"]["pictures"] == 10


def test_delay_sign_and_red_line():
    """A cube that is 8 ms ahead of the Vive is found with its sign; none gives no red line."""
    r = np.random.default_rng(1)
    t = np.arange(1800) / 30
    v = np.stack([0.1 * np.sin(2 * t), 0.1 * np.cos(1.3 * t), 0.05 * np.sin(0.7 * t)], axis=1)
    noise = r.normal(0, 0.4e-3, v.shape)
    got = compare.remaining_delay(t, v, 0.008 * v + noise)
    assert got["ms"] == pytest.approx(8, abs=0.5) and got["red"]
    assert not compare.remaining_delay(t, v, noise)["red"]


def calib_and_task(root, stations=4, **kw):
    """(stand.json from the truth, one task take)"""
    take = make(root, "task", 5, **kw)
    stand = fake.write_stand(root, fake.Setup(0), stations=stations)
    return stand, take


def run(tmp_path, stand, takes, name="out", extra=()):
    out = tmp_path / name
    code = compare.main(["--calib", str(stand), "--take", *[str(t["take"]) for t in takes], "--out", str(out),
                         *extra])
    if not (out / "report.html").exists():
        return code, None, None
    with open(out / "poses.csv", newline="") as f:
        return code, list(csv.DictReader(f)), (out / "report.html").read_text()


def test_good_take_and_waiting_time_does_not_count(tmp_path):
    """SPEC 8, test 11: a cube 50 mm off only in the 20 s wait changes no number of the report."""
    stand, take = calib_and_task(tmp_path)
    code, rows, page = run(tmp_path, stand, [take])
    assert code == 0 and page
    s = compare.stats(rows)
    assert s["all"]["share_10mm"] > 0.99 and s["differences"]["base"]["typical"] < 1.5
    assert {r["segment"] for r in rows} == {"home", "burst", "task", "outside"}
    assert not [d for d in s["delay"] if d["red"]]
    cube = take["take"] / "cube.csv"
    lines = cube.read_text().splitlines()
    first_home = min(int(r["video_frame"]) for r in rows if r["segment"] == "home")
    changed = 0
    for i in range(1, len(lines)):
        cells = lines[i].split(",")
        if cells[8] and int(cells[0]) < first_home:
            cells[8] = f"{float(cells[8]) + 0.05:.10f}"
            lines[i] = ",".join(cells)
            changed += 1
    assert changed > 300
    cube.write_text("\n".join(lines) + "\n")
    code, after, _ = run(tmp_path, stand, [take], name="out2")
    assert code == 0 and compare.stats(after) == s
    assert compare.main(["--calib", str(stand), "--take", str(take["take"]), "--out", str(tmp_path / "out")]) == 2
