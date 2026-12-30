"""SPEC 8.3, head stage, with two rows of SPEC 6 that must pass: the head takes are in another Vive
world than stand.json, and the head tracker serial was filled in after the stand calibration."""
import json

import numpy as np

import faultlib as F
from vb import geom


def test_head_chain(tmp_path):
    stand_takes = [F.fake.build(tmp_path, kind, hands=F.BOTH, seed=seed, name=name)
                   for name, kind, seed in (("sfit", "poses30", 41), ("stest", "test20", 42))]
    F.fake.write_stand(tmp_path, F.fake.Setup(0), fit=stand_takes[:1], test=stand_takes[1:])
    fit = F.synced(tmp_path, "poses30", "hfit", stage="head", seed=43, faults=("other_world",))
    test = F.synced(tmp_path, "test20", "htest", stage="head", seed=44, faults=("other_world",))
    out = tmp_path / "calib" / "head.json"
    result = F.run("calib_offsets.py", "--stage", "head", "--fit", fit["take"], "--test", test["take"],
                   "--expected-fit", 30, "--expected-test", 20, "--out", out)
    F.passes("head take in another Vive world than stand.json; head serial not in stand.json",
             "calib_offsets.py", "passes, not mixed_inputs", result, ["written"])
    head = json.loads(out.read_text())
    truth = json.loads(fit["truth"].read_text())
    m, rad = geom.pose_error(np.array(truth["T_H_C"]), np.array(head["T_H_C"]))
    print(f"T_H_C: {1000 * m:.2f} mm {np.degrees(rad):.2f} deg")
    assert head["test"]["passed"] is True, head["test"]


def test_head_compare(tmp_path):
    """compare.py alone, with head.json written from the truth, so that it does not hang on the test above."""
    F.fake.write_head(tmp_path, F.fake.Setup(0))
    bench = F.synced(tmp_path, "home", "hbench", stage="head", seed=45, seconds=30, faults=("other_world",))
    result = F.run("compare.py", "--calib", tmp_path / "calib" / "head.json", "--take", bench["take"],
                   "--out", tmp_path / "out")
    F.passes("head take in another Vive world than stand.json", "compare.py", "passes, not world_moved",
             result, ["written"])
