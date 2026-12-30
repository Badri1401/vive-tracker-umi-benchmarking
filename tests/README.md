# tests

```bash
python -m pytest tests -q -n 4 -m "not video"     # logic, on made-up recordings
python -m pytest tests -q -n 2 -m video           # draws videos and reads them, slower
python tests/run_full_video.py --out /tmp/full    # one whole chain with drawn videos, slowest; can be stopped and started again
```

| Files | What they prove |
|---|---|
| `fake.py`, [`FAKE.md`](FAKE.md) | makes recordings with a known true answer. Imports nothing from `vb/` |
| `test_chain*.py`, `test_demo.py` | the whole chain gives the true answer back |
| `test_faults_*.py`, `faultlib.py` | every planted fault ends in the right STOP, without a result file |
| `test_break.py` | the tests notice when the code itself is broken on purpose |
| `test_no_help.py` | the cube is read without any help from the Vive |
| the others | one script or one library file each |
| `expected_shares.json` | what a rig without faults reaches in the simulation; shown in the report. Made by `make_expected_shares.py` |

Tests on our own real recordings are skipped on other computers. With ROS installed, put `PYTHONPATH= ` in front of `python`.
