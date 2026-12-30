"""compare.py: the faults of SPEC 6 that refuse a take."""
import pytest

from test_compare import calib_and_task, run


def stop_of(capsys, tmp_path, stand, takes, name="out") -> str:
    code, rows, page = run(tmp_path, stand, takes, name)
    assert code == 2 and page is None and not (tmp_path / name / "poses.csv").exists()
    err = capsys.readouterr().err
    return err[err.rindex("STOP [") + 6:].split("]")[0]


@pytest.mark.parametrize("fault,code", [("home_moved", "home_moved"), ("no_end_home", "home_missing"),
                                        ("camera_moved", "camera_moved"), ("station_moved", "world_moved"),
                                        ("station_pushed", "world_moved"), ("mixed_stereo", "mixed_inputs"),
                                        ("cad_layout", "mixed_inputs"), ("factory", "calibration_not_own"),
                                        ("no_board", "board_missing")])
def test_stops(tmp_path, capsys, fault, code):
    stand, take = calib_and_task(tmp_path, faults=(fault,))
    assert stop_of(capsys, tmp_path, stand, [take]) == code
