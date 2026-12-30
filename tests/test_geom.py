"""vb.geom against hand-written numbers and scipy."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from vb import geom


def rz(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def test_make_inv_point():
    T = geom.make(rz(90), [1, 2, 3])
    # p_A = T_A_B p_B: the x axis of B points to y of A
    assert np.allclose(T @ [1, 0, 0, 1], [1, 3, 3, 1])
    assert np.allclose(geom.inv(T) @ [1, 3, 3, 1], [1, 0, 0, 1])
    assert np.allclose(geom.make(np.eye(3), 0), np.eye(4))


def test_quaternions_against_scipy():
    for rot in Rotation.random(30, random_state=1):
        q = geom.quat_from_R(rot.as_matrix())
        assert q[3] >= 0 and np.allclose(np.abs(q @ rot.as_quat()), 1)
        assert np.allclose(geom.R_from_quat(rot.as_quat()), rot.as_matrix())
        assert np.allclose(geom.exp_so3(geom.log_so3(rot.as_matrix())), rot.as_matrix())
    # x, y, z, w order: a quarter turn about z
    assert np.allclose(geom.R_from_quat([0, 0, np.sqrt(.5), np.sqrt(.5)]), rz(90))


def test_yup_to_zup():
    assert np.allclose(geom.YUP_TO_ZUP @ [0, 1, 0], [0, 0, 1])     # up stays up
    assert np.allclose(geom.YUP_TO_ZUP @ [1, 0, 0], [1, 0, 0])
    assert np.allclose(geom.YUP_TO_ZUP @ [0, 0, 1], [0, -1, 0])
    assert np.isclose(np.linalg.det(geom.YUP_TO_ZUP), 1)


def test_pose_error_and_mean():
    A = geom.make(rz(10), [1, 0, 0])
    B = geom.make(rz(40), [1, 0.3, 0.4])
    d, a = geom.pose_error(A, B)
    assert d == pytest.approx(0.5) and a == pytest.approx(np.radians(30))
    M = geom.mean_pose([geom.make(rz(10), [0, 0, 0]), geom.make(rz(30), [2, 0, 0])])
    assert np.allclose(M, geom.make(rz(20), [1, 0, 0]))
    W = geom.mean_pose([geom.make(rz(0), [0, 0, 0]), geom.make(rz(0), [4, 0, 0])], weights=[3, 1])
    assert np.allclose(W[:3, 3], [1, 0, 0])
    with pytest.raises(ValueError):
        geom.mean_pose([])


def test_interp():
    t = np.array([0.0, 10, 20, 50])
    T = np.array([geom.make(rz(a), [x, 0, 0]) for a, x in ((0, 0), (20, 1), (40, 2), (50, 5))])
    ok = np.array([True, True, True, True])
    out, good = geom.interp_poses(t, T, ok, [-1, 0, 5, 20, 35, 50, 51], max_gap=12)
    assert good.tolist() == [False, True, True, True, False, True, False]
    assert np.allclose(out[2], geom.make(rz(10), [0.5, 0, 0]))
    assert np.isnan(out[4]).all()
    ok[1] = False
    _, good = geom.interp_poses(t, T, ok, [5, 10, 15, 20], max_gap=12)
    assert good.tolist() == [False, False, False, True]
    assert not geom.interp_poses([], np.zeros((0, 4, 4)), [], [1.0], 1)[1].any()


def test_turn_between():
    t = np.arange(0, 1.0, 0.004)
    T = np.array([geom.make(rz(90 * s), 0) for s in t])
    T[100] = np.nan
    speed = geom.turn_between(t, T, [0.1, 0.399, 0.9], [0.133, 0.432, 1.2])
    assert speed[0] == pytest.approx(np.radians(90), rel=1e-6)
    assert np.isnan(speed[1]) and np.isnan(speed[2])   # needs a missing pose; outside the log
