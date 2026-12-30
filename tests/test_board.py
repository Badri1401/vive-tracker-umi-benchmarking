"""vb/board.py: board corners in pixel-centre coordinates, against a drawn board with known truth."""
import cv2
import numpy as np
import pytest

from vb.board import find_board_corners, make_board, refine_window

BOARD = make_board(30.0, 22.0)
S = 60                                                      # pixels per square of the large drawing
VIEWS = {"straight": [[70.3, 0, 120.2], [0, 70.3, 110.7], [0, 0, 1]],     # board squares -> picture
         "turned 20 deg": [[62, -22, 230.0], [22, 62, 90], [0, 0, 1]],
         "tilted": [[80, 6, 130.0], [-4, 70, 120], [0.02, 0.03, 1]],
         "small": [[24, 2, 300.0], [-2, 24, 250], [0, 0, 1]]}


def draw(H: np.ndarray, size=(900, 700), ss=6) -> np.ndarray:
    """Pixel centres at whole numbers: drawn `ss` times larger and averaged down."""
    big = BOARD.generateImage((8 * S, 6 * S), marginSize=0)
    up = np.array([[ss, 0, (ss - 1) / 2], [0, ss, (ss - 1) / 2], [0, 0, 1.0]])
    of_big = np.array([[1 / S, 0, 0.5 / S], [0, 1 / S, 0.5 / S], [0, 0, 1.0]])
    large = cv2.warpPerspective(big, up @ H @ of_big, (size[0] * ss, size[1] * ss), borderValue=255)
    img = cv2.GaussianBlur(cv2.resize(large, size, interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 0.8)
    noise = np.random.default_rng(1).normal(0, 1.5, img.shape)
    return np.clip(img * 0.6 + 30 + noise, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("name", list(VIEWS))
def test_corners_are_in_pixel_centre_coordinates(name):
    H = np.array(VIEWS[name], float)
    squares = BOARD.getChessboardCorners()[:, :2] / 0.030
    q = np.c_[squares, np.ones(len(squares))] @ H.T
    truth = q[:, :2] / q[:, 2:]
    ids, px = find_board_corners(cv2.aruco.CharucoDetector(BOARD), draw(H))
    assert px.dtype == np.float64 and px.shape == (len(ids), 2) and len(ids) >= 30
    off = px - truth[ids]
    assert np.abs(off.mean(0)).max() < 0.05, off.mean(0)
    assert np.linalg.norm(off, axis=1).max() < 0.3


def test_no_board_gives_none():
    assert find_board_corners(cv2.aruco.CharucoDetector(BOARD), np.full((400, 600), 128, np.uint8)) is None


def test_window_stays_clear_of_the_neighbour():
    assert refine_window(np.array([[0, 0], [100, 0]], float)) == 5
    assert refine_window(np.array([[0, 0], [12, 0], [50, 0]], float)) == 4
    assert refine_window(np.array([[0, 0]], float)) == 5


def test_board_choices():
    b = make_board(40.0, 30.0, 10, 7, "DICT_4X4_50", True)
    assert b.getChessboardSize() == (10, 7) and b.getSquareLength() == pytest.approx(0.040)
    assert b.getLegacyPattern()
    with pytest.raises(ValueError):
        make_board(30, 22, dictionary="nonsense")
