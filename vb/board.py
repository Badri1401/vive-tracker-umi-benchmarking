"""The ChArUco calibration board: how to make it and how to find its corners. SPEC 5.2 and 5.3.

Every script takes board corners only from find_board_corners(). cv2.aruco.CharucoDetector of
OpenCV 4.12 alone returns corners that are +0.49 px off in x and y (checks/charuco_half_pixel.txt);
cv2.cornerSubPix afterwards removes this.
"""
from typing import Optional

import cv2
import numpy as np

REFINE_WINDOW_PX = 5      # half width of the cornerSubPix window
REFINE_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)


def make_board(square_mm: float, marker_mm: float, squares_x: int = 8, squares_y: int = 6,
               dictionary: str = "DICT_5X5_100", legacy: bool = False) -> "cv2.aruco.CharucoBoard":
    """The OpenCV board with sizes in metres. The defaults are the A3 and A4 prints."""
    code = getattr(cv2.aruco, dictionary, None)
    if not dictionary.startswith("DICT_") or code is None:
        raise ValueError(f"{dictionary} is not an OpenCV dictionary name")
    board = cv2.aruco.CharucoBoard((squares_x, squares_y), square_mm / 1000, marker_mm / 1000,
                                   cv2.aruco.getPredefinedDictionary(code))
    board.setLegacyPattern(legacy)
    return board


def refine_window(points: np.ndarray) -> int:
    """5 px, but at most a third of the smallest distance between two corners in the picture, so
    that the window never reaches a neighbouring corner."""
    if len(points) < 2:
        return REFINE_WINDOW_PX
    d = np.linalg.norm(points[:, None] - points[None], axis=2)
    np.fill_diagonal(d, np.inf)
    return int(np.clip(d.min() // 3, 1, REFINE_WINDOW_PX))


def find_board_corners(detector: "cv2.aruco.CharucoDetector", gray: np.ndarray) -> Optional[tuple]:
    """(ids (n,), pixels (n, 2) float64) of the board corners in a grey picture, or None."""
    corners, ids, _, _ = detector.detectBoard(gray)
    if ids is None or not len(ids):
        return None
    points = corners.reshape(-1, 1, 2).astype(np.float32).copy()
    window = refine_window(points.reshape(-1, 2))
    cv2.cornerSubPix(gray, points, (window, window), (-1, -1), REFINE_CRITERIA)
    return ids.ravel().astype(int), points.reshape(-1, 2).astype(np.float64)
