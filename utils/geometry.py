"""
Author: Jessie Wang

Shared geometric helpers for corner projection and polygon validation.
"""

from __future__ import annotations

import cv2
import numpy as np


def polygon_area(corners: np.ndarray) -> float:
    """Compute signed area of a 2D polygon via the shoelace formula."""
    pts = corners.reshape(-1, 2)
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def is_convex_quad(corners: np.ndarray) -> bool:
    """Return True if the 4 corners form a strictly convex quadrilateral."""
    pts = corners.reshape(4, 2)
    signs: list[bool] = []
    for i in range(4):
        p0 = pts[i]
        p1 = pts[(i + 1) % 4]
        p2 = pts[(i + 2) % 4]
        cross = float(
            (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
        )
        if abs(cross) < 1e-6:
            return False
        signs.append(cross > 0)
    return all(signs) or not any(signs)


def transform_corners(local_corners: np.ndarray, homography: np.ndarray) -> np.ndarray:
    """Project (4, 2) local template corners into query coordinates via H."""
    pts = local_corners.astype(np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, homography).reshape(4, 2)
