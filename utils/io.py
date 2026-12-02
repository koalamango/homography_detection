"""
Author: Jessie Wang

Shared image I/O and serialization utilities.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def load_image_bgr(path: str | Path) -> np.ndarray:
    """Load an image from disk in BGR format, raising a clear error if missing."""
    img_path = Path(path)
    image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image at: {img_path}")
    return image


def to_grayscale(image_bgr: np.ndarray) -> np.ndarray:
    """Convert a BGR image to 8-bit grayscale if needed."""
    if image_bgr.ndim == 2:
        return image_bgr
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)


def save_json(payload: dict[str, object], output_path: str | Path) -> Path:
    """Write a dictionary to a formatted JSON file, creating parent dirs."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return dest
