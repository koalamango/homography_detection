"""
Author: Jessie Wang

Training template loading, ROI cropping, and polygon mask generation.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from utils.config import DEFAULT_TRAIN_IMAGE, TRAIN_OBJECT_ROIS
from utils.io import load_image_bgr
from utils.types import ObjectROI, ObjectTemplate


def build_object_template(train_bgr: np.ndarray, roi: ObjectROI) -> ObjectTemplate:
    """Crop an object ROI from the training image and build an optional mask.

    Args:
        train_bgr: Training image in BGR format.
        roi: Object bounding box and optional polygon mask coordinates.

    Returns:
        Prepared ``ObjectTemplate`` with the cropped BGR patch and binary mask.
    """
    height, width = train_bgr.shape[:2]
    x1, y1, x2, y2 = roi.bbox

    # Clamp ROI coordinates to the training image bounds.
    x1_clamped, y1_clamped = max(0, x1), max(0, y1)
    x2_clamped, y2_clamped = min(width, x2), min(height, y2)
    crop = train_bgr[y1_clamped:y2_clamped, x1_clamped:x2_clamped].copy()

    mask: np.ndarray | None = None
    if roi.polygon is not None:
        mask = np.zeros((y2_clamped - y1_clamped, x2_clamped - x1_clamped), dtype=np.uint8)
        local_polygon = np.array(
            [(px - x1_clamped, py - y1_clamped) for px, py in roi.polygon],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [local_polygon], 255)

    return ObjectTemplate(roi=roi, image_bgr=crop, mask=mask)


def load_training_templates(
    train_image_path: str | Path = DEFAULT_TRAIN_IMAGE,
    rois: tuple[ObjectROI, ...] = TRAIN_OBJECT_ROIS,
) -> list[ObjectTemplate]:
    """Load the training image and extract templates for all configured ROIs.

    Args:
        train_image_path: Path to the reference training image.
        rois: Ordered tuple of object ROI definitions.

    Returns:
        List of ``ObjectTemplate`` instances matching ``rois``.
    """
    train_bgr = load_image_bgr(train_image_path)
    return [build_object_template(train_bgr, roi) for roi in rois]
