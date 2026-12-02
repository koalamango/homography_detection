"""
Author: Jessie Wang

Shared data contracts and interfaces across pipeline stages.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

FeatureMethod = Literal["orb", "akaze", "sift", "rootsift", "asift", "asift_aug", "aorb"]
MatcherType = Literal["bf", "flann"]
HomographyMethod = Literal["ransac", "usac_default", "magsac", "lmeds"]


@dataclass(frozen=True)
class ObjectROI:
    """Known object region in the training image.

    Attributes:
        name: Canonical object identifier.
        bbox: Bounding box in training image coordinates as (x1, y1, x2, y2).
        polygon: Optional polygon vertices [(x, y), ...] in full training image
            coordinates used to build a foreground mask and prevent adjacent
            objects from leaking keypoints into this template.
    """

    name: str
    bbox: tuple[int, int, int, int]
    polygon: tuple[tuple[int, int], ...] | None = None

    @property
    def corners_train(self) -> np.ndarray:
        """Return (4, 2) float32 corners in [TL, TR, BR, BL] order."""
        x1, y1, x2, y2 = self.bbox
        return np.array(
            [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
            dtype=np.float32,
        )


@dataclass
class ObjectTemplate:
    """Loaded training template crop and metadata for one known object."""

    roi: ObjectROI
    image_bgr: np.ndarray
    mask: np.ndarray | None = None

    @property
    def name(self) -> str:
        """Canonical object identifier."""
        return self.roi.name

    @property
    def local_corners(self) -> np.ndarray:
        """Return (4, 2) float32 corners in local template crop coordinates."""
        h, w = self.image_bgr.shape[:2]
        return np.array(
            [[0, 0], [w, 0], [w, h], [0, h]],
            dtype=np.float32,
        )


@dataclass
class FeatureSet:
    """Extracted keypoints and descriptors for a template or query image."""

    keypoints: tuple[cv2.KeyPoint, ...]
    descriptors: np.ndarray | None
    is_binary: bool
    extraction_time_ms: float = 0.0

    @property
    def count(self) -> int:
        """Number of detected keypoints."""
        return len(self.keypoints)


@dataclass
class MatchResult:
    """Filtered correspondences between template and query features."""

    raw_match_count: int
    good_matches: tuple[cv2.DMatch, ...]
    matching_time_ms: float = 0.0

    @property
    def good_count(self) -> int:
        """Number of matches surviving descriptor-level filtering."""
        return len(self.good_matches)


@dataclass
class HomographyResult:
    """Estimated homography, inliers, and validation outcome."""

    matrix: np.ndarray | None
    inlier_mask: np.ndarray | None
    inlier_count: int
    inlier_ratio: float
    projected_corners: np.ndarray | None = None
    is_valid: bool = False
    used_affine_fallback: bool = False
    rejection_reason: str | None = None
    estimation_time_ms: float = 0.0


@dataclass
class ObjectDetection:
    """Per-object detection output and diagnostic telemetry."""

    name: str
    detected: bool
    corners_xy: np.ndarray | None
    template_features: FeatureSet
    matches: MatchResult
    homography: HomographyResult


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration controlling all stages of the detection pipeline."""

    feature_method: FeatureMethod = "sift"
    matcher_type: MatcherType = "bf"
    ratio_thresh: float = 0.75
    use_cross_check: bool = False
    deduplicate_matches: bool = False
    homography_method: HomographyMethod = "ransac"
    ransac_reproj_thresh: float = 4.0
    max_iters: int = 2000
    confidence: float = 0.995
    allow_affine_fallback: bool = False
    min_inliers: int = 10
    min_inlier_ratio: float = 0.15
    min_area_ratio: float = 0.08
    max_area_ratio: float = 4.5
    max_outside_fraction: float = 0.35
    feature_params: dict[str, object] = field(default_factory=dict)


@dataclass
class QueryDetectionOutput:
    """Full pipeline output for one query image."""

    query_path: str
    query_shape: tuple[int, int]
    config: PipelineConfig
    detections: dict[str, ObjectDetection]
    query_features: FeatureSet
    total_time_ms: float
    peak_memory_kb: float

    def corners_dict(self) -> dict[str, list[list[float]] | None]:
        """Return {object_name: [[x, y], ...] or None} for JSON/evaluation."""
        return {
            name: (
                np.round(det.corners_xy, 2).tolist()
                if det.detected and det.corners_xy is not None
                else None
            )
            for name, det in self.detections.items()
        }
