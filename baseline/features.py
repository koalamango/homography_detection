"""
Author: Jessie Wang

Baseline feature extraction (Level 1 detectors: ORB, AKAZE, and SIFT).

Higher-level feature extractors (e.g., RootSIFT, ASIFT) can implement
``FeatureExtractor`` and register in ``create_feature_extractor()``.
"""

from __future__ import annotations

import time
from typing import Protocol

import cv2
import numpy as np

from utils.io import to_grayscale
from utils.types import FeatureMethod, FeatureSet

BINARY_METHODS: tuple[FeatureMethod, ...] = ("orb", "akaze", "aorb")


class FeatureExtractor(Protocol):
    """Interface implemented by all feature detector/descriptor extractors."""

    def extract(
        self,
        image_bgr: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> FeatureSet:
        """Detect keypoints and compute descriptors on a BGR image.

        Args:
            image_bgr: Input image in BGR format.
            mask: Optional binary mask restricting detection to foreground pixels.

        Returns:
            Extracted keypoints, descriptors, and extraction timing.
        """


def _build_orb(params: dict[str, object]) -> cv2.Feature2D:
    """Create a configured OpenCV ORB detector."""
    return cv2.ORB_create(
        nfeatures=int(params.get("nfeatures", 3000)),
        scaleFactor=float(params.get("scaleFactor", 1.2)),
        nlevels=int(params.get("nlevels", 8)),
        fastThreshold=int(params.get("fastThreshold", 12)),
    )


def _build_akaze(params: dict[str, object]) -> cv2.Feature2D:
    """Create a configured OpenCV AKAZE detector."""
    if not hasattr(cv2, "AKAZE_create"):
        raise RuntimeError(
            f"AKAZE_create is unavailable in OpenCV {cv2.__version__}. Use 'orb' or 'sift'."
        )
    return cv2.AKAZE_create(threshold=float(params.get("threshold", 0.0005)))


def _build_sift(params: dict[str, object]) -> cv2.Feature2D:
    """Create a configured OpenCV SIFT detector."""
    return cv2.SIFT_create(
        nfeatures=int(params.get("nfeatures", 0)),
        nOctaveLayers=int(params.get("nOctaveLayers", 3)),
        contrastThreshold=float(params.get("contrastThreshold", 0.03)),
        edgeThreshold=float(params.get("edgeThreshold", 10.0)),
        sigma=float(params.get("sigma", 1.6)),
    )


class OpenCVFeatureExtractor:
    """Wrapper around OpenCV ``Feature2D`` detectors for baseline extraction."""

    def __init__(
        self,
        method: FeatureMethod = "orb",
        is_query: bool = False,
        **params: object,
    ) -> None:
        """Initialize an OpenCV feature extractor.

        Args:
            method: Feature detector/descriptor identifier.
            is_query: Whether extraction runs on a query image rather than a template.
            **params: Detector-specific keyword hyperparameters.
        """
        self.method = method
        self.is_query = is_query
        self.is_binary = method in BINARY_METHODS
        self._detector = self._build_detector(method, params)

    @staticmethod
    def _build_detector(
        method: FeatureMethod,
        params: dict[str, object],
    ) -> cv2.Feature2D:
        """Instantiate the requested OpenCV detector."""
        if method == "orb":
            return _build_orb(params)
        if method == "akaze":
            return _build_akaze(params)
        if method == "sift":
            return _build_sift(params)
        if method in ("rootsift", "asift", "aorb"):
            raise NotImplementedError(f"Feature method '{method}' is not implemented yet.")
        raise ValueError(f"Unsupported feature method: {method}")

    def extract(
        self,
        image_bgr: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> FeatureSet:
        """Detect keypoints and compute descriptors on a BGR image.

        Args:
            image_bgr: Input image in BGR format.
            mask: Optional binary mask restricting detection to foreground pixels.

        Returns:
            ``FeatureSet`` containing keypoints, descriptors, and elapsed time.
        """
        gray = to_grayscale(image_bgr)
        t_start = time.perf_counter()
        keypoints, descriptors = self._detector.detectAndCompute(gray, mask)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        return FeatureSet(
            keypoints=tuple(keypoints),
            descriptors=descriptors,
            is_binary=self.is_binary,
            extraction_time_ms=elapsed_ms,
        )


def create_feature_extractor(
    method: FeatureMethod,
    is_query: bool = False,
    **params: object,
) -> FeatureExtractor:
    """Create a configured ``FeatureExtractor`` for the given method.

    Args:
        method: Feature detector/descriptor identifier.
        is_query: Whether extraction runs on a query image rather than a template.
        **params: Detector-specific keyword hyperparameters.

    Returns:
        Configured ``FeatureExtractor`` instance.

    Raises:
        NotImplementedError: If ``method`` has not been implemented yet.
        ValueError: If ``method`` is unknown.
    """
    if method == "asift_aug":
        raise NotImplementedError("Feature method 'asift_aug' is not implemented yet.")
    return OpenCVFeatureExtractor(method=method, is_query=is_query, **params)
