"""
Author: Jessie Wang

Pipeline orchestrator, per-query API, and CLI entrypoint for object detection.
"""

from __future__ import annotations

import argparse
import time
import tracemalloc
from dataclasses import replace
from pathlib import Path

import numpy as np

from baseline.features import create_feature_extractor
from baseline.templates import load_training_templates
from utils.config import (
    DEFAULT_QUERY_IMAGES,
    DEFAULT_TRAIN_IMAGE,
    KNOWN_PRESENT_OBJECTS,
    LEVEL_PRESETS,
    TRAIN_OBJECT_ROIS,
)
from utils.io import load_image_bgr, save_json
from utils.types import (
    FeatureSet,
    HomographyResult,
    MatchResult,
    ObjectDetection,
    ObjectROI,
    ObjectTemplate,
    PipelineConfig,
    QueryDetectionOutput,
)
from utils.visualize import (
    render_detection_overlay,
    render_object_matches,
    render_query_keypoints,
    render_template_keypoints,
    render_training_rois,
)


def _match_features_placeholder(
    template_features: FeatureSet,
    query_features: FeatureSet,
    config: PipelineConfig,
) -> MatchResult:
    """In progress: waiting on Part 2 (feature matching & outlier rejection)."""
    return MatchResult(raw_match_count=0, good_matches=(), matching_time_ms=0.0)


def _estimate_homography_placeholder(
    template_features: FeatureSet,
    query_features: FeatureSet,
    matches: MatchResult,
    config: PipelineConfig,
) -> HomographyResult:
    """In progress: waiting on Part 4 (homography estimation)."""
    return HomographyResult(
        matrix=None,
        inlier_mask=None,
        inlier_count=0,
        inlier_ratio=0.0,
        is_valid=False,
        rejection_reason="in_progress_waiting_for_parts_2_and_4",
    )


def _project_and_validate_placeholder(
    template: ObjectTemplate,
    homography: HomographyResult,
    query_shape: tuple[int, int],
    config: PipelineConfig,
) -> HomographyResult:
    """In progress: waiting on Part 4 (bounding-box projection)."""
    return homography


class HomographyObjectDetector:
    """Reusable pipeline orchestrator caching template features for a config."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        train_image_path: str | Path = DEFAULT_TRAIN_IMAGE,
        rois: tuple[ObjectROI, ...] = TRAIN_OBJECT_ROIS,
    ) -> None:
        self.config = config or LEVEL_PRESETS["level1_orb"]
        self.templates: list[ObjectTemplate] = load_training_templates(
            train_image_path=train_image_path,
            rois=rois,
        )
        self._tmpl_extractor = create_feature_extractor(
            method=self.config.feature_method,
            is_query=False,
            **self.config.feature_params,
        )
        self._query_extractor = create_feature_extractor(
            method=self.config.feature_method,
            is_query=True,
            **self.config.feature_params,
        )
        self._template_features: dict[str, FeatureSet] = {
            tmpl.name: self._tmpl_extractor.extract(tmpl.image_bgr, mask=tmpl.mask)
            for tmpl in self.templates
        }

    def detect(
        self,
        query_image: str | Path | np.ndarray,
        target_objects: tuple[str, ...] | None = None,
    ) -> QueryDetectionOutput:
        """Run feature extraction, matching, homography, and projection on a query image."""
        if isinstance(query_image, np.ndarray):
            query_bgr = query_image
            query_label = "<ndarray>"
        else:
            query_bgr = load_image_bgr(query_image)
            query_label = str(query_image)

        qh, qw = query_bgr.shape[:2]
        active_names = set(target_objects) if target_objects is not None else None

        tracemalloc.start()
        t_start = time.perf_counter()

        query_features = self._query_extractor.extract(query_bgr)
        detections: dict[str, ObjectDetection] = {}

        for tmpl in self.templates:
            if active_names is not None and tmpl.name not in active_names:
                continue
            tmpl_feats = self._template_features[tmpl.name]
            matches = _match_features_placeholder(tmpl_feats, query_features, self.config)
            raw_homography = _estimate_homography_placeholder(
                tmpl_feats, query_features, matches, self.config
            )
            validated = _project_and_validate_placeholder(
                tmpl, raw_homography, (qh, qw), self.config
            )
            detections[tmpl.name] = ObjectDetection(
                name=tmpl.name,
                detected=validated.is_valid,
                corners_xy=validated.projected_corners,
                template_features=tmpl_feats,
                matches=matches,
                homography=validated,
            )

        total_ms = (time.perf_counter() - t_start) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        return QueryDetectionOutput(
            query_path=query_label,
            query_shape=(qh, qw),
            config=self.config,
            detections=detections,
            query_features=query_features,
            total_time_ms=total_ms,
            peak_memory_kb=peak_bytes / 1024.0,
        )


def detect_objects(
    query_image: str | Path | np.ndarray,
    config: PipelineConfig | None = None,
    train_image_path: str | Path = DEFAULT_TRAIN_IMAGE,
    target_objects: tuple[str, ...] | None = None,
) -> QueryDetectionOutput:
    """Single-call library entrypoint returning full detection telemetry."""
    detector = HomographyObjectDetector(
        config=config,
        train_image_path=train_image_path,
    )
    return detector.detect(query_image, target_objects=target_objects)


def _detect_query_corners(
    query_image: str | Path | np.ndarray,
    target_objects: tuple[str, ...],
    config: PipelineConfig | None = None,
) -> dict[str, list[list[float]] | None]:
    """Run detection for known present objects and return {name: [[x, y], ...]}."""
    cfg = config or LEVEL_PRESETS["level1_orb"]
    output = detect_objects(query_image, config=cfg, target_objects=target_objects)
    return output.corners_dict()


def detect_query_1(
    query_image: str | Path | np.ndarray,
    config: PipelineConfig | None = None,
) -> dict[str, list[list[float]] | None]:
    """Detect objects present in Query 1 and return their 4 corner coordinates."""
    return _detect_query_corners(
        query_image=query_image,
        target_objects=KNOWN_PRESENT_OBJECTS["img_query_1"],
        config=config,
    )


def detect_query_2(
    query_image: str | Path | np.ndarray,
    config: PipelineConfig | None = None,
) -> dict[str, list[list[float]] | None]:
    """Detect objects present in Query 2 and return their 4 corner coordinates."""
    return _detect_query_corners(
        query_image=query_image,
        target_objects=KNOWN_PRESENT_OBJECTS["img_query_2"],
        config=config,
    )


def detect_query_3(
    query_image: str | Path | np.ndarray,
    config: PipelineConfig | None = None,
) -> dict[str, list[list[float]] | None]:
    """Detect all 4 objects in Query 3 and return their 4 corner coordinates."""
    return _detect_query_corners(
        query_image=query_image,
        target_objects=KNOWN_PRESENT_OBJECTS["img_query_3"],
        config=config,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect the 4 known training objects in query images via homography.",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(LEVEL_PRESETS.keys()),
        default="level1_orb",
        help="Pipeline preset covering feature detection levels.",
    )
    parser.add_argument(
        "--query",
        type=Path,
        nargs="*",
        default=list(DEFAULT_QUERY_IMAGES),
        help="One or more query image paths (defaults to all 3 dataset queries).",
    )
    parser.add_argument(
        "--homography",
        choices=["ransac", "usac_default", "magsac", "lmeds"],
        default=None,
        help="Optional override for robust homography estimator.",
    )
    parser.add_argument(
        "--cross-check",
        action="store_true",
        help="Enable symmetric mutual nearest-neighbour matching filter.",
    )
    parser.add_argument(
        "--known-present",
        action="store_true",
        help="Restrict evaluation per query to KNOWN_PRESENT_OBJECTS.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory for JSON corner coordinates and Matplotlib plots.",
    )
    parser.add_argument(
        "--save-matches",
        action="store_true",
        help="Also save per-object correspondence visualisations.",
    )
    parser.add_argument(
        "--save-train-rois",
        action="store_true",
        help="Save training image overlay showing the 4 reference ROI boxes.",
    )
    parser.add_argument(
        "--save-keypoints",
        action="store_true",
        help="Save detected keypoint visualisations for templates and queries.",
    )
    parser.add_argument(
        "--color-by-object",
        action="store_true",
        help="Use distinct colours per object instead of uniform green boxes.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = LEVEL_PRESETS[args.preset]
    if args.homography is not None:
        config = replace(config, homography_method=args.homography)
    if args.cross_check:
        config = replace(config, use_cross_check=True)

    detector = HomographyObjectDetector(config=config)
    summary: dict[str, object] = {}

    if args.save_train_rois:
        render_training_rois(
            detector.templates,
            save_path=args.output_dir / args.preset / "train_rois.png",
        )
    if args.save_keypoints:
        render_template_keypoints(
            detector.templates,
            detector._template_features,
            config.feature_method,
            save_path=args.output_dir / args.preset / "train_keypoints.png",
        )

    for query_path in args.query:
        q_name = Path(query_path).stem
        targets = KNOWN_PRESENT_OBJECTS.get(q_name) if args.known_present else None
        result = detector.detect(query_path, target_objects=targets)
        print(
            f"\n[{args.preset}] {q_name} "
            f"({result.total_time_ms:.1f} ms, peak {result.peak_memory_kb:.1f} KB):"
        )
        for obj_name, det in result.detections.items():
            if det.detected and det.corners_xy is not None:
                print(
                    f"  - {obj_name:18s}: DETECTED | "
                    f"good={det.matches.good_count:3d} inliers={det.homography.inlier_count:3d} "
                    f"({det.homography.inlier_ratio:.2f}) | corners={det.corners_xy.round(1).tolist()}"
                )
            else:
                print(
                    f"  - {obj_name:18s}: ABSENT   | "
                    f"good={det.matches.good_count:3d} inliers={det.homography.inlier_count:3d} "
                    f"reason={det.homography.rejection_reason}"
                )

        overlay_path = args.output_dir / args.preset / f"{q_name}_overlay.png"
        render_detection_overlay(
            result,
            save_path=overlay_path,
            color_by_object=args.color_by_object,
        )

        if args.save_keypoints:
            kps_path = args.output_dir / args.preset / f"{q_name}_keypoints.png"
            render_query_keypoints(result, save_path=kps_path)

        if args.save_matches:
            for tmpl in detector.templates:
                match_path = args.output_dir / args.preset / f"{q_name}_{tmpl.name}_matches.png"
                render_object_matches(tmpl, result, save_path=match_path)

        summary[q_name] = {
            "total_time_ms": round(result.total_time_ms, 2),
            "peak_memory_kb": round(result.peak_memory_kb, 2),
            "corners": result.corners_dict(),
        }

    json_path = save_json(summary, args.output_dir / args.preset / "detections.json")
    print(f"\nSaved outputs to {json_path.parent}")


if __name__ == "__main__":
    main()
