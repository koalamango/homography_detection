"""
Author: Jessie Wang

Dataset paths, training object ROIs, and preset pipeline configurations.
"""

from __future__ import annotations

from pathlib import Path

from utils.types import ObjectROI, PipelineConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = (
    PROJECT_ROOT / "data" / "dataset"
    if (PROJECT_ROOT / "data" / "dataset" / "img_train.jpg").exists()
    else PROJECT_ROOT / "data"
)
DEFAULT_TRAIN_IMAGE = DATASET_DIR / "img_train.jpg"
DEFAULT_QUERY_IMAGES = (
    DATASET_DIR / "img_query_1.jpg",
    DATASET_DIR / "img_query_2.jpg",
    DATASET_DIR / "img_query_3.jpg",
)

# Ground-truth object presence per query image (used both for evaluation and
# optional 'assume you know present objects' mode per EPM102-CW2-Desc.png).
KNOWN_PRESENT_OBJECTS: dict[str, tuple[str, ...]] = {
    "img_query_1": ("airpods_case",),
    "img_query_2": ("vitamin_c", "airpods_case"),
    "img_query_3": ("vitamin_c", "artclass_compact", "airpods_case", "switch_controller"),
}

# Tightly annotated object regions in data/img_train.jpg (944 x 740).
# The Nintendo Switch controller includes a polygon mask so the adjacent
# SpongeBob AirPods case is excluded from its template features.
TRAIN_OBJECT_ROIS: tuple[ObjectROI, ...] = (
    ObjectROI(
        name="vitamin_c",
        bbox=(72, 56, 265, 342),
    ),
    ObjectROI(
        name="artclass_compact",
        bbox=(58, 428, 320, 688),
    ),
    ObjectROI(
        name="airpods_case",
        bbox=(398, 490, 602, 704),
    ),
    ObjectROI(
        name="switch_controller",
        bbox=(318, 38, 899, 622),
        polygon=(
            (555, 38),
            (685, 50),
            (899, 285),
            (875, 445),
            (765, 610),
            (635, 622),
            (605, 455),
            (485, 305),
            (325, 305),
            (318, 225),
            (455, 85),
        ),
    ),
)

# Preset configurations for benchmarking.
# Part 1 registers Level 1 (ORB, AKAZE, SIFT). Members 2 & 3 can add Level 2 & Level 3 presets here.
LEVEL_PRESETS: dict[str, PipelineConfig] = {
    "level1_orb": PipelineConfig(
        feature_method="orb",
        matcher_type="bf",
        ratio_thresh=0.78,
        min_inliers=12,
        feature_params={"nfeatures": 3000, "fastThreshold": 12},
    ),
    "level1_akaze": PipelineConfig(
        feature_method="akaze",
        matcher_type="bf",
        ratio_thresh=0.78,
        min_inliers=10,
        feature_params={"threshold": 0.0005},
    ),
    "level1_sift": PipelineConfig(
        feature_method="sift",
        matcher_type="bf",
        ratio_thresh=0.75,
        min_inliers=10,
        feature_params={"nfeatures": 0, "contrastThreshold": 0.03},
    ),
}
