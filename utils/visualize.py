"""
Author: Jessie Wang

Matplotlib visualisations for bounding-box overlays and match diagnostics.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

from utils.config import DEFAULT_TRAIN_IMAGE
from utils.io import load_image_bgr
from utils.types import FeatureSet, ObjectTemplate, QueryDetectionOutput

DEFAULT_BOX_COLOR = "#00E676"

OBJECT_COLORS: dict[str, str] = {
    "vitamin_c": "#FF6B35",
    "artclass_compact": "#F7B801",
    "airpods_case": "#00A8E8",
    "switch_controller": "#2EC4B6",
}


def render_training_rois(
    templates: list[ObjectTemplate],
    train_image_path: str | Path = DEFAULT_TRAIN_IMAGE,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Draw the 4 known bounding boxes (and optional polygon masks) on img_train."""
    train_rgb = cv2.cvtColor(load_image_bgr(train_image_path), cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.imshow(train_rgb)

    for tmpl in templates:
        corners = tmpl.roi.corners_train
        poly = Polygon(
            corners,
            closed=True,
            fill=False,
            edgecolor=DEFAULT_BOX_COLOR,
            linewidth=2.5,
        )
        ax.add_patch(poly)
        if tmpl.roi.polygon is not None:
            mask_poly = Polygon(
                np.array(tmpl.roi.polygon, dtype=np.float32),
                closed=True,
                fill=False,
                edgecolor="#00A8E8",
                linewidth=1.5,
                linestyle="--",
            )
            ax.add_patch(mask_poly)
        cx, cy = corners.mean(axis=0)
        ax.text(
            cx,
            cy,
            tmpl.name,
            color="black",
            fontsize=9,
            fontweight="bold",
            ha="center",
            va="center",
            bbox={"facecolor": DEFAULT_BOX_COLOR, "alpha": 0.85, "pad": 3, "edgecolor": "none"},
        )

    ax.set_title("Training Image Reference Bounding Boxes (4 Known Objects)", fontsize=12, fontweight="bold")
    ax.axis("off")
    fig.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return fig


def render_detection_overlay(
    output: QueryDetectionOutput,
    save_path: str | Path | None = None,
    show: bool = False,
    color_by_object: bool = False,
) -> plt.Figure:
    """Draw projected bounding boxes for all detected objects on the query image."""
    query_rgb = cv2.cvtColor(load_image_bgr(output.query_path), cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.imshow(query_rgb)

    detected_names = []
    for name, det in output.detections.items():
        if not det.detected or det.corners_xy is None:
            continue
        detected_names.append(name)
        color = OBJECT_COLORS.get(name, DEFAULT_BOX_COLOR) if color_by_object else DEFAULT_BOX_COLOR
        text_color = "white" if color_by_object else "black"
        poly = Polygon(
            det.corners_xy,
            closed=True,
            fill=False,
            edgecolor=color,
            linewidth=2.5,
        )
        ax.add_patch(poly)
        cx, cy = det.corners_xy.mean(axis=0)
        label = f"{name}\n({det.homography.inlier_count} inliers)"
        ax.text(
            cx,
            cy,
            label,
            color=text_color,
            fontsize=9,
            fontweight="bold",
            ha="center",
            va="center",
            bbox={"facecolor": color, "alpha": 0.82, "pad": 3, "edgecolor": "none"},
        )

    method = output.config.feature_method.upper()
    homog = output.config.homography_method.upper()
    ax.set_title(
        f"{Path(output.query_path).name} | {method} + {homog} | "
        f"Detected {len(detected_names)}/4 ({output.total_time_ms:.1f} ms)",
        fontsize=12,
        fontweight="bold",
    )
    ax.axis("off")
    fig.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def render_object_matches(
    template: ObjectTemplate,
    output: QueryDetectionOutput,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Render side-by-side template vs. query correspondences (inliers in green)."""
    det = output.detections[template.name]
    query_bgr = load_image_bgr(output.query_path)

    inlier_mask = (
        det.homography.inlier_mask.ravel().tolist()
        if det.homography.inlier_mask is not None
        else None
    )
    drawn = cv2.drawMatches(
        template.image_bgr,
        list(det.template_features.keypoints),
        query_bgr,
        list(output.query_features.keypoints),
        list(det.matches.good_matches),
        None,
        matchColor=(0, 220, 0),
        singlePointColor=(180, 180, 180),
        matchesMask=inlier_mask,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    drawn_rgb = cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(drawn_rgb)
    status = "DETECTED" if det.detected else f"REJECTED ({det.homography.rejection_reason})"
    ax.set_title(
        f"{template.name} -> {Path(output.query_path).name} | "
        f"{output.config.feature_method.upper()} | "
        f"Good: {det.matches.good_count}, Inliers: {det.homography.inlier_count} | {status}",
        fontsize=10,
    )
    ax.axis("off")
    fig.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return fig


def render_template_keypoints(
    templates: list[ObjectTemplate],
    template_features: dict[str, FeatureSet],
    feature_method: str,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Render a 2x2 grid of training templates with their detected keypoints."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, tmpl in zip(axes.flat, templates):
        feats = template_features[tmpl.name]
        drawn = cv2.drawKeypoints(
            tmpl.image_bgr,
            list(feats.keypoints),
            None,
            color=(0, 230, 118),
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        )
        ax.imshow(cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB))
        ax.set_title(
            f"{tmpl.name} | {feature_method.upper()} ({feats.count} kps, "
            f"{feats.extraction_time_ms:.1f} ms)",
            fontsize=10,
            fontweight="bold",
        )
        ax.axis("off")

    fig.tight_layout()
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return fig


def render_query_keypoints(
    output: QueryDetectionOutput,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Render a query image with its detected keypoints."""
    query_bgr = load_image_bgr(output.query_path)
    drawn = cv2.drawKeypoints(
        query_bgr,
        list(output.query_features.keypoints),
        None,
        color=(0, 230, 118),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )
    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.imshow(cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB))
    ax.set_title(
        f"{Path(output.query_path).name} | {output.config.feature_method.upper()} | "
        f"{output.query_features.count} kps ({output.query_features.extraction_time_ms:.1f} ms)",
        fontsize=12,
        fontweight="bold",
    )
    ax.axis("off")
    fig.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return fig
