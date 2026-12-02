"""Benchmark suite for Part 1 (feature extraction) and full pipeline evaluation."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import platform
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from baseline.features import create_feature_extractor
from baseline.templates import load_training_templates
from run_detection import HomographyObjectDetector
from utils.config import DEFAULT_QUERY_IMAGES, LEVEL_PRESETS
from utils.io import load_image_bgr
from utils.types import FeatureSet, ObjectTemplate, PipelineConfig

EXPECTED_OBJECTS: dict[str, set[str]] = {
    "img_query_1": {"airpods_case"},
    "img_query_2": {"vitamin_c", "airpods_case"},
    "img_query_3": {"vitamin_c", "artclass_compact", "airpods_case", "switch_controller"},
}

BUDGET_SWEEP_VALUES: tuple[int, ...] = (500, 1000, 3000)


@dataclass(frozen=True)
class MethodSummary:
    """Aggregate end-to-end pipeline metrics for one configuration."""

    name: str
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    mean_query_ms: float
    mean_extract_ms: float
    mean_match_ms: float
    mean_homog_ms: float
    peak_mem_kb: float
    desc_mem_kb: float
    mean_inliers_tp: float


def save_csv(rows: list[dict[str, object]], path: Path) -> None:
    """Write a list of row dicts to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _descriptor_bytes(descriptors: np.ndarray | None) -> int:
    return 0 if descriptors is None else int(descriptors.nbytes)


def _bytes_per_keypoint(descriptors: np.ndarray | None) -> int:
    if descriptors is None or len(descriptors) == 0:
        return 0
    return int(descriptors[0].nbytes)


def compute_grid_coverage(
    keypoints: tuple[cv2.KeyPoint, ...] | list[cv2.KeyPoint],
    image_shape: tuple[int, int],
    grid_size: int = 8,
) -> tuple[float, np.ndarray]:
    """Compute percentage of ``grid_size x grid_size`` cells with >= 1 keypoint."""
    h, w = image_shape[:2]
    occupied = np.zeros((grid_size, grid_size), dtype=bool)
    if h <= 0 or w <= 0 or not keypoints:
        return 0.0, occupied

    for kp in keypoints:
        gx = min(grid_size - 1, max(0, int(kp.pt[0] / w * grid_size)))
        gy = min(grid_size - 1, max(0, int(kp.pt[1] / h * grid_size)))
        occupied[gy, gx] = True

    coverage_pct = 100.0 * float(np.sum(occupied)) / float(grid_size * grid_size)
    return coverage_pct, occupied


def _cap_features(feats: FeatureSet, max_kps: int) -> FeatureSet:
    """Cap features to top ``max_kps`` by response (used for AKAZE budget sweep)."""
    if feats.count <= max_kps or feats.descriptors is None:
        return feats
    order = np.argsort([-kp.response for kp in feats.keypoints])[:max_kps]
    capped_kps = tuple(feats.keypoints[i] for i in order)
    capped_desc = feats.descriptors[order]
    return FeatureSet(
        keypoints=capped_kps,
        descriptors=capped_desc,
        is_binary=feats.is_binary,
        extraction_time_ms=feats.extraction_time_ms,
    )


def _timed_extract(
    extractor: object,
    image_bgr: np.ndarray,
    mask: np.ndarray | None,
    runs: int,
) -> tuple[FeatureSet, float, float, float, float]:
    """Run 1 warm-up + ``runs`` timed extractions; return (feats, median, min, max, peak_kb)."""
    _ = extractor.extract(image_bgr, mask=mask)  # warm-up
    times: list[float] = []
    last_feats: FeatureSet | None = None
    peak_kb = 0.0

    for idx in range(max(runs, 1)):
        if idx == 0:
            tracemalloc.start()
        t0 = time.perf_counter()
        last_feats = extractor.extract(image_bgr, mask=mask)
        times.append((time.perf_counter() - t0) * 1000.0)
        if idx == 0:
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_kb = peak_bytes / 1024.0

    assert last_feats is not None
    return (
        last_feats,
        float(np.median(times)),
        float(np.min(times)),
        float(np.max(times)),
        peak_kb,
    )


def _render_coverage_overlay(
    image_bgr: np.ndarray,
    keypoints: tuple[cv2.KeyPoint, ...] | list[cv2.KeyPoint],
    occupied: np.ndarray,
) -> np.ndarray:
    """Overlay shaded 8x8 covered cells and rich keypoints on an image."""
    overlay = image_bgr.copy()
    h, w = overlay.shape[:2]
    grid_h, grid_w = occupied.shape
    cell_h, cell_w = h / grid_h, w / grid_w

    tint = overlay.copy()
    for gy in range(grid_h):
        for gx in range(grid_w):
            if occupied[gy, gx]:
                x1, y1 = int(gx * cell_w), int(gy * cell_h)
                x2, y2 = int((gx + 1) * cell_w), int((gy + 1) * cell_h)
                cv2.rectangle(tint, (x1, y1), (x2, y2), (0, 220, 120), -1)
    cv2.addWeighted(tint, 0.20, overlay, 0.80, 0, overlay)

    drawn = cv2.drawKeypoints(
        overlay,
        list(keypoints),
        None,
        color=(0, 230, 118),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )
    return drawn


def run_part1_benchmark(
    output_dir: Path = Path("benchmark"),
    runs: int = 5,
) -> None:
    """Run Part 1 (Level 1) feature extraction benchmark and generate report + charts."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = output_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    level1_configs = {k: v for k, v in LEVEL_PRESETS.items() if k.startswith("level1_")}
    templates: list[ObjectTemplate] = load_training_templates()
    queries = [(qp.stem, load_image_bgr(qp)) for qp in DEFAULT_QUERY_IMAGES]

    headline_rows: list[dict[str, object]] = []
    agg_rows: list[dict[str, object]] = []

    for method_name, cfg in level1_configs.items():
        tmpl_ext = create_feature_extractor(cfg.feature_method, is_query=False, **cfg.feature_params)
        query_ext = create_feature_extractor(cfg.feature_method, is_query=True, **cfg.feature_params)

        method_kps: list[int] = []
        method_cov: list[float] = []
        method_med_ms: list[float] = []
        method_min_ms: list[float] = []
        method_max_ms: list[float] = []
        method_desc_kb: list[float] = []
        method_peak_kb: list[float] = []
        desc_b_per_kp = 0

        for tmpl in templates:
            feats, med_ms, min_ms, max_ms, peak_kb = _timed_extract(tmpl_ext, tmpl.image_bgr, tmpl.mask, runs)
            cov, _ = compute_grid_coverage(feats.keypoints, tmpl.image_bgr.shape[:2])
            desc_kb = _descriptor_bytes(feats.descriptors) / 1024.0
            desc_b_per_kp = desc_b_per_kp or _bytes_per_keypoint(feats.descriptors)
            headline_rows.append(
                {
                    "method": method_name,
                    "image": tmpl.name,
                    "kind": "template",
                    "keypoints": feats.count,
                    "coverage_pct": round(cov, 1),
                    "desc_bytes_per_kp": _bytes_per_keypoint(feats.descriptors),
                    "desc_kb": round(desc_kb, 1),
                    "peak_mem_kb": round(peak_kb, 1),
                    "median_ms": round(med_ms, 2),
                    "min_ms": round(min_ms, 2),
                    "max_ms": round(max_ms, 2),
                }
            )
            method_kps.append(feats.count)
            method_cov.append(cov)
            method_med_ms.append(med_ms)
            method_min_ms.append(min_ms)
            method_max_ms.append(max_ms)
            method_desc_kb.append(desc_kb)
            method_peak_kb.append(peak_kb)

        for q_name, q_bgr in queries:
            feats, med_ms, min_ms, max_ms, peak_kb = _timed_extract(query_ext, q_bgr, None, runs)
            cov, _ = compute_grid_coverage(feats.keypoints, q_bgr.shape[:2])
            desc_kb = _descriptor_bytes(feats.descriptors) / 1024.0
            desc_b_per_kp = desc_b_per_kp or _bytes_per_keypoint(feats.descriptors)
            headline_rows.append(
                {
                    "method": method_name,
                    "image": q_name,
                    "kind": "query",
                    "keypoints": feats.count,
                    "coverage_pct": round(cov, 1),
                    "desc_bytes_per_kp": _bytes_per_keypoint(feats.descriptors),
                    "desc_kb": round(desc_kb, 1),
                    "peak_mem_kb": round(peak_kb, 1),
                    "median_ms": round(med_ms, 2),
                    "min_ms": round(min_ms, 2),
                    "max_ms": round(max_ms, 2),
                }
            )
            method_kps.append(feats.count)
            method_cov.append(cov)
            method_med_ms.append(med_ms)
            method_min_ms.append(min_ms)
            method_max_ms.append(max_ms)
            method_desc_kb.append(desc_kb)
            method_peak_kb.append(peak_kb)

        tmpl_rows = [r for r in headline_rows if r["method"] == method_name and r["kind"] == "template"]
        query_rows = [r for r in headline_rows if r["method"] == method_name and r["kind"] == "query"]
        agg_rows.append(
            {
                "method": method_name,
                "mean_tmpl_kps": float(np.mean([r["keypoints"] for r in tmpl_rows])),
                "mean_query_kps": float(np.mean([r["keypoints"] for r in query_rows])),
                "mean_cov_pct": float(np.mean(method_cov)),
                "query_median_ms": float(np.mean([r["median_ms"] for r in query_rows])),
                "query_min_ms": float(np.mean([r["min_ms"] for r in query_rows])),
                "query_max_ms": float(np.mean([r["max_ms"] for r in query_rows])),
                "desc_bytes_per_kp": desc_b_per_kp,
                "total_desc_kb": float(sum(r["desc_kb"] for r in tmpl_rows) + np.mean([r["desc_kb"] for r in query_rows])),
                "peak_mem_kb": float(np.max(method_peak_kb)),
            }
        )

    # Budget sweep: max_features in {500, 1000, 3000}
    sweep_rows: list[dict[str, object]] = []
    for method_name, cfg in level1_configs.items():
        for budget in BUDGET_SWEEP_VALUES:
            params = dict(cfg.feature_params)
            if cfg.feature_method in ("orb", "sift"):
                params["nfeatures"] = budget
            ext = create_feature_extractor(cfg.feature_method, is_query=True, **params)
            covs: list[float] = []
            times: list[float] = []
            kps_list: list[int] = []
            for _, q_bgr in queries:
                feats, med_ms, _, _, _ = _timed_extract(ext, q_bgr, None, runs=min(runs, 3))
                if cfg.feature_method == "akaze":
                    feats = _cap_features(feats, budget)
                cov, _ = compute_grid_coverage(feats.keypoints, q_bgr.shape[:2])
                covs.append(cov)
                times.append(med_ms)
                kps_list.append(feats.count)
            sweep_rows.append(
                {
                    "method": method_name,
                    "budget": budget,
                    "mean_query_kps": round(float(np.mean(kps_list)), 0),
                    "mean_cov_pct": round(float(np.mean(covs)), 1),
                    "mean_median_ms": round(float(np.mean(times)), 2),
                }
            )

    save_csv(headline_rows, assets_dir / "part1_headline.csv")
    save_csv(sweep_rows, assets_dir / "part1_budget_sweep.csv")

    # Chart 1: part1_metrics.png (2x2)
    names = [r["method"] for r in agg_rows]
    x = np.arange(len(names))
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))

    ax = axes[0, 0]
    w = 0.38
    ax.bar(x - w / 2, [r["mean_tmpl_kps"] for r in agg_rows], w, label="Mean Template Kps", color="#00A8E8")
    ax.bar(x + w / 2, [r["mean_query_kps"] for r in agg_rows], w, label="Mean Query Kps", color="#FF9F1C")
    ax.set_ylabel("Keypoint Count")
    ax.set_title("Mean Keypoints Extracted (Templates vs. Queries)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.legend(fontsize=8.5)

    ax = axes[0, 1]
    meds = np.array([r["query_median_ms"] for r in agg_rows])
    yerr = np.vstack([
        meds - np.array([r["query_min_ms"] for r in agg_rows]),
        np.array([r["query_max_ms"] for r in agg_rows]) - meds,
    ])
    ax.bar(x, meds, yerr=np.maximum(yerr, 0.0), capsize=5, color="#2EC4B6", edgecolor="black", linewidth=0.6)
    ax.set_ylabel("Median Query Extraction (ms)")
    ax.set_title(f"Extraction Latency (median, min-max over {runs} runs)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names)

    ax = axes[1, 0]
    ax.bar(x - w / 2, [r["peak_mem_kb"] for r in agg_rows], w, label="Peak Traced (KB)", color="#5C7AEA")
    ax.bar(x + w / 2, [r["total_desc_kb"] for r in agg_rows], w, label="Descriptor Buffer (KB)", color="#A2D2FF")
    ax.set_ylabel("Memory (KB)")
    ax.set_title("Memory Footprint Comparison", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.legend(fontsize=8.5)

    ax = axes[1, 1]
    bars = ax.bar(x, [r["mean_cov_pct"] for r in agg_rows], color="#F7B801", edgecolor="black", linewidth=0.6)
    ax.set_ylim(0, 105)
    ax.set_ylabel("8x8 Grid Coverage (%)")
    ax.set_title("Mean Spatial Coverage Across Templates & Queries", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    for bar, r in zip(bars, agg_rows):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, f"{r['mean_cov_pct']:.1f}%", ha="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(assets_dir / "part1_metrics.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # Chart 2: part1_budget_sweep.png (1x2)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    colors = {"level1_orb": "#00A8E8", "level1_akaze": "#FF9F1C", "level1_sift": "#2EC4B6"}
    for method_name in names:
        m_rows = [r for r in sweep_rows if r["method"] == method_name]
        budgets = [int(r["budget"]) for r in m_rows]
        axes[0].plot(budgets, [float(r["mean_cov_pct"]) for r in m_rows], marker="o", label=method_name, color=colors.get(method_name))
        axes[1].plot(budgets, [float(r["mean_median_ms"]) for r in m_rows], marker="o", label=method_name, color=colors.get(method_name))

    axes[0].set_title("Keypoint Budget vs. 8x8 Spatial Coverage", fontweight="bold")
    axes[0].set_xlabel("Max Keypoints Budget")
    axes[0].set_ylabel("Mean Query Coverage (%)")
    axes[0].set_xticks(list(BUDGET_SWEEP_VALUES))
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("Keypoint Budget vs. Extraction Time", fontweight="bold")
    axes[1].set_xlabel("Max Keypoints Budget")
    axes[1].set_ylabel("Mean Query Median Time (ms)")
    axes[1].set_xticks(list(BUDGET_SWEEP_VALUES))
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(assets_dir / "part1_budget_sweep.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # Chart 3: part1_templates_coverage.png (landscape: 1 row x N methods on img_train.jpg)
    from utils.config import DEFAULT_TRAIN_IMAGE

    train_bgr = load_image_bgr(DEFAULT_TRAIN_IMAGE)
    fig, axes = plt.subplots(1, len(names), figsize=(5.2 * len(names), 4.2), squeeze=False)
    for col_idx, method_name in enumerate(names):
        cfg = level1_configs[method_name]
        t_ext = create_feature_extractor(cfg.feature_method, is_query=False, **cfg.feature_params)
        merged_kps: list[cv2.KeyPoint] = []
        for tmpl in templates:
            x1, y1, _, _ = tmpl.roi.bbox
            t_feats = t_ext.extract(tmpl.image_bgr, mask=tmpl.mask)
            for kp in t_feats.keypoints:
                merged_kps.append(
                    cv2.KeyPoint(
                        kp.pt[0] + x1,
                        kp.pt[1] + y1,
                        kp.size,
                        kp.angle,
                        kp.response,
                        kp.octave,
                        kp.class_id,
                    )
                )
        cov, occ = compute_grid_coverage(merged_kps, train_bgr.shape[:2])
        axes[0, col_idx].imshow(cv2.cvtColor(_render_coverage_overlay(train_bgr, merged_kps, occ), cv2.COLOR_BGR2RGB))
        axes[0, col_idx].set_title(
            f"{method_name} — img_train.jpg\n({len(merged_kps)} ROI kps, {cov:.0f}% cov)",
            fontsize=10,
            fontweight="bold",
        )
        axes[0, col_idx].axis("off")

    fig.tight_layout()
    fig.savefig(assets_dir / "part1_templates_coverage.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Chart 4: part1_queries_coverage.png (landscape: 3 query rows x N method cols)
    fig, axes = plt.subplots(len(queries), len(names), figsize=(5.2 * len(names), 3.8 * len(queries)), squeeze=False)
    for row_idx, (q_name, q_bgr) in enumerate(queries):
        for col_idx, method_name in enumerate(names):
            cfg = level1_configs[method_name]
            q_ext = create_feature_extractor(cfg.feature_method, is_query=True, **cfg.feature_params)
            q_feats = q_ext.extract(q_bgr)
            q_cov, q_occ = compute_grid_coverage(q_feats.keypoints, q_bgr.shape[:2])
            axes[row_idx, col_idx].imshow(
                cv2.cvtColor(_render_coverage_overlay(q_bgr, q_feats.keypoints, q_occ), cv2.COLOR_BGR2RGB)
            )
            axes[row_idx, col_idx].set_title(
                f"{method_name} — {q_name}\n({q_feats.count} kps, {q_cov:.0f}% cov)",
                fontsize=10,
                fontweight="bold",
            )
            axes[row_idx, col_idx].axis("off")

    fig.tight_layout()
    fig.savefig(assets_dir / "part1_queries_coverage.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # Markdown report: benchmark/part1_baseline.md
    lines: list[str] = [
        "# Part 1 Benchmark: Level 1 Feature Detection (ORB vs. AKAZE vs. SIFT)",
        "",
        f"Evaluates template ROI extraction and Level 1 feature detectors across 4 masked templates and 3 query images (`1` warm-up + `{runs}` timed runs).",
        "",
        "## How to Read These Metrics",
        "",
        "- **8x8 Coverage %:** Percentage of an 8×8 grid over the image containing at least one keypoint; clustered keypoints yield low spatial coverage.",
        "- **Desc. Bytes / KP:** Memory per descriptor (`32 B` for ORB, `61 B` for AKAZE, `512 B` for SIFT `float32`).",
        "- **Median (min–max) ms:** Median extraction time across runs with min–max spread.",
        "",
        "## 1. Summary Comparison",
        "",
        "| Method | Mean Tmpl Kps | Mean Query Kps | Mean 8x8 Cov % | Desc. Bytes/KP | Desc Buffer (KB) | Peak Mem (KB) | Query Median ms (min-max) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in agg_rows:
        lines.append(
            f"| `{r['method']}` | {r['mean_tmpl_kps']:.0f} | {r['mean_query_kps']:.0f} | "
            f"{r['mean_cov_pct']:.1f}% | {r['desc_bytes_per_kp']} | {r['total_desc_kb']:.1f} | "
            f"{r['peak_mem_kb']:.1f} | {r['query_median_ms']:.1f} ({r['query_min_ms']:.1f}-{r['query_max_ms']:.1f}) |"
        )

    lines.extend(
        [
            "",
            "*Figure 1:* Compares mean keypoint counts, median extraction latency (with min–max spread), memory footprint, and 8×8 spatial coverage across the three Level 1 baselines.",
            "",
            "![Part 1 Extraction Metrics](assets/part1_metrics.png)",
            "",
            "## 2. Per-Image Extraction Breakdown",
            "",
            "| Method | Image | Kind | Keypoints | 8x8 Cov % | Desc (KB) | Median ms (min-max) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in headline_rows:
        lines.append(
            f"| `{r['method']}` | `{r['image']}` | {r['kind']} | {r['keypoints']} | "
            f"{r['coverage_pct']:.1f}% | {r['desc_kb']:.1f} | {r['median_ms']:.1f} ({r['min_ms']:.1f}-{r['max_ms']:.1f}) |"
        )

    lines.extend(
        [
            "",
            "*Figure 2:* Masked ROI keypoints projected back onto `img_train.jpg`, showing how ORB clusters on high-contrast corners while AKAZE and SIFT distribute keypoints across object textures.",
            "",
            "![Part 1 Training Template Keypoints](assets/part1_templates_coverage.png)",
            "",
            "*Figure 3:* Keypoint distributions and 8×8 grid coverage (shaded green) across `img_query_1`, `img_query_2`, and `img_query_3`.",
            "",
            "![Part 1 Query Keypoints & Coverage](assets/part1_queries_coverage.png)",
            "",
            "## 3. Keypoint Budget Sweep (500 / 1000 / 3000)",
            "",
            "Caveat: `ORB` and `SIFT` cap via `nfeatures`, whereas `AKAZE` is capped post-extraction by keeping the strongest responses.",
            "",
            "| Method | Budget | Mean Query Kps | Mean 8x8 Cov % | Mean Median ms |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in sweep_rows:
        lines.append(
            f"| `{r['method']}` | {r['budget']} | {int(r['mean_query_kps'])} | {r['mean_cov_pct']:.1f}% | {r['mean_median_ms']:.2f} |"
        )

    lines.extend(
        [
            "",
            "*Figure 4:* Shows how capping maximum keypoints at 500, 1000, and 3000 trades off 8×8 spatial coverage against extraction time.",
            "",
            "![Part 1 Keypoint Budget Sweep](assets/part1_budget_sweep.png)",
            "",
            "## 4. Environment",
            "",
            "| Setting | Value |",
            "| :--- | :--- |",
            f"| OpenCV | `{cv2.__version__}` |",
            f"| Python | `{platform.python_version()}` |",
            f"| `cv2.getNumThreads()` | `{cv2.getNumThreads()}` |",
            f"| Platform / CPU | `{platform.system()} {platform.machine()}` ({os.cpu_count()} cores) |",
            f"| Timing runs | `{runs}` (after 1 warm-up) |",
            f"| Date | `{dt.date.today().isoformat()}` |",
            "",
        ]
    )
    (output_dir / "part1_baseline.md").write_text("\n".join(lines), encoding="utf-8")


def run_pipeline_benchmark(
    output_dir: Path = Path("benchmark"),
    include_ablations: bool = True,
    level: str = "pipeline",
) -> None:
    """Run end-to-end pipeline benchmark once Parts 2-4 are integrated."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = output_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    if level in ("all", "pipeline"):
        configs = dict(LEVEL_PRESETS)
    else:
        configs = {k: v for k, v in LEVEL_PRESETS.items() if k.startswith(f"{level}_")}

    summaries: list[MethodSummary] = []
    detail_rows: list[dict[str, object]] = []

    for name, cfg in configs.items():
        detector = HomographyObjectDetector(config=cfg)
        tmpl_desc_bytes = sum(_descriptor_bytes(fs.descriptors) for fs in detector._template_features.values())
        tp = fp = fn = tn = 0
        q_times: list[float] = []
        ext_times: list[float] = []
        mat_times: list[float] = []
        hom_times: list[float] = []
        peaks: list[float] = []
        q_desc_bytes: list[int] = []
        tp_inliers: list[int] = []

        for qp in DEFAULT_QUERY_IMAGES:
            q_stem = qp.stem
            expected = EXPECTED_OBJECTS.get(q_stem, set())
            out = detector.detect(qp)
            q_times.append(out.total_time_ms)
            ext_times.append(out.query_features.extraction_time_ms)
            mat_times.append(sum(d.matches.matching_time_ms for d in out.detections.values()))
            hom_times.append(sum(d.homography.estimation_time_ms for d in out.detections.values()))
            peaks.append(out.peak_memory_kb)
            q_desc_bytes.append(_descriptor_bytes(out.query_features.descriptors))

            for obj_name, det in out.detections.items():
                is_exp = obj_name in expected
                if det.detected and is_exp:
                    outcome, tp = "TP", tp + 1
                    tp_inliers.append(det.homography.inlier_count)
                elif det.detected and not is_exp:
                    outcome, fp = "FP", fp + 1
                elif not det.detected and is_exp:
                    outcome, fn = "FN", fn + 1
                else:
                    outcome, tn = "TN", tn + 1
                detail_rows.append(
                    {
                        "method": name,
                        "query": q_stem,
                        "object": obj_name,
                        "outcome": outcome,
                        "good_matches": det.matches.good_count,
                        "inliers": det.homography.inlier_count,
                    }
                )

        summaries.append(
            MethodSummary(
                name=name,
                tp=tp,
                fp=fp,
                fn=fn,
                tn=tn,
                precision=tp / float(tp + fp) if (tp + fp) > 0 else 0.0,
                recall=tp / float(tp + fn) if (tp + fn) > 0 else 0.0,
                mean_query_ms=float(np.mean(q_times)),
                mean_extract_ms=float(np.mean(ext_times)),
                mean_match_ms=float(np.mean(mat_times)),
                mean_homog_ms=float(np.mean(hom_times)),
                peak_mem_kb=float(np.max(peaks)),
                desc_mem_kb=(tmpl_desc_bytes + float(np.mean(q_desc_bytes))) / 1024.0,
                mean_inliers_tp=float(np.mean(tp_inliers)) if tp_inliers else 0.0,
            )
        )

    save_csv(detail_rows, assets_dir / "pipeline_details.csv")
    save_csv(
        [
            {
                "method": s.name,
                "tp": s.tp,
                "fp": s.fp,
                "fn": s.fn,
                "tn": s.tn,
                "precision": round(s.precision, 3),
                "recall": round(s.recall, 3),
                "mean_extract_ms": round(s.mean_extract_ms, 2),
                "mean_match_ms": round(s.mean_match_ms, 2),
                "mean_homog_ms": round(s.mean_homog_ms, 2),
                "mean_query_ms": round(s.mean_query_ms, 2),
                "peak_mem_kb": round(s.peak_mem_kb, 1),
                "desc_mem_kb": round(s.desc_mem_kb, 1),
            }
            for s in summaries
        ],
        assets_dir / "pipeline_summary.csv",
    )

    lines = [
        "# End-to-End Pipeline Benchmark",
        "",
        "Compares registered pipeline presets across `img_query_1` (1 object), `img_query_2` (2 objects), and `img_query_3` (4 objects) — **7 present** and **5 absent** instances.",
        "",
        "## 1. Overall Pipeline Comparison",
        "",
        "| Method | TP / 7 | FP | Precision | Recall | Extract (ms) | Match (ms) | Homog (ms) | Total (ms) | Peak Mem (KB) | Desc Mem (KB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        lines.append(
            f"| `{s.name}` | {s.tp}/7 | {s.fp} | {s.precision:.2f} | {s.recall:.2f} | "
            f"{s.mean_extract_ms:.1f} | {s.mean_match_ms:.1f} | {s.mean_homog_ms:.1f} | "
            f"{s.mean_query_ms:.1f} | {s.peak_mem_kb:.1f} | {s.desc_mem_kb:.1f} |"
        )

    method_names = [s.name for s in summaries]
    lookup = {(str(r["method"]), str(r["query"]), str(r["object"])): r for r in detail_rows}
    lines.extend(
        [
            "",
            "## 2. Per-Query & Per-Object Breakdown",
            "",
            "Cells report `Outcome inliers/good_matches` (`0/0` while Parts 2–4 are pending).",
            "",
            "| Query | Object | Expected | " + " | ".join(f"`{m}`" for m in method_names) + " |",
            "| :--- | :--- | :---: | " + " | ".join(":---:" for _ in method_names) + " |",
        ]
    )
    for q_name in ("img_query_1", "img_query_2", "img_query_3"):
        for obj_name in ("vitamin_c", "artclass_compact", "airpods_case", "switch_controller"):
            expected = "Present" if obj_name in EXPECTED_OBJECTS[q_name] else "Absent"
            cells = [
                f"{lookup[(m, q_name, obj_name)]['outcome']} ({lookup[(m, q_name, obj_name)]['inliers']}/{lookup[(m, q_name, obj_name)]['good_matches']})"
                for m in method_names
            ]
            lines.append(f"| `{q_name}` | `{obj_name}` | {expected} | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "*Figure 1:* End-to-end recall and per-stage latency breakdown across registered presets (recall, matching, and homography bars populate once Parts 2–4 are integrated).",
            "",
            "![Pipeline Comparison](assets/pipeline_comparison.png)",
            "",
        ]
    )
    (output_dir / "pipeline_summary.md").write_text("\n".join(lines), encoding="utf-8")

    names = [s.name for s in summaries]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(x, [s.recall * 100.0 for s in summaries], color="#00A8E8")
    axes[0].set_ylim(0, 115)
    axes[0].set_ylabel("Recall (%)")
    axes[0].set_title("End-to-End Detection Recall", fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=20, ha="right")

    ext = np.array([s.mean_extract_ms for s in summaries])
    mat = np.array([s.mean_match_ms for s in summaries])
    hom = np.array([s.mean_homog_ms for s in summaries])
    axes[1].bar(x, ext, label="Extract", color="#2EC4B6")
    axes[1].bar(x, mat, bottom=ext, label="Match", color="#F7B801")
    axes[1].bar(x, hom, bottom=ext + mat, label="Homog", color="#FF6B35")
    axes[1].set_ylabel("Mean Query Time (ms)")
    axes[1].set_title("End-to-End Stage Runtime", fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=20, ha="right")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(assets_dir / "pipeline_comparison.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run stage-level or end-to-end pipeline benchmarks.",
    )
    parser.add_argument(
        "--stage",
        choices=["part1", "pipeline", "all"],
        default="all",
        help="Benchmark stage to run ('part1', 'pipeline', or 'all').",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=5,
        help="Number of timed runs per image (after 1 warm-up) for Part 1.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmark"),
        help="Directory for benchmark CSV, Markdown reports, and charts.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.stage in ("part1", "all"):
        run_part1_benchmark(output_dir=args.output_dir, runs=args.runs)
        print(f"Saved Part 1 benchmark to {args.output_dir / 'part1_baseline.md'}")
    if args.stage in ("pipeline", "all"):
        run_pipeline_benchmark(output_dir=args.output_dir)
        print(f"Saved pipeline benchmark to {args.output_dir / 'pipeline_summary.md'}")


if __name__ == "__main__":
    main()
