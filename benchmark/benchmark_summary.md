# Benchmark Report: Multi-Level Feature Detection & Homography

Evaluation across `img_query_1.jpg` (1 object), `img_query_2.jpg` (2 objects), and `img_query_3.jpg` (4 objects) — **7 present instances** and **5 absent instances** (12 total checks per method).

## Executive Highlights

- **Highest Detection Accuracy:** `level1_orb` — **0/7** detected (Recall `0.00`, Precision `0.00`, FP `0`) in `8.4 ms/query`.
- **Fastest Method:** `level1_orb` — `8.4 ms/query` (`0/7` detected, `311.7 KB` descriptor buffer).
- **Lowest Descriptor Memory:** `level1_akaze` (`240.8 KB`).

## 1. Overall Method & Ablation Comparison

| Method | TP / 7 | FP | Precision | Recall | Extract (ms) | Match (ms) | Homog (ms) | Total (ms) | Peak Mem (KB) | Desc Mem (KB) | Mean TP Inliers |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `level1_orb` | 0/7 | 0 | 0.00 | 0.00 | 8.3 | 0.0 | 0.0 | 8.4 | 677.5 | 311.7 | 0.0 |
| `level1_akaze` | 0/7 | 0 | 0.00 | 0.00 | 15.3 | 0.0 | 0.0 | 15.4 | 1038.0 | 240.8 | 0.0 |
| `level1_sift` | 0/7 | 0 | 0.00 | 0.00 | 24.4 | 0.0 | 0.0 | 24.5 | 5437.9 | 2836.7 | 0.0 |

## 2. Per-Query & Per-Object Breakdown (Core Feature Levels)

Cells report `Outcome inliers/good_matches`; `(6-DoF)` indicates the affine fallback was used after 8-DoF extrapolation degenerated under occlusion.

| Query | Object | Expected | `level1_orb` | `level1_akaze` | `level1_sift` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `img_query_1` | `vitamin_c` | Absent | TN (0/0) | TN (0/0) | TN (0/0) |
| `img_query_1` | `artclass_compact` | Absent | TN (0/0) | TN (0/0) | TN (0/0) |
| `img_query_1` | `airpods_case` | Present | **FN** (0/0) | **FN** (0/0) | **FN** (0/0) |
| `img_query_1` | `switch_controller` | Absent | TN (0/0) | TN (0/0) | TN (0/0) |
| `img_query_2` | `vitamin_c` | Present | **FN** (0/0) | **FN** (0/0) | **FN** (0/0) |
| `img_query_2` | `artclass_compact` | Absent | TN (0/0) | TN (0/0) | TN (0/0) |
| `img_query_2` | `airpods_case` | Present | **FN** (0/0) | **FN** (0/0) | **FN** (0/0) |
| `img_query_2` | `switch_controller` | Absent | TN (0/0) | TN (0/0) | TN (0/0) |
| `img_query_3` | `vitamin_c` | Present | **FN** (0/0) | **FN** (0/0) | **FN** (0/0) |
| `img_query_3` | `artclass_compact` | Present | **FN** (0/0) | **FN** (0/0) | **FN** (0/0) |
| `img_query_3` | `airpods_case` | Present | **FN** (0/0) | **FN** (0/0) | **FN** (0/0) |
| `img_query_3` | `switch_controller` | Present | **FN** (0/0) | **FN** (0/0) | **FN** (0/0) |

## 3. Key Quantitative Takeaways

- **Level 1 Baseline (Feature Extraction Only — Parts 2–4 pending):** `ORB` (`8.3 ms`, `311.7 KB`) and `AKAZE` (`15.3 ms`, `240.8 KB`) keep descriptor buffers tiny compared to floating-point features. `SIFT` takes `24.4 ms` with `2836.7 KB` descriptors.

## 4. Visual Comparison

![Feature Level & Ablation Comparison](level_comparison.png)
