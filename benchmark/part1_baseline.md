# Part 1 Benchmark: Level 1 Feature Detection (ORB vs. AKAZE vs. SIFT)

Evaluates template ROI extraction and Level 1 feature detectors across 4 masked templates and 3 query images (`1` warm-up + `5` timed runs).

## How to Read These Metrics

- **8x8 Coverage %:** Percentage of an 8×8 grid over the image containing at least one keypoint; clustered keypoints yield low spatial coverage.
- **Desc. Bytes / KP:** Memory per descriptor (`32 B` for ORB, `61 B` for AKAZE, `512 B` for SIFT `float32`).
- **Median (min–max) ms:** Median extraction time across runs with min–max spread.

## 1. Summary Comparison

| Method | Mean Tmpl Kps | Mean Query Kps | Mean 8x8 Cov % | Desc. Bytes/KP | Desc Buffer (KB) | Peak Mem (KB) | Query Median ms (min-max) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `level1_orb` | 1746 | 2990 | 58.0% | 32 | 311.7 | 677.3 | 7.8 (7.8-8.2) |
| `level1_akaze` | 307 | 2813 | 60.5% | 61 | 240.8 | 1037.9 | 14.9 (14.6-15.4) |
| `level1_sift` | 301 | 4468 | 74.6% | 512 | 2836.7 | 5437.8 | 20.1 (19.4-21.2) |

*Figure 1:* Compares mean keypoint counts, median extraction latency (with min–max spread), memory footprint, and 8×8 spatial coverage across the three Level 1 baselines.

![Part 1 Extraction Metrics](assets/part1_metrics.png)

## 2. Per-Image Extraction Breakdown

| Method | Image | Kind | Keypoints | 8x8 Cov % | Desc (KB) | Median ms (min-max) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `level1_orb` | `vitamin_c` | template | 846 | 50.0% | 26.4 | 1.1 (1.0-1.3) |
| `level1_orb` | `artclass_compact` | template | 2170 | 60.9% | 67.8 | 2.3 (2.2-2.5) |
| `level1_orb` | `airpods_case` | template | 1351 | 54.7% | 42.2 | 1.2 (1.2-1.4) |
| `level1_orb` | `switch_controller` | template | 2618 | 54.7% | 81.8 | 4.9 (4.9-5.2) |
| `level1_orb` | `img_query_1` | query | 2971 | 57.8% | 92.8 | 6.7 (6.7-7.1) |
| `level1_orb` | `img_query_2` | query | 3000 | 60.9% | 93.8 | 10.2 (10.1-10.5) |
| `level1_orb` | `img_query_3` | query | 3000 | 67.2% | 93.8 | 6.6 (6.6-6.9) |
| `level1_akaze` | `vitamin_c` | template | 134 | 43.8% | 8.0 | 2.5 (2.3-2.5) |
| `level1_akaze` | `artclass_compact` | template | 445 | 65.6% | 26.5 | 2.6 (2.5-2.9) |
| `level1_akaze` | `airpods_case` | template | 178 | 54.7% | 10.6 | 1.7 (1.5-2.0) |
| `level1_akaze` | `switch_controller` | template | 472 | 40.6% | 28.1 | 11.2 (11.0-12.0) |
| `level1_akaze` | `img_query_1` | query | 855 | 48.4% | 50.9 | 13.2 (12.9-13.4) |
| `level1_akaze` | `img_query_2` | query | 5412 | 92.2% | 322.4 | 17.1 (16.9-17.7) |
| `level1_akaze` | `img_query_3` | query | 2173 | 78.1% | 129.4 | 14.5 (14.0-15.1) |
| `level1_sift` | `vitamin_c` | template | 157 | 54.7% | 78.5 | 3.6 (3.4-4.0) |
| `level1_sift` | `artclass_compact` | template | 563 | 76.6% | 281.5 | 5.2 (5.0-5.7) |
| `level1_sift` | `airpods_case` | template | 182 | 65.6% | 91.0 | 3.4 (3.2-3.5) |
| `level1_sift` | `switch_controller` | template | 303 | 48.4% | 151.5 | 9.3 (9.0-10.0) |
| `level1_sift` | `img_query_1` | query | 1924 | 79.7% | 962.0 | 14.2 (13.6-15.1) |
| `level1_sift` | `img_query_2` | query | 9047 | 100.0% | 4523.5 | 30.4 (29.1-32.8) |
| `level1_sift` | `img_query_3` | query | 2434 | 96.9% | 1217.0 | 15.7 (15.5-15.8) |

*Figure 2:* Masked ROI keypoints projected back onto `img_train.jpg`, showing how ORB clusters on high-contrast corners while AKAZE and SIFT distribute keypoints across object textures.

![Part 1 Training Template Keypoints](assets/part1_templates_coverage.png)

*Figure 3:* Keypoint distributions and 8×8 grid coverage (shaded green) across `img_query_1`, `img_query_2`, and `img_query_3`.

![Part 1 Query Keypoints & Coverage](assets/part1_queries_coverage.png)

## 3. Keypoint Budget Sweep (500 / 1000 / 3000)

Caveat: `ORB` and `SIFT` cap via `nfeatures`, whereas `AKAZE` is capped post-extraction by keeping the strongest responses.

| Method | Budget | Mean Query Kps | Mean 8x8 Cov % | Mean Median ms |
| :--- | :---: | :---: | :---: | :---: |
| `level1_orb` | 500 | 500 | 33.9% | 7.15 |
| `level1_orb` | 1000 | 1000 | 40.1% | 8.22 |
| `level1_orb` | 3000 | 2990 | 62.0% | 8.18 |
| `level1_akaze` | 500 | 500 | 50.5% | 14.74 |
| `level1_akaze` | 1000 | 952 | 57.8% | 15.13 |
| `level1_akaze` | 3000 | 2009 | 69.8% | 15.05 |
| `level1_sift` | 500 | 500 | 58.9% | 12.15 |
| `level1_sift` | 1000 | 1000 | 66.7% | 13.44 |
| `level1_sift` | 3000 | 2453 | 85.4% | 15.94 |

*Figure 4:* Shows how capping maximum keypoints at 500, 1000, and 3000 trades off 8×8 spatial coverage against extraction time.

![Part 1 Keypoint Budget Sweep](assets/part1_budget_sweep.png)

## 4. Environment

| Setting | Value |
| :--- | :--- |
| OpenCV | `4.14.0` |
| Python | `3.11.17` |
| `cv2.getNumThreads()` | `10` |
| Platform / CPU | `Darwin arm64` (10 cores) |
| Timing runs | `5` (after 1 warm-up) |
| Date | `2026-12-02` |
