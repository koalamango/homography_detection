# End-to-End Pipeline Benchmark

Compares registered pipeline presets across `img_query_1` (1 object), `img_query_2` (2 objects), and `img_query_3` (4 objects) — **7 present** and **5 absent** instances.

## 1. Overall Pipeline Comparison

| Method | TP / 7 | FP | Precision | Recall | Extract (ms) | Match (ms) | Homog (ms) | Total (ms) | Peak Mem (KB) | Desc Mem (KB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `level1_orb` | 0/7 | 0 | 0.00 | 0.00 | 8.2 | 0.0 | 0.0 | 8.3 | 677.4 | 311.7 |
| `level1_akaze` | 0/7 | 0 | 0.00 | 0.00 | 14.7 | 0.0 | 0.0 | 14.8 | 1037.9 | 240.8 |
| `level1_sift` | 0/7 | 0 | 0.00 | 0.00 | 19.6 | 0.0 | 0.0 | 19.7 | 5437.8 | 2836.7 |

## 2. Per-Query & Per-Object Breakdown

Cells report `Outcome inliers/good_matches` (`0/0` while Parts 2–4 are pending).

| Query | Object | Expected | `level1_orb` | `level1_akaze` | `level1_sift` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `img_query_1` | `vitamin_c` | Absent | TN (0/0) | TN (0/0) | TN (0/0) |
| `img_query_1` | `artclass_compact` | Absent | TN (0/0) | TN (0/0) | TN (0/0) |
| `img_query_1` | `airpods_case` | Present | FN (0/0) | FN (0/0) | FN (0/0) |
| `img_query_1` | `switch_controller` | Absent | TN (0/0) | TN (0/0) | TN (0/0) |
| `img_query_2` | `vitamin_c` | Present | FN (0/0) | FN (0/0) | FN (0/0) |
| `img_query_2` | `artclass_compact` | Absent | TN (0/0) | TN (0/0) | TN (0/0) |
| `img_query_2` | `airpods_case` | Present | FN (0/0) | FN (0/0) | FN (0/0) |
| `img_query_2` | `switch_controller` | Absent | TN (0/0) | TN (0/0) | TN (0/0) |
| `img_query_3` | `vitamin_c` | Present | FN (0/0) | FN (0/0) | FN (0/0) |
| `img_query_3` | `artclass_compact` | Present | FN (0/0) | FN (0/0) | FN (0/0) |
| `img_query_3` | `airpods_case` | Present | FN (0/0) | FN (0/0) | FN (0/0) |
| `img_query_3` | `switch_controller` | Present | FN (0/0) | FN (0/0) | FN (0/0) |

*Figure 1:* End-to-end recall and per-stage latency breakdown across registered presets (recall, matching, and homography bars populate once Parts 2–4 are integrated).

![Pipeline Comparison](assets/pipeline_comparison.png)
