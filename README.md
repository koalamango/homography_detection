# Homography-Based Object Detection

A modular computer vision pipeline for detecting and localising known planar objects in query images. The pipeline extracts object templates from a reference training image, computes local keypoints and descriptors, matches correspondences against a query image with outlier filtering, estimates a robust homography matrix, and projects bounding-box corners into the query frame.

## Contributors

- Richard Clark
- Oshanda Fernando
- Tyrone Sequeira
- Jessie W (baseline (level 1), pipeline integration, benchmarking)

## Repository Structure

```text
homography_detection/
├── baseline/                   # Training template cropping/masking & Level 1 baseline features (ORB, AKAZE, SIFT)
├── utils/                      # Shared types, ROI/preset config, I/O, geometry, and visualisations
├── data/                       # Reference training and query images
├── benchmark/                  # Stage-level and end-to-end benchmark reports
├── output/                     # Generated detection JSON, overlays, and keypoint plots
├── run_detection.py            # Detection API (detect_query_1/2/3) and CLI entrypoint
├── run_benchmark.py            # Multi-method accuracy, runtime, and memory benchmark
├── environment.yml             # Conda environment specification
└── requirements.txt            # Pip package requirements
```

## Installation & Requirements

Requires Python **3.10+** with `opencv-python`, `numpy`, and `matplotlib`:

```bash
# Conda
conda env create -f environment.yml
conda activate homography_detection

# Or pip
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run detection or benchmarking:

```bash
python run_detection.py
python run_benchmark.py
```

## Pipeline Architecture

### Baseline (Level 1)

- **Template Preparation (`baseline/templates.py`):** Crops each object ROI and applies an optional polygon mask to exclude neighbouring background.
- **Feature Extraction (`baseline/features.py`):** Compares standard **ORB**, **AKAZE**, and **SIFT** detectors; **`level1_orb` (ORB)** is used as the current default baseline for its speed while awaiting higher-level methods.

### Input / Output & Assumptions

- **Inputs:** A reference training image with known object ROIs (configured in `utils/config.py`) and one or more uncropped query images.
- **Outputs:** JSON bounding-box corners (`[TL, TR, BR, BL]`, or `null` if absent), runtime/memory telemetry, overlay plots, and benchmark summaries.
- **Assumptions:** Objects are treated as approximately planar; no external object-detection models or query-image location manipulation are used.


## Benchmarking

`run_benchmark.py` supports separate per-stage evaluation and end-to-end pipeline comparison across runtime, memory footprint, keypoint coverage, and detection accuracy:

```bash
python run_benchmark.py --stage <part-name>
python run_benchmark.py --stage pipeline
```

Full reports, CSV tables, and comparison charts are saved in [`benchmark/`](benchmark/).