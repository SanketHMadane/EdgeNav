# experiment_01

## Overview

- **Experiment ID:** `experiment_01`
- **Objective / Description:** Baseline 3-class YOLO26n navigation detector.
- **Collection timestamp (UTC):** 2026-12-23T11:39:48.505429+00:00
- **Metadata schema version:** 1
- **Source run directory:** `/kaggle/working/EdgeNav/runs/detect/runs/detect/yolo26n_navigation_baseline`
- **Git commit:** `28503c0e3c86725589648ade6997aa2bb78e9e0f`
- **Git branch:** `experiments`
- **Working tree dirty at collection:** Yes

## Dataset and Training Configuration

| Parameter | Value |
|---|---|
| Dataset config | data/processed/navigation/data.yaml |
| Base model | weights/yolo26n.pt |
| Task | detect |
| Epochs | 50 |
| Image size | 640 |
| Batch size | 16 |
| Early-stopping patience | 10 |
| Optimizer | auto |
| Initial learning rate (`lr0`) | 0.01000 |
| Final learning rate factor (`lrf`) | 0.01000 |
| Device | 0 |
| Data loader workers | 4 |
| Random seed | 0 |
| Run project | runs/detect |
| Run name | yolo26n_navigation_baseline |

Full training configuration (116 total parameters, 101 additional): [configs/args.yaml](configs/args.yaml).

## Validation Metrics

- **Epochs recorded:** 50

### Final Recorded Epoch

- **Epoch:** 50

| Metric | Value |
|---|---:|
| `metrics/precision(B)` | 0.87722 |
| `metrics/recall(B)` | 0.78990 |
| `metrics/mAP50(B)` | 0.84405 |
| `metrics/mAP50-95(B)` | 0.59754 |
| `val/box_loss` | 1.40422 |
| `val/cls_loss` | 0.88068 |
| `val/l1_loss` | 0.00574 |

## Best Epoch Selection

### Best Epoch by Ultralytics Fitness

- **Epoch:** 49
- **Selection criterion:** `highest_fitness`
- **Selection metric:** `fitness`
- **Fitness formula:** `0.1 * mAP50 + 0.9 * mAP50-95`
- **Source columns:** `metrics/mAP50(B)`, `metrics/mAP50-95(B)`
- **Fitness score:** 0.62297

| Metric | Value |
|---|---:|
| `metrics/precision(B)` | 0.87448 |
| `metrics/recall(B)` | 0.79174 |
| `metrics/mAP50(B)` | 0.84207 |
| `metrics/mAP50-95(B)` | 0.59862 |
| `val/box_loss` | 1.40699 |
| `val/cls_loss` | 0.88271 |
| `val/l1_loss` | 0.00588 |

### Best Epoch by mAP50-95

- **Epoch:** 49
- **Selection criterion:** `highest_map50_95`
- **Selection metric:** `metrics/mAP50-95(B)`

| Metric | Value |
|---|---:|
| `metrics/precision(B)` | 0.87448 |
| `metrics/recall(B)` | 0.79174 |
| `metrics/mAP50(B)` | 0.84207 |
| `metrics/mAP50-95(B)` | 0.59862 |
| `val/box_loss` | 1.40699 |
| `val/cls_loss` | 0.88271 |
| `val/l1_loss` | 0.00588 |

## Artifacts

### Published in Repository

| File | Description | Size | SHA-256 |
|---|---|---|---|
| [README.md](README.md) | Generated experiment summary | Generated | Not tracked in source metadata |
| [results/results.csv](results/results.csv) | Per-epoch training and validation metrics | 6.3 KiB (6,417 B) | `06cfb4d1169e8f27659479b807391ca3dc4006c190813a420a78485f1638ae30` |
| [configs/args.yaml](configs/args.yaml) | Full Ultralytics training configuration | 1.7 KiB (1,779 B) | `f969796bbc941b95f939a616d5b5975e33a9508bc962722308c3ad302c626b87` |
| [metadata.json](metadata.json) | Structured experiment metadata and hashes | Generated | Not tracked in source metadata |

### Model Checkpoints (External — Not Stored in Git)

Checkpoint binaries (`best.pt`, `last.pt`) are excluded from GitHub via `.gitignore` and remain in `outputs/artifacts_staging/experiment_01/` for upload to the private Kaggle Dataset.

| Checkpoint | Source Path | Size | SHA-256 |
|---|---|---|---|
| `best.pt` | `weights/best.pt` | 5.20 MiB (5,454,405 B) | `e5ef113d757e3bfd5526e4a8310f2a12e10ea2c722209a40541eb85062042010` |
| `last.pt` | `weights/last.pt` | 5.20 MiB (5,454,405 B) | `92588f857f576962632b3489c921a64490f610abe69fb4f98861f87a64e7c011` |

### Analysis Artifacts

A checkpoint comparison between `best.pt` and `last.pt` was performed and included below. The original YOLO training `results/results.csv` is unchanged.

| File | Description | Size | SHA-256 |
|---|---|---|---|
| [results/checkpoint_comparison.csv](results/checkpoint_comparison.csv) | Checkpoint comparison (`best.pt` vs `last.pt`) | 3.2 KiB (3,284 B) | `400df567e2219a6cbd165ff4e3fee14b52788be2d2fc65471fb0a4ba9cdf6fd1` |

## Notes

This file was generated automatically from `metadata.json`. No experimental conclusions or dataset findings have been inferred.
