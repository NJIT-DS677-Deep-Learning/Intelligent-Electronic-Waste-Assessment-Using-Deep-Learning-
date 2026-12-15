# Controlled Robustness Replication Results

This directory contains the final experimental results
from the ETID-v2 full-data replication conducted on
NJIT Wulver.

## Dataset

- Total images: 14,055
- Classes: 23
- Training images: 9,838
- Validation images: 2,108
- Test images: 2,109

## Models

- ResNet50
- Vision Transformer (ViT-B/16)

## Experimental Results

| Model | Test Accuracy | Test Macro-F1 |
|---|---:|---:|
| ResNet50 | 98.81% | 98.07% |
| ViT-B/16 | 98.72% | 98.54% |

## Statistical Evaluation

- Exact McNemar p-value: 0.850554
- Paired bootstrap resamples: 5,000
- Accuracy difference (ViT minus ResNet50): -0.0948 percentage points
- Macro-F1 difference: +0.4728 percentage points

Neither paired-bootstrap confidence interval excluded zero.

## Files

- paired_bootstrap_results.json
- robustness/clean_results.csv
- robustness/noise_results.csv
- robustness/rotation_results.csv
- robustness/all_robustness_results.csv

## Reproducibility

The experiments used fixed ETID-v2 data partitions.

Trained model checkpoints are retained on Wulver
and are not uploaded to GitHub.
## Full-Data Model Results

### ResNet50

Directory: `resnet50_full/`

Contains the completed ResNet50 training and
held-out test evaluation results.

- Best epoch: 10
- Test accuracy: 98.8146%
- Test Macro-F1: 98.0691%
- Correct predictions: 2,084
- SLURM Job ID: 1778371

### Vision Transformer (ViT-B/16)

Directory: `vit_full/fraction_100/`

Contains the completed ViT-B/16 full-data training
and held-out test evaluation results.

- Best epoch: 6
- Test accuracy: 98.7198%
- Test Macro-F1: 98.5419%
- Correct predictions: 2,082
- SLURM Job ID: 1775585

### Available Artifacts

Each model directory contains:

- `results.json`
- `results.csv`
- `training_history.csv`
- `classification_report.csv`
- `confusion_matrix.csv`
- `test_predictions.csv`
- `class_weights.csv`

The trained model checkpoints remain on Wulver
and are intentionally excluded from GitHub.
