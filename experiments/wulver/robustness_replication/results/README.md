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
