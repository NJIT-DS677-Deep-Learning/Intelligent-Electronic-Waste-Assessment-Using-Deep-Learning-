# Controlled ETID-v2 Robustness Replication

## Overview

This directory contains the controlled full-data replication
of ResNet50 and ViT-B/16 on the ETID-v2 dataset.

Both models were trained using the same fixed training,
validation, and test partitions.

## Dataset

- Total images: 14,055
- Classes: 23
- Training images: 9,838
- Validation images: 2,108
- Test images: 2,109

## Models

| Model | Best Epoch | Test Accuracy | Test Macro-F1 |
|---|---:|---:|---:|
| ResNet50 | 10 | 98.81% | 98.07% |
| ViT-B/16 | 6 | 98.72% | 98.54% |

## Statistical Evaluation

- Exact McNemar p-value: 0.850554
- Paired bootstrap resamples: 5,000
- Accuracy difference (ViT minus ResNet50): -0.0948 percentage points
- Macro-F1 difference: +0.4728 percentage points

Neither paired-bootstrap confidence interval excluded zero.

## Gaussian Noise Robustness

| Noise Level | ResNet50 Accuracy | ViT Accuracy |
|---|---:|---:|
| 0.05 | 93.84% | 95.40% |
| 0.10 | 80.18% | 90.66% |
| 0.20 | 44.52% | 76.67% |

## Rotation Robustness

| Rotation | ResNet50 Accuracy | ViT Accuracy |
|---|---:|---:|
| 15 degrees | 98.39% | 97.96% |
| 30 degrees | 98.15% | 97.11% |
| 45 degrees | 97.91% | 96.30% |

## Interpretation

ViT-B/16 demonstrated greater resistance to Gaussian noise
under the evaluated conditions.

ResNet50 demonstrated greater stability under image rotation.

The clean-test architecture comparison did not establish
statistically significant superiority for either model.

## Reproducibility

The experiments were executed on NJIT Wulver using
NVIDIA A100 MIG GPUs and SLURM batch jobs.

### Successful Jobs

- ViT full training: 1775585
- ResNet50 full training: 1778371
- Clean evaluation: 1778561
- Full robustness evaluation: 1778629

## Checkpoints

Trained model checkpoints are stored on Wulver and are
not committed to GitHub because of their large file sizes.
