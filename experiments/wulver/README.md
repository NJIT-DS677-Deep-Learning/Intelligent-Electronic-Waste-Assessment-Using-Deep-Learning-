# NJIT Wulver: Final ETID-v2 Experiments

## Overview

This directory documents the controlled experiments
performed on NJIT Wulver for the DS677 Deep Learning
final project.

The project compares ResNet50 and ViT-B/16 for
electronic waste image classification.

## Dataset

- Dataset: ETID-v2
- Total images: 14,055
- Classes: 23
- Training: 9,838 images
- Validation: 2,108 images
- Test: 2,109 images
- Random seed: 42

## Experiment Directories

### Data-Scale Study

[data_scale/](data_scale/)

Contains the ViT-B/16 training experiments using
25%, 50%, 75%, and 100% of the training partition.

### Controlled Full-Data Replication

[robustness_replication/](robustness_replication/)

Contains:

- Full-data ResNet50 training
- Full-data ViT-B/16 training
- Clean test evaluation
- Exact McNemar test
- Paired bootstrap analysis
- Gaussian noise robustness
- Rotation robustness

## Final Clean-Test Results

| Metric | ResNet50 | ViT-B/16 |
|---|---:|---:|
| Accuracy | 98.8146% | 98.7198% |
| Macro-F1 | 98.0691% | 98.5419% |
| Correct predictions | 2,084 | 2,082 |
| Best epoch | 10 | 6 |

## Statistical Evaluation

- Exact McNemar p-value: 0.850554
- Paired bootstrap: 5,000 resamples
- Accuracy difference (ViT minus ResNet50): -0.0948 percentage points
- Macro-F1 difference: +0.4728 percentage points

Both 95% bootstrap confidence intervals included zero.

Therefore, the clean-test comparison did not establish
statistically significant superiority for either model.

## Robustness Findings

### Gaussian Noise

ViT-B/16 retained higher Accuracy and Macro-F1
at noise levels 0.05, 0.10, and 0.20.

### Image Rotation

ResNet50 retained higher Accuracy and Macro-F1
at rotation angles 15, 30, and 45 degrees.

## Successful SLURM Jobs

| Job ID | Experiment |
|---|---|
| 1775585 | Full-data ViT training |
| 1778371 | Full-data ResNet50 training |
| 1778561 | Clean evaluation |
| 1778629 | Complete robustness evaluation |

All four jobs completed with exit code 0:0.

## Reproducibility

The experiment directories contain training scripts,
evaluation scripts, configuration files, prediction
records, classification reports, confusion matrices,
metrics, figures, and SLURM execution logs.

Large model checkpoints and the original image dataset
are retained outside GitHub.

