# ETID-v2 Deep Learning Experiments

This directory contains the experimental work conducted
for the DS677 Deep Learning final project at the
New Jersey Institute of Technology.

## Project Overview

The project compares ResNet50 and Vision Transformer
(ViT-B/16) models for electronic waste image classification
using the ETID-v2 dataset.

The dataset contains 14,055 images across 23 classes.

## Experimental Organization

### 1. Baseline Experiments

Directory: `baseline/`

Contains the original ResNet50 baseline experiments.

### 2. Vision Transformer Experiments

Directory: `vit/`

Contains the original ViT-B/16 experiments.

### 3. Exploratory Data-Scale Experiments

Directory: `data_scale/`

Contains earlier data-scale experiment records.

### 4. Exploratory Robustness Experiments

Directory: `robustness/`

Contains earlier robustness documentation and artifacts.

These should not be confused with the completed
controlled Wulver robustness evaluation.

### 5. Experimental Figures

Directory: `results/figures/`

Contains classification, data-scale, Gaussian noise,
rotation, and performance-degradation figures.

### 6. Experimental Summaries

Directory: `results/summary/`

Contains earlier model comparison and replication summaries.

### 7. Controlled Wulver Experiments

Directory: `wulver/`

Contains the controlled and reproducible experiments
performed using NJIT Wulver computing resources.

The final experiments include:

- Full-data ResNet50 training
- Full-data ViT-B/16 training
- Data-scale evaluation
- Exact McNemar testing
- Paired bootstrap analysis
- Gaussian noise robustness
- Rotation robustness

## Final Wulver Results

| Metric | ResNet50 | ViT-B/16 |
|---|---:|---:|
| Test Accuracy | 98.81% | 98.72% |
| Test Macro-F1 | 98.07% | 98.54% |

## Statistical Analysis

Exact McNemar p-value: 0.850554

The paired bootstrap analysis used 5,000 resamples.

Neither model demonstrated statistically significant
superiority in the clean-test comparison.

## Robustness Findings

ViT-B/16 demonstrated greater resistance to Gaussian
noise under the evaluated conditions.

ResNet50 demonstrated greater stability under image
rotation.

Therefore, robustness was perturbation-dependent.

## Reproducibility

Experimental scripts, configurations, metrics, figures,
and successful SLURM logs are documented in the Wulver
experiment directories.

Large trained checkpoints and the original image dataset
are not stored in this GitHub repository.
