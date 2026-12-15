# ETID-v2: Final Wulver Data-Scale Results

## Overview

This directory contains the completed ViT-B/16
data-scale experiments conducted on NJIT Wulver.

The experiments evaluate how training dataset size
affects classification performance on ETID-v2.

## Dataset

- Total images: 14,055
- Number of classes: 23
- Full training partition: 9,838 images
- Validation partition: 2,108 images
- Held-out test partition: 2,109 images
- Random seed: 42

## Experimental Configuration

- Architecture: ViT-B/16
- Pretrained model: google/vit-base-patch16-224
- Epochs: 10
- Batch size: 32
- Optimizer: AdamW
- Learning rate: 2e-5
- Weight decay: 0.01
- Scheduler: CosineAnnealingLR
- Loss: Weighted Cross-Entropy
- Checkpoint selection: Validation Macro-F1

## Final Data-Scale Results

| Training Fraction | Training Images | Test Accuracy | Test Macro-F1 |
|---|---:|---:|---:|
| 25% | 2,452 | 95.685% | 94.677% |
| 50% | 4,915 | 97.961% | 97.751% |
| 75% | 7,371 | 98.009% | 97.683% |
| 100% | 9,838 | 98.720% | 98.542% |

## Result Directories

### 25% Training

`fraction_25/`

### 50% Training

`fraction_50/`

### 75% Training

`fraction_75/`

### 100% Training

The completed full-data ViT-B/16 experiment is stored at:

`../../robustness_replication/results/vit_full/fraction_100/`

The 100% model was trained on Wulver using the
same data-scale training script.

## Result Files

Each completed fraction includes:

- results.json
- results.csv
- training_history.csv
- classification_report.csv
- confusion_matrix.csv
- test_predictions.csv
- class_weights.csv

## Interpretation

Test accuracy improved as training data increased.

Macro-F1 improved overall but was not strictly
monotonic, with a small decrease between
the 50% and 75% training fractions.

The results suggest that increased training data
generally benefits ViT-B/16 performance.

However, these experiments used a single training seed,
so repeated runs would be needed to quantify
training variability.

## Reproducibility

The experiments used fixed nested class-stratified
training subsets and identical validation and test
partitions.

The 25%, 50%, and 75% experiments were completed
using Wulver SLURM array job 1773077.

The 100% experiment was completed using
Wulver job 1775585.

Large model checkpoints are retained on Wulver
and are not uploaded to GitHub.
