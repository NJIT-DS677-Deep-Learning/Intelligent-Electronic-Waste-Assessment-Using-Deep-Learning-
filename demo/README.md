# ETID-v2 Electronic Waste Classification Demo

## Project Overview

This directory documents the proposed demonstration
interface for the Intelligent Electronic-Waste Assessment
Using Deep Learning project.

The project compares two image classification architectures:

- ResNet50
- Vision Transformer (ViT-B/16)

Both models were trained and evaluated on the ETID-v2
dataset using NJIT Wulver computing resources.

## Proposed Demo Functionality

The demonstration interface is designed to support:

1. Uploading an electronic component image.
2. Selecting ResNet50 or ViT-B/16.
3. Running image classification.
4. Displaying the predicted component category.
5. Displaying model confidence scores.
6. Comparing predictions from both architectures.

## Dataset

- Dataset: ETID-v2
- Total images: 14,055
- Number of classes: 23
- Training images: 9,838
- Validation images: 2,108
- Test images: 2,109

## Final Model Performance

| Model | Test Accuracy | Test Macro-F1 |
|---|---:|---:|
| ResNet50 | 98.81% | 98.07% |
| ViT-B/16 | 98.72% | 98.54% |

## Robustness Findings

The controlled Wulver experiments demonstrated:

- Greater Gaussian noise resistance for ViT-B/16.
- Greater rotation stability for ResNet50.
- No statistically established clean-test superiority
  for either architecture.

## Current Implementation Status

**Status: Proposed prototype, not yet implemented.**

The full-data models and evaluation scripts are complete.

However, an interactive user interface has not yet been
implemented or validated.

## Experimental Evidence

Final experiments are documented in:

`../experiments/wulver/robustness_replication/`

Figures are available in:

`../experiments/results/figures/`

## Future Implementation

A future demonstration could use Streamlit to provide
an image-upload interface and model selection controls.

Before deployment, the application would require:

- Model checkpoint loading
- Correct model-specific preprocessing
- Input validation
- Confidence calibration
- Unknown-category handling
- Human review for safety-sensitive decisions

## Important Limitation

The proposed interface is intended for educational
demonstration of electronic component classification.

It is not a validated automated recycling or
hazardous-material assessment system.
