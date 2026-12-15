# Source Code: Initial Implementation

## Overview

This directory contains the initial source code developed
during the ETID-v2 deep learning project.

The files are retained to document the development
of the original classification pipeline.

## Contents

- config.py: Initial configuration settings.
- dataset.py: Dataset loading utilities.
- train.py: Initial training implementation.
- evaluate.py: Initial evaluation implementation.
- perturbations.py: Initial image perturbation utilities.
- models/: ResNet50 and ViT model definitions.

## Important Note

The files in this directory represent the initial
implementation and should not be treated as the
authoritative scripts for the final experimental results.

## Final Reproducible Experiments

The completed experiments are documented in:

### Data-Scale Study

`../experiments/wulver/data_scale/`

### Full-Data Training and Robustness Evaluation

`../experiments/wulver/robustness_replication/`

These experiments include:

- Full-data ResNet50 training
- Full-data ViT-B/16 training
- Fixed train/validation/test partitions
- Gaussian noise evaluation
- Rotation evaluation
- Exact McNemar testing
- Paired bootstrap analysis

## Final Results

ResNet50 achieved 98.81% test accuracy.

ViT-B/16 achieved 98.72% test accuracy
and 98.54% Macro-F1.

The clean-test comparison did not establish
statistically significant superiority for either model.

ViT-B/16 demonstrated greater resistance to Gaussian noise,
while ResNet50 demonstrated greater stability under rotation.

## Reproducibility

Use the scripts and configurations in
`experiments/wulver/` to reproduce the final experiments.

The initial code is preserved for historical reference.
