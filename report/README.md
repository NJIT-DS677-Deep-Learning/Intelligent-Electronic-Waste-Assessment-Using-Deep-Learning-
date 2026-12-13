# Project Reports

## Intelligent Electronic Waste Assessment and Recycling Using Deep Learning

**Student:** Mathany Elhassan  
**Course:** DS677 Deep Learning  
**Institution:** New Jersey Institute of Technology

## Documentation

This directory contains the project reports and supporting
documentation for the ETID-v2 electronic waste classification study.

## Final Experimental Status

The following experiments have been completed:

- ResNet50 baseline evaluation.
- ViT-B/16 evaluation.
- Corrected architecture comparison.
- Exact McNemar statistical test.
- Paired bootstrap analysis.
- ViT-B/16 data-scale experiments.
- NJIT Wulver SLURM batch execution.

## Data-Scale Results

| Training Fraction | Test Accuracy | Test Macro-F1 |
|---|---:|---:|
| 25% | 95.69% | 94.68% |
| 50% | 97.96% | 97.75% |
| 75% | 98.01% | 97.68% |
| 100% (Kaggle reference) | 98.77% | 98.44% |

## Supporting Evidence

### Experimental Results

`../experiments/wulver/data_scale/results/`

### Wulver Execution Logs

`../experiments/wulver/data_scale/logs/`

### Figures

`../experiments/results/figures/`

## Report Status

The final report consolidates architecture comparison,
statistical evaluation, data-scale experiments, robustness
analysis, limitations, and future work.
