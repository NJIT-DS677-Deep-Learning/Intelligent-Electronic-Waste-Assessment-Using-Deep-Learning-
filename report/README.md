# Project Reports

## Intelligent Electronic-Waste Assessment Using Deep Learning

### A Comparative Study of ResNet50 and Vision Transformer Models on the ETID-v2 Dataset

**Student:** Mathany Elhassan  
**Course:** DS677 Deep Learning  
**Institution:** New Jersey Institute of Technology  
**Project Track:** Industry Application  
**Academic Year:** 2026

---

## Overview

This directory contains the research reports and final
presentation for the ETID-v2 electronic waste classification
project.

The study compares ResNet50 and ViT-B/16 using controlled
experiments conducted on NJIT Wulver.

The final research includes:

- Architecture comparison
- Full-data model replication
- Exact McNemar statistical testing
- Paired bootstrap confidence intervals
- Data-scale sensitivity analysis
- Gaussian noise robustness
- Image rotation robustness
- Reproducibility and experimental limitations

## Dataset

| Partition | Images |
|---|---:|
| Training | 9,838 |
| Validation | 2,108 |
| Test | 2,109 |
| Total | 14,055 |

The dataset contains 23 electronic waste categories.

## Final Clean-Test Results

| Metric | ResNet50 | ViT-B/16 |
|---|---:|---:|
| Accuracy | 98.8146% | 98.7198% |
| Macro-F1 | 98.0691% | 98.5419% |
| Correct Predictions | 2,084 | 2,082 |
| Best Epoch | 10 | 6 |

## Statistical Analysis

The exact McNemar test produced:

**p = 0.850554**

The paired bootstrap analysis used 5,000 resamples.

Neither 95% bootstrap confidence interval excluded zero.

Therefore, the clean-test comparison did not establish
statistically significant superiority for either architecture.

## Final Data-Scale Results

| Training Fraction | Accuracy | Macro-F1 |
|---|---:|---:|
| 25% | 95.69% | 94.68% |
| 50% | 97.96% | 97.75% |
| 75% | 98.01% | 97.68% |
| 100% | 98.72% | 98.54% |

All four results use the Wulver experimental pipeline.

## Gaussian Noise Robustness

| Noise Level | ResNet50 Accuracy | ViT Accuracy |
|---|---:|---:|
| Clean | 98.81% | 98.72% |
| 0.05 | 93.84% | 95.40% |
| 0.10 | 80.18% | 90.66% |
| 0.20 | 44.52% | 76.67% |

ViT-B/16 demonstrated greater resistance to Gaussian
noise under the evaluated conditions.

## Rotation Robustness

| Rotation | ResNet50 Accuracy | ViT Accuracy |
|---|---:|---:|
| 15 degrees | 98.39% | 97.96% |
| 30 degrees | 98.15% | 97.11% |
| 45 degrees | 97.91% | 96.30% |

ResNet50 demonstrated greater stability under image rotation.

## Scientific Conclusion

The controlled experiments revealed perturbation-dependent
robustness characteristics.

ViT-B/16 performed better under Gaussian noise, whereas
ResNet50 maintained stronger performance under rotation.

Neither architecture demonstrated statistically significant
superiority in the clean-test comparison.

## Final Deliverables

The final report and presentation are located in:

`final/`

## Supporting Evidence

### Data-Scale Results

[Wulver Data-Scale Results](../experiments/wulver/data_scale/results/)

### Full-Data Model Results

[Wulver Full-Data Replication](../experiments/wulver/robustness_replication/results/)

### Robustness Results

[Final Robustness Evaluation](../experiments/wulver/robustness_replication/results/robustness/)

### Statistical Results

[Paired Bootstrap Results](../experiments/wulver/robustness_replication/results/paired_bootstrap_results.json)

### Figures

[Experimental Figures](../experiments/results/figures/)

### Execution Logs

[Wulver Execution Logs](../experiments/wulver/robustness_replication/logs/)

## Reproducibility

Training and evaluation scripts, experimental configurations,
statistical results, prediction records, confusion matrices,
classification reports, and SLURM execution logs are documented
in the repository.

Large trained model checkpoints remain on Wulver and are
not uploaded to GitHub.
