# Intelligent Electronic Waste Assessment and Recycling Using Deep Learning

**DS677 Deep Learning | Industry Application Track**

**Student:** Mathany Elhassan  
**Institution:** New Jersey Institute of Technology (NJIT)

## Project Overview

Electronic waste (e-waste) is a growing environmental challenge.
Many discarded electronic devices contain reusable, repairable,
or recyclable components.

This project investigates the use of deep learning for automatic
classification of electronic waste components from images.

The study compares ResNet50 and Vision Transformer (ViT-B/16),
evaluates classification performance, and investigates the
effect of training-data availability.

The long-term objective is to support automated electronic
waste assessment and circular-economy decision-support systems.

## Research Question

Can a Vision Transformer (ViT-B/16) achieve higher classification
performance than a ResNet50 baseline on ETID-v2 while maintaining
robustness under realistic image perturbations?

## Claim Statement

We hypothesize that a Vision Transformer (ViT-B/16) based
electronic waste assessment system can outperform a ResNet50
baseline in Accuracy and Macro-F1 while maintaining strong
robustness under image perturbations such as noise and rotation.

An additional data-scale study investigates whether ViT-B/16
performance improves as training-data availability increases.

## Dataset

**Dataset:** E-Tadweer Image Dataset Version 2 (ETID-v2)

| Property | Value |
|---|---:|
| Total images | 14,055 |
| Classes | 23 |
| Training images | 9,838 |
| Validation images | 2,108 |
| Test images | 2,109 |
| Random seed | 42 |

Example categories include Battery, Laptop, Mobile, Mouse,
Keyboard, PCB, Capacitor, Headphone, Resistor, LED,
and Charger Adaptor.

The experiments use fixed training, validation, and test
partitions to support reproducible evaluation.

## Models

### ResNet50 Baseline

ResNet50 was evaluated using transfer learning.

### Vision Transformer

The main architecture is ViT-B/16, initialized from:

`google/vit-base-patch16-224`

## Corrected Architecture Comparison

Both models were evaluated on the same 2,109-image held-out
test set.

| Metric | ResNet50 | ViT-B/16 |
|---|---:|---:|
| Accuracy | 98.625% | **98.767%** |
| Macro-Precision | 98.408% | **98.488%** |
| Macro-Recall | 98.039% | **98.436%** |
| Macro-F1 | 98.207% | **98.440%** |
| Correct predictions | 2,080 | **2,083** |

ViT-B/16 achieved slightly higher point estimates than ResNet50.

However, the observed improvements were small.

## Statistical Comparison

A paired comparison was conducted using an exact McNemar
test and a 5,000-sample paired bootstrap.

| Statistical measure | Result |
|---|---|
| Exact McNemar p-value | 0.735879 |
| Accuracy difference | +0.142 percentage points |
| Accuracy 95% bootstrap CI | [-0.379, +0.711] pp |
| Macro-F1 difference | +0.233 percentage points |
| Macro-F1 95% bootstrap CI | [-0.634, +1.075] pp |

Both confidence intervals include zero.

Therefore, the experiment demonstrates a small observed
ViT-B/16 advantage but does not establish statistically
significant architectural superiority.

## Corrected Data-Scale Study

ViT-B/16 was trained using nested, class-stratified subsets
of the fixed ETID-v2 training split.

The 25%, 50%, and 75% experiments were executed on
NJIT Wulver using SLURM batch jobs.

The 100% result comes from the earlier Kaggle experiment.

### Data-Scale Results

| Training fraction | Images | Test Accuracy | Test Macro-F1 |
|---|---:|---:|---:|
| 25% | 2,452 | 95.69% | 94.68% |
| 50% | 4,915 | 97.96% | 97.75% |
| 75% | 7,371 | 98.01% | 97.68% |
| 100% (Kaggle) | 9,838 | 98.77% | 98.44% |

Held-out Accuracy increased across the evaluated
training-data fractions.

Macro-F1 improved substantially overall but was not
strictly monotonic.

A small Macro-F1 decrease occurred between the
50% and 75% configurations.

The 100% reference was obtained in a different execution
environment, and full training-protocol equivalence
has not yet been established.

### Data-Scale Performance Figure

![ETID-v2 Data-Scale Performance](experiments/results/figures/etid_data_scale_performance.png)

Additional figures:

- [Accuracy by training fraction](experiments/results/figures/etid_data_scale_accuracy.png)
- [Macro-F1 by training fraction](experiments/results/figures/etid_data_scale_macro_f1.png)

## Wulver Batch Execution

The corrected data-scale experiments were executed using
SLURM job array:

`1773077`

| Task | Training fraction | Status |
|---|---:|---|
| 0 | 25% | COMPLETED |
| 1 | 50% | COMPLETED |
| 2 | 75% | COMPLETED |

All three tasks completed with exit code `0:0`.

### Reproducibility Files

- [Wulver experiment directory](experiments/wulver/data_scale/)
- [Training script](experiments/wulver/data_scale/run_data_scale.py)
- [SLURM array script](experiments/wulver/data_scale/data_scale_array.sbatch)
- [Training indices](experiments/wulver/data_scale/indices/)
- [Experiment configuration](experiments/wulver/data_scale/config/)
- [Experiment results](experiments/wulver/data_scale/results/)
- [SLURM execution logs](experiments/wulver/data_scale/logs/)
- [Data-scale summary](experiments/wulver/data_scale/results/data_scale_summary.csv)

## Robustness Study

The project also investigates robustness under image
perturbations.

### Gaussian Noise

- Noise level 0.05
- Noise level 0.10
- Noise level 0.20

### Rotation

- 15 degrees
- 30 degrees
- 45 degrees

Robustness artifacts are maintained separately under:

`experiments/robustness/`

## Repository Structure

```text
README.md
src/
experiments/
    baseline/
    data_scale/
    results/
        figures/
        summary/
    robustness/
    vit/
    wulver/
        data_scale/
            config/
            indices/
            results/
            logs/
report/
demo/
```

## Interpretation

The corrected architecture comparison found slightly
higher ViT-B/16 Accuracy and Macro-F1 than ResNet50,
but paired statistical analysis did not establish
a reliable architecture-level advantage.

The data-scale experiments showed a positive overall
relationship between training-data availability and
held-out classification performance.

Accuracy increased across the evaluated fractions,
while Macro-F1 exhibited a small non-monotonic change.

## Future Work

Future work includes:

- Repeated training across multiple random seeds.
- Additional robustness evaluation.
- Further investigation of class-level errors.
- Verification of full protocol equivalence across
  execution environments.
- Development of a circular-economy decision-support layer.
---

# Final ETID-v2 Research Results

## Project Overview

This project investigates electronic waste image
classification using ResNet50 and ViT-B/16.

The controlled experiments were conducted on
NJIT Wulver using the ETID-v2 dataset.

## Dataset

- Total images: 14,055
- Classes: 23
- Training: 9,838
- Validation: 2,108
- Test: 2,109

## Final Model Comparison

| Metric | ResNet50 | ViT-B/16 |
|---|---:|---:|
| Test Accuracy | 98.8146% | 98.7198% |
| Test Macro-F1 | 98.0691% | 98.5419% |
| Correct Predictions | 2,084 | 2,082 |

## Statistical Findings

- Exact McNemar p-value: 0.850554
- Paired bootstrap: 5,000 resamples
- No statistically established clean-test superiority.

## Robustness Findings

### Gaussian Noise

ViT-B/16 retained higher Accuracy and Macro-F1
at noise levels 0.05, 0.10, and 0.20.

### Rotation

ResNet50 retained higher Accuracy and Macro-F1
at 15, 30, and 45 degrees.

## Scientific Conclusion

The experiments demonstrate perturbation-dependent
robustness.

ViT-B/16 was more resistant to Gaussian noise,
while ResNet50 was more stable under rotation.

Neither architecture was universally superior.

## Project Navigation

- [Source Code](src/)
- [Experiments](experiments/)
- [Wulver Experiments](experiments/wulver/)
- [Data-Scale Study](experiments/wulver/data_scale/)
- [Full-Data and Robustness Replication](experiments/wulver/robustness_replication/)
- [Robustness Results](experiments/wulver/robustness_replication/results/robustness/)
- [Statistical Results](experiments/wulver/robustness_replication/results/paired_bootstrap_results.json)
- [Research Figures](experiments/results/figures/)
- [Final Report and Presentation](report/final/)
- [Proposed Demo](demo/)

## Reproducibility

The repository includes training scripts,
evaluation scripts, fixed data split indices,
experimental metrics, statistical results,
and SLURM execution logs.

Large model checkpoints and the original dataset
are retained outside GitHub.

## Project Status

- Model training: Completed
- Data-scale experiments: Completed
- Statistical evaluation: Completed
- Gaussian noise robustness: Completed
- Rotation robustness: Completed
- Research figures: Completed
- Interactive demo: Proposed, not implemented
## Author

**Mathany Elhassan**

DS677 Deep Learning  
New Jersey Institute of Technology (NJIT)
