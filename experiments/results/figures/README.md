## Final Robustness Evaluation

The robustness experiments were completed on NJIT Wulver
using the full-data ResNet50 and ViT-B/16 checkpoints.

Both models were evaluated on the same 2,109-image
held-out ETID-v2 test partition.

### Gaussian Noise Results

| Noise Level | ResNet50 Accuracy | ViT Accuracy |
|---|---:|---:|
| Clean | 98.81% | 98.72% |
| 0.05 | 93.84% | 95.40% |
| 0.10 | 80.18% | 90.66% |
| 0.20 | 44.52% | 76.67% |

### Rotation Results

| Rotation | ResNet50 Accuracy | ViT Accuracy |
|---|---:|---:|
| 15 degrees | 98.39% | 97.96% |
| 30 degrees | 98.15% | 97.11% |
| 45 degrees | 97.91% | 96.30% |

### Final Robustness Figures

- [Gaussian Noise Accuracy](robustness_noise_accuracy.png)
- [Gaussian Noise Macro-F1](robustness_noise_macro_f1.png)
- [Rotation Accuracy](robustness_rotation_accuracy.png)
- [Rotation Macro-F1](robustness_rotation_macro_f1.png)
- [Robustness Degradation Comparison](robustness_degradation_comparison.png)

### Interpretation

ViT-B/16 demonstrated greater resistance to Gaussian noise
at all three evaluated noise levels.

ResNet50 demonstrated greater stability under image rotation
at 15, 30, and 45 degrees.

These results indicate that robustness is perturbation-dependent.
Neither architecture was universally superior.

### Statistical Comparison

The controlled full-data Wulver replication produced:

- Exact McNemar p-value: 0.850554
- Accuracy difference (ViT minus ResNet50): -0.0948 percentage points
- Macro-F1 difference: +0.4728 percentage points

Neither paired-bootstrap confidence interval excluded zero.

Therefore, the clean-test comparison did not establish
statistically significant superiority for either architecture.gures should be used for the final report.Experiment figures.
