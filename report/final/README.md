# Final Research Report and Presentation

## Intelligent Electronic-Waste Assessment Using Deep Learning

### A Comparative Study of ResNet50 and Vision Transformer Models on the ETID-v2 Dataset

**Student:** Mathany Elhassan  
**Course:** DS677 Deep Learning  
**Institution:** New Jersey Institute of Technology  
**Track:** Industry Application  
**Academic Year:** 2026

---

## Final Project Status

The controlled full-data replication and robustness
experiments have been completed successfully on NJIT Wulver.

The final research includes:

1. Introduction and Research Motivation
2. Literature Review
3. Research Questions and Hypotheses
4. ETID-v2 Dataset and Data Integrity
5. ResNet50 and ViT-B/16 Architectures
6. Training and Experimental Methodology
7. Clean-Test Architecture Comparison
8. Exact McNemar Statistical Analysis
9. Paired Bootstrap Confidence Intervals
10. Data-Scale Experiments
11. Gaussian Noise Robustness
12. Image Rotation Robustness
13. Performance Degradation Analysis
14. Confusion Matrix and Classification Report Analysis
15. Scientific Discussion
16. Limitations and Future Work
17. Conclusion
18. References and Reproducibility

## Final Clean-Test Results

| Metric | ResNet50 | ViT-B/16 |
|---|---:|---:|
| Accuracy | 98.8146% | 98.7198% |
| Macro-F1 | 98.0691% | 98.5419% |
| Correct Predictions | 2,084 | 2,082 |
| Best Epoch | 10 | 6 |

## Statistical Evaluation

- Exact McNemar p-value: 0.850554
- Paired bootstrap resamples: 5,000
- Accuracy difference (ViT minus ResNet50): -0.0948 percentage points
- Macro-F1 difference: +0.4728 percentage points

Neither paired-bootstrap 95% confidence interval excluded zero.

The clean-test comparison did not establish
statistically significant superiority for either model.

## Robustness Findings

### Gaussian Noise

ViT-B/16 achieved higher Accuracy and Macro-F1
at noise levels 0.05, 0.10, and 0.20.

### Image Rotation

ResNet50 achieved higher Accuracy and Macro-F1
at rotation angles 15, 30, and 45 degrees.

## Scientific Conclusion

The results demonstrate perturbation-dependent robustness.

ViT-B/16 was more resistant to Gaussian noise,
whereas ResNet50 was more stable under image rotation.

Neither architecture was universally superior.

## Final Deliverables

The final deliverables include:

- Academic research report (Word)
- Academic research report (PDF)
- Updated PowerPoint presentation
- Presentation speaker guide

## Experimental Evidence

All experimental scripts, metrics, statistical results,
classification reports, confusion matrices, and
successful SLURM logs are documented under:

`../../experiments/wulver/`

Final research figures are available under:

`../../experiments/results/figures/`

## Reproducibility

The full-data training and robustness evaluation
were performed using fixed ETID-v2 dataset partitions.

Trained checkpoints remain on Wulver and are
not uploaded to GitHub.

## Status

**Experimental evaluation: COMPLETED**

**Final research report: Prepared**

**Final presentation: Prepared**
