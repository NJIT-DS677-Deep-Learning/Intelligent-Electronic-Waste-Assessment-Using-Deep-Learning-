ETID-v2 Experimental Figures
This directory contains figures generated from the ETID-v2 classification experiments.

Corrected Data-Scale Sweep
The corrected ViT-B/16 data-scale experiment evaluates nested, class-stratified training subsets.

Final Figures
etid_data_scale_performance.png

Combined Test Accuracy and Macro-F1 comparison.
etid_data_scale_accuracy.png

Held-out Accuracy across training fractions.
etid_data_scale_macro_f1.png

Held-out Macro-F1 across training fractions.
Experimental Results
Training Fraction	Images	Test Accuracy	Test Macro-F1
25%	2,452	95.69%	94.68%
50%	4,915	97.96%	97.75%
75%	7,371	98.01%	97.68%
100%	9,838	98.77%	98.44%
The 25%, 50%, and 75% experiments were executed on NJIT Wulver using SLURM batch jobs.

The 100% reference was obtained from an earlier Kaggle experiment. Full protocol equivalence has not yet been established.

Interpretation
Held-out Accuracy increased with training-data availability.

Macro-F1 improved substantially overall but was not strictly monotonic, with a small decrease between the 50% and 75% configurations.

Previous Figures
Earlier exploratory figures are retained for reproducibility. The corrected data-scale figures should be used for the final report.Experiment figures.
