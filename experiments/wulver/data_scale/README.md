Corrected ViT-B/16 Data-Scale Sweep
This directory contains the corrected ETID-v2 data-scale perturbation study for ViT-B/16.

Fixed Experimental Protocol
Dataset: ETID-v2
Number of classes: 23
Training split: 9,838 images
Validation split: 2,108 images
Held-out test split: 2,109 images
Random seed: 42
Model: google/vit-base-patch16-224
Epochs: 10
Batch size: 32
Optimizer: AdamW
Initial learning rate: 2e-5
Weight decay: 0.01
Selection metric: validation Macro-F1
Loss: weighted cross-entropy
Nested Training Subsets 
Fraction	Training images	Minimum class count
25% 	2,452 	19
50% 	4,915 	39
75%	  7,371	  58
100%	9,838 	78
The subsets are class-stratified and nested:

25% subset ⊂ 50% subset ⊂ 75% subset ⊂ 100% training split

No validation or test image appears in any training subset.

Directory Contents 

run_data_scale.py: ViT-B/16 training and evaluation program. 

data_scale_array.sbatch: Wulver SLURM job array.

requirements-wulver.txt: Python dependencies.

indices/: fixed training, validation, and test indices.

config/: manifests and experiment metadata. 

results/: completed data-scale result artifacts.

logs/: SLURM standard-output and standard-error logs.

The 25%, 50%, and 75% configurations are submitted as a SLURM job array. The corrected full-data ViT-B/16 result is used as the 100% reference point.

Completed Wulver Experiments
The corrected ViT-B/16 data-scale sweep was executed successfully using SLURM job array 1773077.

Task	Training Fraction	Images	Status
0	25%	2,452	COMPLETED
1	50%	4,915	COMPLETED
2	75%	7,371	COMPLETED
All three tasks completed with exit code 0:0.

Results
Results are stored in:

results/fraction_25/
results/fraction_50/
results/fraction_75/
results/data_scale_summary.csv
Execution Logs
Successful SLURM logs are stored in:

logs/etid_vit_scale_1773077_0.out
logs/etid_vit_scale_1773077_0.err
logs/etid_vit_scale_1773077_1.out
logs/etid_vit_scale_1773077_1.err
logs/etid_vit_scale_1773077_2.out
logs/etid_vit_scale_1773077_2.err
Figures
The final data-scale figures are available in:

experiments/results/figures/

The 100% reference comes from the earlier Kaggle experiment and should be interpreted with that methodological limitation.
