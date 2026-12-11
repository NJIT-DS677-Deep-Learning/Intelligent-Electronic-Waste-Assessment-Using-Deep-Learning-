Data-Scale Experiment Configuration
This directory contains the fixed metadata and manifests used by the corrected ETID-v2 ViT-B/16 data-scale perturbation study.

Files
scale_class_distribution.csv: class counts and percentages for each training fraction.
scale_manifest.csv: image-level membership records for the 25%, 50%, 75%, and 100% nested training subsets.
scale_experiment_metadata.json: model, optimization, split, and evaluation settings.
split_metadata.json: fixed ETID-v2 train, validation, and test split metadata.
The training subsets are class-stratified and nested. Validation and test membership remains fixed across all experiments.
