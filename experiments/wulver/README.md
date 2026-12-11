# Wulver Batch Experiments

This directory contains the scripts and execution artifacts used for Wulver-based experiments.

Contents:

- run_array.sbatch
- run_anchor.sbatch
- logs/

The objective of these scripts is to execute replication-anchor and model-evaluation jobs through the Wulver batch system.

The repository was successfully cloned and validated on the NJIT Wulver environment.
Corrected ETID-v2 ViT-B/16 Data-Scale Sweep
The corrected perturbation-study implementation is located in:

data_scale/
The experiment uses nested, class-stratified training subsets at 25%, 50%, 75%, and 100% of the fixed ETID-v2 training split.

The 25%, 50%, and 75% configurations are submitted through a Wulver SLURM job array. The corrected full-data ViT-B/16 experiment provides the 100% reference result.

Existing replication and earlier Wulver artifacts remain preserved outside data_scale/.
