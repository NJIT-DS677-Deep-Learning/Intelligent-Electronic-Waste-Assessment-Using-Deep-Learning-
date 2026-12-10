#!/bin/bash -l

#SBATCH --job-name=etid_array
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00

echo "Running ETID experiment"

python src/run_experiment.py
