#!/bin/bash -l

#SBATCH --job-name=etid_anchor
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00

echo "Running replication anchor"

python src/replication_anchor.py
