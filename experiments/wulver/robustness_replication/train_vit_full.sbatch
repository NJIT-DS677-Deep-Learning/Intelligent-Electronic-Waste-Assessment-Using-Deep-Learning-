#!/bin/bash -l
#SBATCH --job-name=etid_vit_full
#SBATCH --output=experiments/wulver/robustness_replication/logs/vit_full_%j.out
#SBATCH --error=experiments/wulver/robustness_replication/logs/vit_full_%j.err
#SBATCH --partition=course_gpu
#SBATCH --account=2026-fall-ds-677-ikoutis-moe
#SBATCH --qos=course
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a100_10g:1

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
EXPERIMENT_DIR="${PROJECT_ROOT}/experiments/wulver/data_scale"
ROBUSTNESS_DIR="${PROJECT_ROOT}/experiments/wulver/robustness_replication"

PYTHON_ENV="/course/2026/fall/ds/677/ikoutis/moe/envs/ds677x"
PYTHON_EXECUTABLE="${PYTHON_ENV}/bin/python"

export LD_LIBRARY_PATH="${PYTHON_ENV}/lib:${LD_LIBRARY_PATH:-}"

DATASET_ROOT="${ETID_DATASET_ROOT:?ETID_DATASET_ROOT is required}"

echo "=================================================="
echo "ETID-v2 ViT-B/16 Full-Data Replication"
echo "=================================================="

echo "Host: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Dataset: ${DATASET_ROOT}"

"${PYTHON_EXECUTABLE}" --version

nvidia-smi

"${PYTHON_EXECUTABLE}" "${EXPERIMENT_DIR}/run_data_scale.py" \
    --dataset-root "${DATASET_ROOT}" \
    --indices-dir "${EXPERIMENT_DIR}/indices" \
    --output-root "${ROBUSTNESS_DIR}/results/vit_full" \
    --percentage 100 \
    --epochs 10 \
    --batch-size 32 \
    --learning-rate 2e-5 \
    --weight-decay 0.01 \
    --num-workers 4 \
    --seed 42

echo "VIT FULL-DATA REPLICATION COMPLETED SUCCESSFULLY"
