#!/bin/bash -l
#SBATCH --job-name=etid_vit_scale
#SBATCH --output=experiments/wulver/logs/%x_%A_%a.out
#SBATCH --error=experiments/wulver/logs/%x_%A_%a.err
#SBATCH --partition=course_gpu
#SBATCH --account=REPLACE_WITH_YOUR_COURSE_ACCOUNT
#SBATCH --qos=course
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --array=0-2%1

set -euo pipefail

FRACTIONS=(25 50 75)
PERCENTAGE="${FRACTIONS[$SLURM_ARRAY_TASK_ID]}"

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
WULVER_DIR="${PROJECT_ROOT}/experiments/wulver"
INDICES_DIR="${WULVER_DIR}/indices"
OUTPUT_ROOT="${WULVER_DIR}/results"

if [ -z "${ETID_DATASET_ROOT:-}" ]; then
    echo "ERROR: ETID_DATASET_ROOT is not set."
    exit 1
fi

mkdir -p "${WULVER_DIR}/logs"
mkdir -p "${OUTPUT_ROOT}"

echo "============================================================"
echo "ETID-v2 ViT-B/16 Data-Scale Experiment"
echo "============================================================"
echo "Date: $(date)"
echo "Host: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Array task: ${SLURM_ARRAY_TASK_ID}"
echo "Training percentage: ${PERCENTAGE}"
echo "Dataset root: ${ETID_DATASET_ROOT}"
echo "Project root: ${PROJECT_ROOT}"

module purge
module load CUDA

source "${PROJECT_ROOT}/.venv/bin/activate"

echo "Python: $(which python)"
python --version

nvidia-smi

python "${WULVER_DIR}/run_data_scale.py"     --dataset-root "${ETID_DATASET_ROOT}"     --indices-dir "${INDICES_DIR}"     --output-root "${OUTPUT_ROOT}"     --percentage "${PERCENTAGE}"     --epochs 10     --batch-size 32     --learning-rate 2e-5     --weight-decay 0.01     --num-workers 4     --seed 42

echo "Completed percentage: ${PERCENTAGE}"
echo "End date: $(date)"
