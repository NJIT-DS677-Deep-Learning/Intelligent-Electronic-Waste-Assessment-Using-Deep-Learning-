#!/bin/bash -l
#SBATCH --job-name=etid_resnet_full
#SBATCH --output=experiments/wulver/robustness_replication/logs/resnet_full_%j.out
#SBATCH --error=experiments/wulver/robustness_replication/logs/resnet_full_%j.err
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
PYTHON_ENV="/course/2026/fall/ds/677/ikoutis/moe/envs/ds677x"
export LD_LIBRARY_PATH="${PYTHON_ENV}/lib:${LD_LIBRARY_PATH:-}"
DATASET_ROOT="${ETID_DATASET_ROOT:?ETID_DATASET_ROOT is required}"
SCRIPT="${PROJECT_ROOT}/experiments/wulver/robustness_replication/train_resnet50.py"
INDICES="${PROJECT_ROOT}/experiments/wulver/data_scale/indices"
OUT="${PROJECT_ROOT}/experiments/wulver/robustness_replication/results"
"${PYTHON_ENV}/bin/python" "${SCRIPT}" \
  --dataset-root "${DATASET_ROOT}" \
  --indices-dir "${INDICES}" \
  --output-root "${OUT}" \
  --percentage 100 \
  --epochs 10 \
  --batch-size 32 \
  --learning-rate 1e-4 \
  --weight-decay 1e-4 \
  --num-workers 4 \
  --seed 42
echo "RESNET50 FULL-DATA REPLICATION COMPLETED SUCCESSFULLY"
