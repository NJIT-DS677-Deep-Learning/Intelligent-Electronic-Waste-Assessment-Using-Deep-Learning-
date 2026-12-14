#!/bin/bash -l
#SBATCH --job-name=etid_robustness
#SBATCH --output=experiments/wulver/robustness_replication/logs/robustness_%j.out
#SBATCH --error=experiments/wulver/robustness_replication/logs/robustness_%j.err
#SBATCH --partition=course_gpu
#SBATCH --account=2026-fall-ds-677-ikoutis-moe
#SBATCH --qos=course
#SBATCH --time=03:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a100_10g:1
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR}"
ENV="/course/2026/fall/ds/677/ikoutis/moe/envs/ds677x"
export LD_LIBRARY_PATH="${ENV}/lib:${LD_LIBRARY_PATH:-}"
DATASET_ROOT="${ETID_DATASET_ROOT:?ETID_DATASET_ROOT is required}"
"${ENV}/bin/python" "${ROOT}/experiments/wulver/robustness_replication/evaluate_robustness.py" \
 --dataset-root "${DATASET_ROOT}" \
 --indices-dir "${ROOT}/experiments/wulver/data_scale/indices" \
 --replication-root "${ROOT}/experiments/wulver/robustness_replication" \
 --output-root "${ROOT}/experiments/wulver/robustness_replication/results/robustness" \
 --mode "${ROBUSTNESS_MODE:-clean}" --batch-size 32 --num-workers 2 --seed 42
