#!/bin/bash -l

#SBATCH --job-name=etid_vit_scale
#SBATCH --output=experiments/wulver/data_scale/logs/%x_%A_%a.out
#SBATCH --error=experiments/wulver/data_scale/logs/%x_%A_%a.err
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


# ============================================================
# Map each SLURM array task to one training-data fraction
# ============================================================

FRACTIONS=(25 50 75)

PERCENTAGE="${FRACTIONS[$SLURM_ARRAY_TASK_ID]}"


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"

EXPERIMENT_DIR="${PROJECT_ROOT}/experiments/wulver/data_scale"

INDICES_DIR="${EXPERIMENT_DIR}/indices"

OUTPUT_ROOT="${EXPERIMENT_DIR}/results"

LOG_DIR="${EXPERIMENT_DIR}/logs"

TRAINING_SCRIPT="${EXPERIMENT_DIR}/run_data_scale.py"

REQUIREMENTS_FILE="${EXPERIMENT_DIR}/requirements-wulver.txt"


# ============================================================
# Verify the dataset environment variable
# ============================================================

if [ -z "${ETID_DATASET_ROOT:-}" ]; then

    echo "ERROR: ETID_DATASET_ROOT is not set."

    echo "Submit the job with:"

    echo "sbatch --export=ALL,ETID_DATASET_ROOT=/path/to/ETID_v2 data_scale_array.sbatch"

    exit 1

fi


# ============================================================
# Create output directories
# ============================================================

mkdir -p "${OUTPUT_ROOT}"

mkdir -p "${LOG_DIR}"


# ============================================================
# Print job information
# ============================================================

echo "============================================================"

echo "ETID-v2 ViT-B/16 Data-Scale Experiment"

echo "============================================================"

echo "Start date: $(date)"

echo "Host: $(hostname)"

echo "SLURM job ID: ${SLURM_JOB_ID}"

echo "SLURM array job ID: ${SLURM_ARRAY_JOB_ID}"

echo "SLURM array task ID: ${SLURM_ARRAY_TASK_ID}"

echo "Training percentage: ${PERCENTAGE}"

echo "Project root: ${PROJECT_ROOT}"

echo "Experiment directory: ${EXPERIMENT_DIR}"

echo "Indices directory: ${INDICES_DIR}"

echo "Output root: ${OUTPUT_ROOT}"

echo "Log directory: ${LOG_DIR}"

echo "Dataset root: ${ETID_DATASET_ROOT}"

echo "Training script: ${TRAINING_SCRIPT}"

echo "CUDA visible devices: ${CUDA_VISIBLE_DEVICES:-not-set}"


# ============================================================
# Verify required files and directories
# ============================================================

if [ ! -d "${ETID_DATASET_ROOT}" ]; then

    echo "ERROR: Dataset directory does not exist: ${ETID_DATASET_ROOT}"

    exit 1

fi


if [ ! -f "${TRAINING_SCRIPT}" ]; then

    echo "ERROR: Training script does not exist: ${TRAINING_SCRIPT}"

    exit 1

fi


if [ ! -d "${INDICES_DIR}" ]; then

    echo "ERROR: Indices directory does not exist: ${INDICES_DIR}"

    exit 1

fi


TRAIN_INDEX_FILE="${INDICES_DIR}/train_indices_${PERCENTAGE}.npy"

VALIDATION_INDEX_FILE="${INDICES_DIR}/validation_indices.npy"

TEST_INDEX_FILE="${INDICES_DIR}/test_indices.npy"


for REQUIRED_FILE in \
    "${TRAIN_INDEX_FILE}" \
    "${VALIDATION_INDEX_FILE}" \
    "${TEST_INDEX_FILE}"
do

    if [ ! -f "${REQUIRED_FILE}" ]; then

        echo "ERROR: Required index file is missing: ${REQUIRED_FILE}"

        exit 1

    fi

done


echo "Required files verified successfully."


# ============================================================
# Load software environment
# ============================================================

module purge

module load CUDA


PYTHON_ENV="/course/2026/fall/ds/677/ikoutis/moe/envs/ds677x"
PYTHON_EXECUTABLE="${PYTHON_ENV}/bin/python"

if [ ! -x "${PYTHON_EXECUTABLE}" ]; then
    echo "ERROR: Python executable was not found."
    echo "Expected: ${PYTHON_EXECUTABLE}"
    exit 1
fi

export LD_LIBRARY_PATH="${PYTHON_ENV}/lib:${LD_LIBRARY_PATH:-}"

echo "Python executable: ${PYTHON_EXECUTABLE}"
echo "LD_LIBRARY_PATH: ${LD_LIBRARY_PATH}"

"${PYTHON_EXECUTABLE}" --version

"${PYTHON_EXECUTABLE}" -c "import torch, torchvision, transformers, pandas, numpy, scipy, sklearn; print('Environment imports passed'); print('PyTorch:', torch.__version__); print('TorchVision:', torchvision.__version__); print('Transformers:', transformers.__version__); print('SciPy:', scipy.__version__); print('scikit-learn:', sklearn.__version__); print('CUDA build:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU count:', torch.cuda.device_count())"

echo "PyTorch and CUDA check:"

python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU count:', torch.cuda.device_count())"


echo "GPU information:"

nvidia-smi


# ============================================================
# Run one data-scale configuration
# ============================================================

 "${PYTHON_EXECUTABLE}" "${TRAINING_SCRIPT}" \
    --dataset-root "${ETID_DATASET_ROOT}" \
    --indices-dir "${INDICES_DIR}" \
    --output-root "${OUTPUT_ROOT}" \
    --percentage "${PERCENTAGE}" \
    --epochs 10 \
    --batch-size 32 \
    --learning-rate 2e-5 \
    --weight-decay 0.01 \
    --num-workers 4 \
    --seed 42


# ============================================================
# Verify final result
# ============================================================

RESULT_FILE="${OUTPUT_ROOT}/fraction_${PERCENTAGE}/results.json"


if [ ! -f "${RESULT_FILE}" ]; then

    echo "ERROR: Expected result file was not created: ${RESULT_FILE}"

    exit 1

fi


echo "============================================================"

echo "Data-scale task completed successfully."

echo "Training percentage: ${PERCENTAGE}"

echo "Result file: ${RESULT_FILE}"

echo "End date: $(date)"

echo "============================================================"
