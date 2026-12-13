#!/bin/bash
# One task of the BatchNorm growth grid (see cifar_growth.py --grid-index).
# Submitted with margaret.sh, which exports UV_PROJECT_ENVIRONMENT,
# MARGARET_JOB_DIR and PYTHONPATH. Extra arguments go to cifar_growth.py.
#SBATCH --job-name=bn-growth
#SBATCH --output=slurm_logs/bn-growth-%A_%a.out
#SBATCH --error=slurm_logs/bn-growth-%A_%a.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:00:00
set -euo pipefail

PYTHON="${UV_PROJECT_ENVIRONMENT:?UV_PROJECT_ENVIRONMENT is not set}/bin/python"
DATA_ROOT="${CIFAR10_ROOT:-/scratch/${USER}/datasets/cifar10}"
if [ ! -f "${DATA_ROOT}/cifar-10-batches-py/data_batch_1" ]; then
  FOUND=$(find /data/tau/iceberg_1/shared/datasets -maxdepth 4 -type d \
    -name cifar-10-batches-py 2>/dev/null | head -1 || true)
  if [ -n "${FOUND}" ]; then
    DATA_ROOT=$(dirname "${FOUND}")
  fi
fi

echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID:-0} sha=${MARGARET_SHA:-unknown}"
echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) data=${DATA_ROOT}"
echo "job_dir=${MARGARET_JOB_DIR:-unset}"

"${PYTHON}" -u experiments/bn_growth/cifar_growth.py \
  --data-root "${DATA_ROOT}" \
  --grid-index "${SLURM_ARRAY_TASK_ID:-0}" \
  "$@"
