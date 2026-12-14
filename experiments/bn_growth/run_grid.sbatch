#!/bin/bash
# One task of the BatchNorm growth grid (see cifar_growth.py --grid-index).
# Submitted with margaret.sh, which exports UV_PROJECT_ENVIRONMENT,
# MARGARET_JOB_DIR, PYTHONPATH and the [datasets] variables (CIFAR10_ROOT).
# Extra arguments go to cifar_growth.py and override the defaults below.
#SBATCH --job-name=bn-growth
#SBATCH --output=slurm_logs/bn-growth-%A_%a.out
#SBATCH --error=slurm_logs/bn-growth-%A_%a.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:00:00
# The locked torch build (CUDA 13) has no kernels below sm_75: exclude the
# V100 (margpu001, margpu004, and 002-003 by assumption) and Pascal nodes.
#SBATCH --exclude=margpu00[1-4],margpu0[24-27,29]
# SIGTERM two minutes before the time limit; python (exec'd below) records it.
#SBATCH --signal=B:TERM@120
set -euo pipefail

PYTHON="${UV_PROJECT_ENVIRONMENT:?UV_PROJECT_ENVIRONMENT is not set}/bin/python"
# Growth statistics on a widened 32x32 stage allocate large, varying blocks.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA_ROOT="${CIFAR10_ROOT:-/scratch/${USER}/datasets/cifar10}"
if [ ! -f "${DATA_ROOT}/cifar-10-batches-py/data_batch_1" ]; then
  FOUND=$(timeout 60 find /data/tau/iceberg_1/shared/datasets -maxdepth 2 -type d \
    -name cifar-10-batches-py 2>/dev/null | head -1 || true)
  if [ -n "${FOUND}" ]; then
    DATA_ROOT=$(dirname "${FOUND}")
  fi
fi

echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID:-0} sha=${MARGARET_SHA:-unknown}"
echo "gpu=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1) data=${DATA_ROOT}"
echo "job_dir=${MARGARET_JOB_DIR:-unset}"

# Fail in seconds on any other GPU older than sm_75.
"${PYTHON}" - <<'EOF'
import sys
import torch
capability = torch.cuda.get_device_capability()
if capability < (7, 5):
    sys.exit(f"GPU {torch.cuda.get_device_name()} is sm_{capability[0]}{capability[1]}: add this node to --exclude")
print(f"torch {torch.__version__} cuda {torch.version.cuda} sm_{capability[0]}{capability[1]}")
EOF

exec "${PYTHON}" -u experiments/bn_growth/cifar_growth.py \
  --device cuda \
  --data-root "${DATA_ROOT}" \
  --grid-index "${SLURM_ARRAY_TASK_ID:-0}" \
  "$@"
