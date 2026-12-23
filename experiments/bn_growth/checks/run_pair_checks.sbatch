#!/bin/bash
# CPU checks of the pair install, one array task per entry of pair_runs.TASKS
# (--array=0-17). Submitted with margaret.sh (which exports
# UV_PROJECT_ENVIRONMENT, MARGARET_JOB_DIR, PYTHONPATH and CIFAR10_ROOT) on the
# CPU partition. Outputs go to $MARGARET_JOB_DIR/results/pair-checks/<run>/;
# compare them with
#   python experiments/bn_growth/checks/pair_compare.py <that folder> <old harness>
# where <old harness> is any of $MARGARET_JOB_DIR/old-harness/*.py.
# Runs compared with each other share a task (same CPU model and thread count).
#SBATCH --job-name=bn-pair-checks
#SBATCH --partition=normal
#SBATCH --output=slurm_logs/bn-pair-checks-%A_%a.out
#SBATCH --error=slurm_logs/bn-pair-checks-%A_%a.err
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=03:00:00
set -euo pipefail

PYTHON="${UV_PROJECT_ENVIRONMENT:?UV_PROJECT_ENVIRONMENT is not set}/bin/python"
DATA_ROOT="${CIFAR10_ROOT:-/scratch/${USER}/datasets/cifar10}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
OUTPUT="${MARGARET_JOB_DIR:?MARGARET_JOB_DIR is not set}/results/pair-checks"
OLD_HARNESS="${MARGARET_JOB_DIR}/old-harness/cifar_growth_569fdc9_task${TASK}.py"
mkdir -p "${OUTPUT}" "$(dirname "${OLD_HARNESS}")"
git show 569fdc9:experiments/bn_growth/cifar_growth.py > "${OLD_HARNESS}"

echo "host=$(hostname) task=${TASK} sha=${MARGARET_SHA:-unknown} cpus=${SLURM_CPUS_PER_TASK:-?}"
echo "cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) data=${DATA_ROOT}"
exec "${PYTHON}" -u experiments/bn_growth/checks/pair_runs.py \
  --task-index "${TASK}" \
  --cpus "${SLURM_CPUS_PER_TASK:-12}" \
  --output-dir "${OUTPUT}" \
  --old-harness "${OLD_HARNESS}" \
  --data-root "${DATA_ROOT}"
