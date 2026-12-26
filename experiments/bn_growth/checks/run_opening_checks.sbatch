#!/bin/bash
# CPU checks of the late-channel runs, one array task per entry of
# opening_runs.TASKS (--array=0-27). Submitted with margaret.sh (which exports
# UV_PROJECT_ENVIRONMENT, MARGARET_JOB_DIR, PYTHONPATH and CIFAR10_ROOT) on the
# CPU partition. Outputs go to $MARGARET_JOB_DIR/results/opening-checks/<run>/;
# compare them with
#   python experiments/bn_growth/checks/opening_compare.py <that folder>
# Runs compared with each other share a task (same CPU model and thread count).
# Index 580 needs the most time, about 1.7 h: its final ablation leaves out each
# of 20 events in turn, on every test image.
#SBATCH --job-name=bn-opening-checks
#SBATCH --partition=normal
#SBATCH --output=slurm_logs/bn-opening-checks-%A_%a.out
#SBATCH --error=slurm_logs/bn-opening-checks-%A_%a.err
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=05:00:00
set -euo pipefail

PYTHON="${UV_PROJECT_ENVIRONMENT:?UV_PROJECT_ENVIRONMENT is not set}/bin/python"
DATA_ROOT="${CIFAR10_ROOT:-/scratch/${USER}/datasets/cifar10}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
OUTPUT="${MARGARET_JOB_DIR:?MARGARET_JOB_DIR is not set}/results/opening-checks"
OLD_HARNESS="${MARGARET_JOB_DIR}/old-harness/cifar_growth_050a1015_task${TASK}.py"
mkdir -p "${OUTPUT}" "$(dirname "${OLD_HARNESS}")"
git show 050a1015:experiments/bn_growth/cifar_growth.py > "${OLD_HARNESS}"

echo "host=$(hostname) task=${TASK} sha=${MARGARET_SHA:-unknown} cpus=${SLURM_CPUS_PER_TASK:-?}"
echo "cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) data=${DATA_ROOT}"
exec "${PYTHON}" -u experiments/bn_growth/checks/opening_runs.py \
  --task-index "${TASK}" \
  --cpus "${SLURM_CPUS_PER_TASK:-12}" \
  --output-dir "${OUTPUT}" \
  --old-harness "${OLD_HARNESS}" \
  --data-root "${DATA_ROOT}"
