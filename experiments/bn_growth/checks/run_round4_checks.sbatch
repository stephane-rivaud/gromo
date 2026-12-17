#!/bin/bash
# CPU checks of the round-4 harness changes, one array task per entry of
# round4_runs.TASKS (--array=0-24). Submitted with margaret.sh (which exports
# UV_PROJECT_ENVIRONMENT, MARGARET_JOB_DIR, PYTHONPATH and CIFAR10_ROOT) on the
# CPU partition. The one argument is the directory holding the finished round-2
# runs resnet18_adam_V3_eval_seed{0,1,2}.json, which the replay smoke runs read.
# Outputs go to $MARGARET_JOB_DIR/results/round4-checks/<run>/; compare them with
#   python experiments/bn_growth/checks/round4_compare.py <that folder>
# Runs compared with each other share a task (same CPU model and thread count).
#SBATCH --job-name=bn-r4-checks
#SBATCH --partition=normal
#SBATCH --output=slurm_logs/bn-r4-checks-%A_%a.out
#SBATCH --error=slurm_logs/bn-r4-checks-%A_%a.err
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -euo pipefail

PYTHON="${UV_PROJECT_ENVIRONMENT:?UV_PROJECT_ENVIRONMENT is not set}/bin/python"
SOURCE_DIR="${1:?usage: run_round4_checks.sbatch <dir with the round-2 Adam V3 runs>}"
DATA_ROOT="${CIFAR10_ROOT:-/scratch/${USER}/datasets/cifar10}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
OUTPUT="${MARGARET_JOB_DIR:?MARGARET_JOB_DIR is not set}/results/round4-checks"
OLD_HARNESS="${MARGARET_JOB_DIR}/old-harness/cifar_growth_7fec4ea_task${TASK}.py"
mkdir -p "${OUTPUT}" "$(dirname "${OLD_HARNESS}")"
git show 7fec4ea:experiments/bn_growth/cifar_growth.py > "${OLD_HARNESS}"

echo "host=$(hostname) task=${TASK} sha=${MARGARET_SHA:-unknown} cpus=${SLURM_CPUS_PER_TASK:-?}"
echo "cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) data=${DATA_ROOT}"
exec "${PYTHON}" -u experiments/bn_growth/checks/round4_runs.py \
  --task-index "${TASK}" \
  --output-dir "${OUTPUT}" \
  --old-harness "${OLD_HARNESS}" \
  --data-root "${DATA_ROOT}" \
  --force-source-dir "${SOURCE_DIR}"
