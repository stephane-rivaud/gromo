#!/bin/bash
# One task of the BatchNorm growth follow-up grid (see cifar_growth.py
# followup_configurations). Submitted with margaret.sh, which exports
# UV_PROJECT_ENVIRONMENT, MARGARET_JOB_DIR, PYTHONPATH and the [datasets]
# variables (CIFAR10_ROOT, and CIFAR100_ROOT if the config names that folder).
# Extra arguments go to cifar_growth.py. Stage A is
# --array=0-31; stage B (the placement replay, --array=32-37) is submitted with
# --dependency=afterany:<stage A job> and --force-source-dir <stage A job dir>/results.
# Round 3 is --array=38-71 with --force-source-dir <stage A job dir>/results (its
# replays read stage A's finished runs, so it needs no dependency). Round 4 is
# --array=72-152 with the same --force-source-dir: 72-143 are probes of 1-8
# minutes, 144-152 full runs that replay stage A's V3 runs, and 153-158 (B4)
# and 159-170 (B6) conditional free full runs that need no --force-source-dir;
# 171-174 are B6's GPU precheck (stopped after epoch 2). The sign rule needs no
# --force-source-dir: stage A is --array=175-214 (probes stopped after epoch 8),
# stage B --array=215-250 (full runs). Nor does the pair install: stage PA is
# --array=251-290 (probes stopped after epoch 8, with four pattern searches per
# event), stage PB --array=315-374 (full runs; 291-314 is its first design, not run).
# The branching runs, single neurons as in stage PB up to one growth event and
# then every arm of --branch-set, are --array=375-394 (event 0), 395-414 (event
# 1) and 415-434 (event 10) for seeds 0-19, 435-454 (event 0, seeds 20-39),
# 458-477 and 478-497 (events 1 and 10, seeds 20-39, only if branch_analysis.py
# variance says so). 455-457 repeat 376, 396 and 416: submit them afterwards,
# with --exclude also naming those runs' nodes. Their GPU check is
# --array=375,395,415 with --branch-canary; --branch-skip leaves optional arms
# out, the same ones in every run.
# The fixed-width networks, never grown, are --array=498-507 (the widths that
# 315-324 grew to, seeds 0-9) and 508-517 (as many parameters spread over every
# block); 518 repeats 315 on another node. Their GPU check is --array=498,508,518.
# The growth procedure, three changes to stage PB's single neurons in every
# combination, is --array=519-560 (seven arms of seeds 0-5); 561 replays 316
# through the same options and must repeat it. Its GPU check, which the stage
# keeps, is --array=519,525,531,537,543,549,555,561; the other 35 runs are
# --array=520-524,526-530,532-536,538-542,544-548,550-554,556-560.
# The late channels, random channels that open where and when TINY's early runs grow,
# are --array=562-579 (three arms of seeds 0-5); 580 repeats 508 with every channel
# open from the start. Their GPU check, which the stage keeps, is
# --array=562,568,574,580; the other 15 runs are --array=563-567,569-573,575-579.
# The early blocks, late channels with a default start and other opening times, are
# --array=581-598 (three arms of seeds 0-5). Their GPU check, which the stage keeps,
# is --array=581,587,593; the other 15 runs are --array=582-586,588-592,594-598.
# The early widening, the same start and restarts with earlier openings, is
# --array=599-622 (two arms of seeds 0-9, and 581-586 for seeds 6-9). Its GPU check,
# which the stage keeps, is --array=599,609,615,619; the other 20 runs are
# --array=600-608,610-614,616-618,620-622.
# TINY's widths, a thin start that TINY grows to a fixed size, are --array=623-632
# (seeds 0-9); 643-652 share the same growth steps evenly over the blocks, at fixed
# widths. 633-642 train the final widths of 623-632 from the start: submit them
# after tiny_widths_health.py passed on those runs, with one --widths-source-dir
# <job dir>/results per job that made them. 653-655 repeat the first nine epochs of
# 537, 508 and 609. The GPU check, which the stage keeps, is
# --array=623-624,643,653-655, then 633; the other runs are --array=625-632,644-652,
# then 634-642 (all of P is --array=633-642). If a run of 623-632 has too little
# memory, repeat it with --split-statistics 64. If a finished run of 623-632 was
# discarded and repeated, submit the run of 633-642 of its seed alone, with only the
# folder of the repeat.
# The cause of their gain, TINY's networks again on new seeds, is --array=656-665
# (seeds 10-19). 666-675 copy these runs with random channels, and 676-685 train
# their final widths from the start: submit both after cause_health.py passed on
# 656-665, with one --widths-source-dir <job dir>/results per job that made them,
# and from the same commit as 656-665. 686-688 are the GPU check, nine epochs each:
# 623 and 609 again, and the copy of 623, which needs the --widths-source-dir of the
# job that made 623 (the other two ignore it). The remedies for too little memory and
# for a repeated run are those of 623-642.
# CIFAR-100, two choices of widths, each from the start and grown with random channels, is
# --array=689-728 (four arms of seeds 0-9). It reads the files train and test in
# ${CIFAR100_ROOT:-/scratch/${USER}/datasets/cifar100}/cifar-100-python, which must be there
# before. Its GPU check is --array=689,699,709,719,729,730: seed 0 of each arm,
# which the stage keeps, and the first nine epochs of 508 and 609 on CIFAR-10. The other 36
# runs are --array=690-698,700-708,710-718,720-728. 731-770 are seeds 10-19 of the four arms:
# submit them only if cifar100_analysis.py --spread-only asks for them and the user agrees, before
# any accuracy is read, and from the same commit.
# Its control, 719-728 with every channel open from the start, is --array=771-780 (seeds 0-9). The
# GPU check is --array=771,781: seed 0, which the stage keeps, and the first nine epochs of 719. The
# other nine runs are --array=772-780: submit them after cifar100_control_health.py passed on
# 771 and 781, and from the same commit.
# The even split from the start, 709-718, with a learning-rate warm-up is --array=782-791 (seeds 0-9). The
# GPU check is --array=782,792: seed 0, which the stage keeps, and the first nine epochs of 709. The
# other nine runs are --array=783-791: submit them after cifar100_warmup_health.py passed on 782 and
# 792, and from the same commit.
#
# Every task runs on an RTX 2080 Ti, so the runs of one seed are bit-identical
# until their first different growth decision (initialisation depends on the GPU
# type). The exclusion keeps margpu017-019 and 021-023: one GPU of margpu020
# corrupts data now and then (two runs of stage PA were lost to it), and
# --require-gpu stops a task on any node not listed here.
#SBATCH --job-name=bn-followup
#SBATCH --output=slurm_logs/bn-followup-%A_%a.out
#SBATCH --error=slurm_logs/bn-followup-%A_%a.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --exclude=margpu00[1-9],margpu01[0-6],margpu020,margpu02[4-9]
# SIGTERM two minutes before the time limit; python (exec'd below) records it.
#SBATCH --signal=B:TERM@120
set -euo pipefail

PYTHON="${UV_PROJECT_ENVIRONMENT:?UV_PROJECT_ENVIRONMENT is not set}/bin/python"
# Growth statistics on a widened 32x32 stage allocate large, varying blocks.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA_ROOT="${CIFAR10_ROOT:-/scratch/${USER}/datasets/cifar10}"
CIFAR100_DATA_ROOT="${CIFAR100_ROOT:-/scratch/${USER:-$(id -un)}/datasets/cifar100}"

echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID:-0} sha=${MARGARET_SHA:-unknown}"
echo "gpu=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1) data=${DATA_ROOT} cifar100=${CIFAR100_DATA_ROOT}"
echo "job_dir=${MARGARET_JOB_DIR:-unset}"

# A test batch of 250 instead of 1000: the first grid's widest runs peaked at
# 12.8-15 GiB per epoch with batch-1000 test evaluation, above a 2080 Ti's 10.6
# GiB (two of its three out-of-memory failures were 1000 MiB test-batch
# allocations, on the 8 GiB RTX 2080).
exec "${PYTHON}" -u experiments/bn_growth/cifar_growth.py \
  --device cuda \
  --data-root "${DATA_ROOT}" \
  --cifar100-root "${CIFAR100_DATA_ROOT}" \
  --followup-index "${SLURM_ARRAY_TASK_ID:-0}" \
  --require-gpu "RTX 2080 Ti" \
  --eval-batch-size 250 \
  "$@"
