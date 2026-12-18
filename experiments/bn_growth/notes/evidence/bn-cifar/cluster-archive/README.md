# Cluster archive (gromo-bn-proto, margaret)

Copied on 2026-12-18 before the cluster job folders and worktrees were removed. Every run result was already in this evidence tree. This folder keeps the rest:

- `slurm_logs/<sha8>/`: the Slurm `.out`/`.err` logs of every job, by commit. This includes array 1057976 (commit 1c0dbf45), whose 38 failures on margpu020 ("No CUDA GPUs are available") are in its `.err` files.
- `check-outputs/`: the raw outputs of the CPU check suites. `round4-checks/` is from job 1061388 (commit 977c112c) and `b6-checks/` from job 1061617 (commit 4dba1c21); their summaries are in `round4/cpu-checks-compare.txt` and `round4/B6/checks/compare.txt`.
- `superseded/`: run files that were replaced. The `smoke-*` folders hold the two 3-epoch smoke tests (jobs 1057973 and 1057975). `oom-*` holds the three partial runs that ran out of GPU memory in array 1058024 (tasks 15, 17, 21); they were rerun as array 1058051 on larger GPUs.
