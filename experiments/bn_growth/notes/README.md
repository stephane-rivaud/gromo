# BatchNorm growth: research notes

These notes study how to grow a network through BatchNorm layers with TINY growth. The harness is `../cifar_growth.py` and the job scripts are `../run_grid.sbatch` and `../run_followup.sbatch`.

Read them in this order:
1. `2026-12-norm-growth.md`: the design note on growing through normalisation layers. It sets out the variants: baseline, V1 (honest scoring), V2 (identity init) and V3 (both).
2. `2026-12-bn-growth-prototype.md`: the first prototype of the BatchNorm part of the design, with its exactness checks.
3. `2026-12-bn-growth-cifar.md`: the CIFAR-10 ResNet-18 results, rounds 1–4, including the conditional runs B4 and B6.
4. `2026-12-bn-growth-round4-plan.md`: the round-4 plan, its decision rules and the B6 design. These were fixed before the runs.

## What `evidence/` holds and what it leaves out

`evidence/` keeps:
- the analysis scripts and their text outputs;
- the adversarial verifiers' records (`workflow_result.json`, `digest.txt`);
- the CPU-check summaries;
- the harness patches.

It leaves out two kinds of file:
- **the 287 run files** (one JSON per training run, 53 MB);
- **the Slurm logs.**

Both are regenerable. Every run is deterministic on an RTX 2080 Ti: twin runs are bit-identical. Each run file records its harness commit (`environment.sha`) and its job index (`config.followup_index`). To regenerate a run, check out that commit and pass the index to `run_followup.sbatch` (`run_grid.sbatch` for round 1).

The local copy of the run files and logs, as of 2026-12-18, is outside git, in the same layout under `evidence/`. Some notes cite raw-file paths such as `round4/stageA/` and `B6/runs/`; those files are in that copy.
