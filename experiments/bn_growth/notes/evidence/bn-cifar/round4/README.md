# Round 4 evidence (2026-12-18)

- `stageA/`: 72 probes (follow-up indices 72-143), margaret job 1061428, all status "stopped".
- `stageB/`: 9 full runs (indices 144-152), margaret job 1061419, all status "done".
- Harness: `proto/bn-growth` at 977c112c on the fork; `proto-bn-growth-7fec4ea9..977c112c.patch` is the round-4 change.
  Submitted with `run_followup.sbatch --force-source-dir <round-2 stage-A results>` on RTX 2080 Ti nodes.
- `cpu-checks-compare.txt`: the CPU checks (`experiments/bn_growth/checks/`), margaret job 1061388, 49/49 passed.
- `twins.py`, `twins_all.txt`: the 39 twin pairs, all bit-identical.
- `analysis/`: the analysts' and verifiers' scripts and outputs.
- `notecheck/`: the number check of the note's Round 4 section (three checkers, three adjudicators; 35 fixes folded in).
- `b6review/`: the review of the B6 design (three reviewers and an adjudicator; scripts and `workflow_result.json`).
- `B4/`: the 6 B4 runs (SGD lr 0.005), the harness patch, and `analysis/` (analyst and verifier scripts, `workflow_result.json`).
- `B6/`: the B6 checks (`checks/`: CPU compare, GPU precheck JSON and compare), the code review (`code-review/`), and the harness patch; the 12 runs (`runs/`), and `analysis/` (analyst and verifier scripts, `digest.txt`, `workflow_result.json`).
