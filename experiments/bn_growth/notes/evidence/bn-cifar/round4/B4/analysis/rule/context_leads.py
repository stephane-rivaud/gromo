"""Score leads (max F over stage 0 / max F over the six others) in B4 and in the free reference runs.

References: SGD lr 0.05 V3 (round 3, indices 38-40), SGD lr 0.05 baseline (follow-up, 25-27),
Adam V3 (follow-up, 1/7/13), Adam baseline (follow-up, 0/6/12). B4 included for side-by-side.
Per run: events with lead > 1, max lead (event), last event with lead > 1, event-0 lead, and
whether the set of lead > 1 events equals the set of stage-0 growths.

Run: python3 context_leads.py > context_leads.txt
"""

from __future__ import annotations

import json
from pathlib import Path

EVIDENCE = Path(
    "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar"
)
RUNS = {
    "B4 V3 (SGD lr0.005)": (EVIDENCE / "round4" / "B4", "resnet18_sgd_V3_eval_seed{s}_lr0.005_lsall"),
    "B4 baseline (SGD lr0.005)": (EVIDENCE / "round4" / "B4", "resnet18_sgd_baseline_eval_seed{s}_lr0.005_lsall"),
    "SGD lr0.05 V3": (EVIDENCE / "round3" / "results", "resnet18_sgd_V3_eval_seed{s}"),
    "SGD lr0.05 baseline": (EVIDENCE / "followup" / "results", "resnet18_sgd_baseline_eval_seed{s}"),
    "Adam V3": (EVIDENCE / "followup" / "results", "resnet18_adam_V3_eval_seed{s}"),
    "Adam baseline": (EVIDENCE / "followup" / "results", "resnet18_adam_baseline_eval_seed{s}"),
}
STAGE0 = (0, 4)
OTHERS = (1, 2, 3, 5, 6, 7)


def score_lead(improvements: list[float]) -> float:
    """Stage-0 score lead."""
    return max(improvements[i] for i in STAGE0) / max(improvements[i] for i in OTHERS)


def main() -> None:
    """Print per-run lead summaries."""
    for label, (directory, template) in RUNS.items():
        print(f"--- {label}")
        for seed in (0, 1, 2):
            with (directory / f"{template.format(s=seed)}.json").open() as handle:
                run = json.load(handle)
            leads = [score_lead([float(x) for x in g["first_order_improvements"]]) for g in run["growth"]]
            above = [k for k, x in enumerate(leads) if x > 1]
            stage0 = [k for k, g in enumerate(run["growth"]) if g["layer_index"] in STAGE0]
            best = max(leads)
            print(f"  seed {seed}: event-0 lead {leads[0]:.3f}; lead > 1 at {len(above)} events {above}; "
                  f"max {best:.3f} at event {leads.index(best)}; last > 1: {max(above) if above else None}; "
                  f"= stage-0 growths: {above == stage0}; leads ev1-4 {[round(x, 3) for x in leads[1:5]]}")


if __name__ == "__main__":
    main()
