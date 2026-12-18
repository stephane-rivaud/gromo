"""Shared loaders for the independent verification of the B4 claims (read-only)."""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

EV = Path("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar")
B4 = EV / "round4" / "B4"
STAGEA = EV / "round4" / "stageA"
R3 = EV / "round3" / "results"
R2 = EV / "followup" / "results"
SEEDS = (0, 1, 2)
NAMES = ["S0B0", "S1B0", "S2B0", "S3B0", "S0B1", "S1B1", "S2B1", "S3B1"]
STAGE0 = (0, 4)
OTHERS = (1, 2, 3, 5, 6, 7)


def load(path: Path) -> dict:
    """Load one JSON file."""
    with open(path) as handle:
        return json.load(handle)


def b4(variant: str, seed: int) -> dict:
    """B4 run (SGD lr 0.005, lsall)."""
    return load(B4 / f"resnet18_sgd_{variant}_eval_seed{seed}_lr0.005_lsall.json")


def sgd05(variant: str, seed: int) -> dict:
    """SGD lr 0.05 free reference: V3 round 3, baseline round 2 (followup)."""
    if variant == "V3":
        return load(R3 / f"resnet18_sgd_V3_eval_seed{seed}.json")
    return load(R2 / f"resnet18_sgd_baseline_eval_seed{seed}.json")


def adam(variant: str, seed: int) -> dict:
    """Adam free reference (round 2 followup)."""
    return load(R2 / f"resnet18_adam_{variant}_eval_seed{seed}.json")


def seq(run: dict) -> str:
    """Layer sequence as a digit string."""
    return "".join(str(g["layer_index"]) for g in run["growth"])


def stage0_events(run: dict) -> list[int]:
    """Indices of non-rejected events growing layer 0 or 4."""
    return [k for k, g in enumerate(run["growth"]) if g["layer_index"] in STAGE0 and not g.get("rejected")]


def mean_sd(values):
    """Mean and sample SD."""
    values = list(values)
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else float("nan"))


def median(values):
    """Median."""
    return statistics.median(list(values))


def epoch(run: dict, number: int) -> dict:
    """Epoch record by 1-based epoch number."""
    rec = run["epochs"][number - 1]
    assert rec["epoch"] == number
    return rec


def kinds(run: dict) -> list[str]:
    """'first' for the first growth of a layer, 'regrowth' otherwise (non-rejected only)."""
    seen = set()
    out = []
    for g in run["growth"]:
        li = g["layer_index"]
        if g.get("rejected"):
            out.append("rejected")
            continue
        out.append("first" if li not in seen else "regrowth")
        seen.add(li)
    return out
