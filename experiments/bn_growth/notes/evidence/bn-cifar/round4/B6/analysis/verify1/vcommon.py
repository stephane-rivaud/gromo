"""Verifier's own loaders and definitions (independent of the analysts' common.py).

Layer order 0 S0B0, 1 S1B0, 2 S2B0, 3 S3B0, 4 S0B1, 5 S1B1, 6 S2B1, 7 S3B1; stage = index % 4.
Event k grows at the end of epoch 2(k+1); epochs[j] is epoch j+1's record (taken before that
epoch's growth).
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

EV = Path("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar")
B6 = EV / "round4" / "B6" / "runs"
CHK = EV / "round4" / "B6" / "checks"
R2 = EV / "followup" / "results"
R3 = EV / "round3" / "results"
SEEDS = (0, 1, 2)
NAMES = ["S0B0", "S1B0", "S2B0", "S3B0", "S0B1", "S1B1", "S2B1", "S3B1"]
COST = [1154, 1730, 3458, 6914, 1154, 2306, 4610, 9218]
S0 = (0, 4)
OTH = (1, 2, 3, 5, 6, 7)
B6ARMS = ("V3-train", "V3-eval", "base-train", "base-eval")
ALL = B6ARMS + ("V3", "base", "gf1")


def path(arm: str, seed: int) -> Path:
    """File of an arm/seed."""
    if arm in B6ARMS:
        v, m = arm.split("-")
        v = "V3" if v == "V3" else "baseline"
        return B6 / f"resnet18_adam_{v}_eval_seed{seed}_lsall_seldrop-{m}.json"
    if arm == "V3":
        return R2 / f"resnet18_adam_V3_eval_seed{seed}.json"
    if arm == "base":
        return R2 / f"resnet18_adam_baseline_eval_seed{seed}.json"
    if arm == "gf1":
        return R3 / f"resnet18_adam_V3_eval_seed{seed}_gf1.json"
    raise KeyError(arm)


_C: dict = {}


def load(arm: str, seed: int) -> dict[str, Any]:
    """Cached JSON."""
    if (arm, seed) not in _C:
        _C[(arm, seed)] = json.loads(path(arm, seed).read_text())
    return _C[(arm, seed)]


def drop(g: dict, mode: str, ho: bool = False) -> list[float]:
    """Per-candidate drop (scoring or held-out images)."""
    s = g["line_search_all"]
    if ho:
        if mode == "eval":
            return [s["held_out_loss_before_eval"] - x for x in s["held_out_loss_best_eval"]]
        return [s["held_out_loss_before_train"] - x for x in s["held_out_loss_best_train_installed"]]
    if mode == "eval":
        return [s["loss_before_eval"] - x for x in s["loss_best_eval"]]
    return [s["loss_before_train"] - x for x in s["loss_best_train_installed"]]


def lead(v: list[float]) -> float | None:
    """max(stage 0) / max(others), None if den <= 0."""
    n = max(v[i] for i in S0)
    d = max(v[i] for i in OTH)
    return n / d if d > 0 else None


def margin(v: list[float]) -> float:
    """max(stage 0) - max(others)."""
    return max(v[i] for i in S0) - max(v[i] for i in OTH)


def med(x):
    """Median of non-None."""
    x = [a for a in x if a is not None]
    return statistics.median(x) if x else None


def msd(x):
    """mean, sample sd."""
    return statistics.fmean(x), statistics.stdev(x)


def first(g: dict) -> bool:
    """Event opens a block (channel range starts at 0)."""
    return g["channel_range"][0] == 0


def chan(run: dict, epoch: int, event: int):
    """Channel record of an event in epoch `epoch`'s record."""
    if not 1 <= epoch <= len(run["epochs"]):
        return None
    for c in run["epochs"][epoch - 1].get("channels") or []:
        if c.get("event") == event:
            return c
    return None
