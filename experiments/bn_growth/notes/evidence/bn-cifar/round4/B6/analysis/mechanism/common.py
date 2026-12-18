"""Shared loaders and definitions for the B6 mechanism analysis (read-only on the evidence).

Conventions (same as round 4's q1/q3b/q6):
- layer order 0 S0B0, 1 S1B0, 2 S2B0, 3 S3B0, 4 S0B1, 5 S1B1, 6 S2B1, 7 S3B1; stage = index % 4;
  stage 0 = layers {0, 4}.
- growth k happens at the end of epoch 2(k + 1); epochs[j] is the record of epoch j + 1, taken
  before that epoch's growth. "+2" = the record of epoch 2(k + 1) + 2 (just before the next growth).
- first install: channel_range starts at 0 (opens a block); regrowth otherwise.
- gain = median |gamma| over the event's channels (channel_state).
- dead (per-channel, logged from round 3 on): dead_fraction_new >= 0.5 (beta/|gamma| < -3 for at
  least half the channels). Round-2 runs (the V3 and baseline partners) lack it; for them, and for
  like-for-like comparison, the proxy median beta / median |gamma| < -3.
- eval drop d_e[i] = loss_before_eval - loss_best_eval[i]; train drop d_t[i] = loss_before_train -
  loss_best_train_installed[i] (line_search_all, scoring images). Held-out drops use the held_out_*
  keys (held-out images).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

EVIDENCE = Path(
    "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar"
)
B6 = EVIDENCE / "round4" / "B6" / "runs"
CHECKS = EVIDENCE / "round4" / "B6" / "checks"
ROUND2 = EVIDENCE / "followup" / "results"
ROUND3 = EVIDENCE / "round3" / "results"

SEEDS = (0, 1, 2)
LAYER = ["S0B0", "S1B0", "S2B0", "S3B0", "S0B1", "S1B1", "S2B1", "S3B1"]
STAGE0 = (0, 4)
OTHERS = (1, 2, 3, 5, 6, 7)
COST_PER_CHANNEL = {0: 1154, 4: 1154, 1: 1730, 5: 2306, 2: 3458, 6: 4610, 3: 6914, 7: 9218}


def path_of(arm: str, seed: int) -> Path:
    """JSON path of an arm and seed.

    Arms: 'V3-train', 'V3-eval', 'base-train', 'base-eval' (B6), 'V3' and 'base' (round-2
    score partners), 'gf1' (round-3 free gain-1 reference).
    """
    variant = {"V3": "V3", "base": "baseline"}
    if arm in ("V3-train", "V3-eval", "base-train", "base-eval"):
        v, mode = arm.split("-")
        return B6 / f"resnet18_adam_{variant[v]}_eval_seed{seed}_lsall_seldrop-{mode}.json"
    if arm == "V3":
        return ROUND2 / f"resnet18_adam_V3_eval_seed{seed}.json"
    if arm == "base":
        return ROUND2 / f"resnet18_adam_baseline_eval_seed{seed}.json"
    if arm == "gf1":
        return ROUND3 / f"resnet18_adam_V3_eval_seed{seed}_gf1.json"
    raise KeyError(arm)


ARMS = ("V3-train", "V3-eval", "base-train", "base-eval", "V3", "base", "gf1")
PARTNER = {"V3-train": "V3", "V3-eval": "V3", "base-train": "base", "base-eval": "base"}

_CACHE: dict[tuple[str, int], dict[str, Any]] = {}


def load(arm: str, seed: int) -> dict[str, Any]:
    """Load (cached) the run JSON of an arm and seed."""
    key = (arm, seed)
    if key not in _CACHE:
        with path_of(arm, seed).open() as handle:
            _CACHE[key] = json.load(handle)
    return _CACHE[key]


def stage(layer: int) -> int:
    """Stage of a layer index."""
    return layer % 4


def is_first(growth: dict[str, Any]) -> bool:
    """True if the event opens a block (channel range starts at 0)."""
    return growth["channel_range"][0] == 0


def channel_record(run: dict[str, Any], epoch: int, event: int) -> dict[str, Any] | None:
    """Channel state of ``event`` in the record of ``epoch`` (1-based), or None."""
    if not 1 <= epoch <= len(run["epochs"]):
        return None
    for entry in run["epochs"][epoch - 1].get("channels") or []:
        if entry.get("event") == event:
            return entry
    return None


def dead_pc(entry: dict[str, Any] | None) -> bool | None:
    """Per-channel dead flag (dead_fraction_new >= 0.5), None if not logged."""
    if entry is None or entry.get("dead_fraction_new") is None:
        return None
    return entry["dead_fraction_new"] >= 0.5


def dead_proxy(entry: dict[str, Any] | None) -> bool | None:
    """Round-2 proxy: median beta / median |gamma| < -3."""
    if entry is None or not entry.get("gain_new") or entry.get("bias_new") is None:
        return None
    return entry["bias_new"] / entry["gain_new"] < -3


def drops(growth: dict[str, Any], mode: str, held_out: bool = False) -> list[float]:
    """Per-layer drop in mode 'eval' or 'train', on the scoring or held-out images."""
    lsa = growth["line_search_all"]
    if held_out:
        if mode == "eval":
            return [lsa["held_out_loss_before_eval"] - x for x in lsa["held_out_loss_best_eval"]]
        return [lsa["held_out_loss_before_train"] - x for x in lsa["held_out_loss_best_train_installed"]]
    if mode == "eval":
        return [lsa["loss_before_eval"] - x for x in lsa["loss_best_eval"]]
    return [lsa["loss_before_train"] - x for x in lsa["loss_best_train_installed"]]


def lead(values: list[float]) -> float | None:
    """Stage-0 lead: max over layers 0/4 over max over the other six (None if den <= 0)."""
    num = max(values[i] for i in STAGE0)
    den = max(values[i] for i in OTHERS)
    return num / den if den > 0 else None


def seq(run: dict[str, Any]) -> list[int]:
    """Layer index per event."""
    return [g["layer_index"] for g in run["growth"]]


def stage_channels(run: dict[str, Any]) -> dict[int, int]:
    """Grown channels per stage (sum of added_neurons, non-rejected events)."""
    out = {0: 0, 1: 0, 2: 0, 3: 0}
    for g in run["growth"]:
        if not g.get("rejected"):
            out[stage(g["layer_index"])] += g["added_neurons"]
    return out


def med(values: list[float]) -> float | None:
    """Median of non-None values, None if empty."""
    vals = [v for v in values if v is not None]
    return float(np.median(vals)) if vals else None


def fmt(value: float | None, digits: int = 3) -> str:
    """Format a float, '-' for None."""
    if value is None:
        return "-"
    return f"{value:.{digits}g}" if abs(value) < 1e-2 and value != 0 else f"{value:.{digits}f}"


def table(header: list[str], rows: list[list[Any]]) -> str:
    """A markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)
