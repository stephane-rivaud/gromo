"""Shared loading and definitions for the B6 rule analysis (read-only on the evidence).

Layer order: 0 S0B0, 1 S1B0, 2 S2B0, 3 S3B0, 4 S0B1, 5 S1B1, 6 S2B1, 7 S3B1.
Stage of layer i is i % 4; stage 0 = layers 0 and 4.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

EVIDENCE = Path(
    "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar"
)
B6_RUNS = EVIDENCE / "round4/B6/runs"
B6_CHECKS = EVIDENCE / "round4/B6/checks"
PARTNERS = EVIDENCE / "followup/results"
ROUND3 = EVIDENCE / "round3/results"

LAYER_SHORT = ["S0B0", "S1B0", "S2B0", "S3B0", "S0B1", "S1B1", "S2B1", "S3B1"]
STAGE0 = (0, 4)
# Per-channel parameter cost of one added channel, per layer index (given in the task;
# verified against the recorded parameter counts in b6_rules.py).
COST = [1154, 1730, 3458, 6914, 1154, 2306, 4610, 9218]
SEEDS = (0, 1, 2)
VARIANTS = ("V3", "baseline")
MODES = ("train", "eval")
TIMING_KEYS = {"seconds"}
MEMORY_KEYS = {"peak_memory_gib", "peak_memory_train_gib"}


def load(path: Path) -> dict[str, Any]:
    """Load one run JSON."""
    with open(path) as handle:
        return json.load(handle)


def b6_path(variant: str, seed: int, mode: str) -> Path:
    """Path of a B6 full run."""
    return B6_RUNS / f"resnet18_adam_{variant}_eval_seed{seed}_lsall_seldrop-{mode}.json"


def precheck_path(variant: str, mode: str) -> Path:
    """Path of a GPU precheck run (seed 0, stopped after epoch 2)."""
    return B6_CHECKS / f"resnet18_adam_{variant}_eval_seed0_lsall_seldrop-{mode}_stop2.json"


def partner_path(variant: str, seed: int) -> Path:
    """Path of the score-selected partner (round 2, indices 0/6/12 baseline, 1/7/13 V3)."""
    return PARTNERS / f"resnet18_adam_{variant}_eval_seed{seed}.json"


def gf1_path(seed: int) -> Path:
    """Path of the gain-1 score-selected reference (round 3, indices 60-62)."""
    return ROUND3 / f"resnet18_adam_V3_eval_seed{seed}_gf1.json"


def stage_of(layer_index: int) -> int:
    """Stage of a layer index."""
    return layer_index % 4


def grown_events(run: dict[str, Any]) -> list[dict[str, Any]]:
    """Growth records, each with its event number added (0-based, in order)."""
    return [dict(record, event=event) for event, record in enumerate(run["growth"])]


def stage0_count(run: dict[str, Any], first: int = 0, last: int = 19, count_rejected: bool = True) -> int:
    """Number of events first..last whose grown layer is in stage 0."""
    total = 0
    for record in grown_events(run):
        if first <= record["event"] <= last and record["layer_index"] in STAGE0:
            if record["rejected"] and not count_rejected:
                continue
            total += 1
    return total


def channels_per_layer(run: dict[str, Any]) -> list[int]:
    """Channels added per layer index, over non-rejected events."""
    channels = [0] * 8
    for record in run["growth"]:
        if not record["rejected"]:
            channels[record["layer_index"]] += int(record["added_neurons"])
    return channels


def channels_per_stage(run: dict[str, Any]) -> list[int]:
    """Channels added per stage, over non-rejected events."""
    per_layer = channels_per_layer(run)
    return [per_layer[s] + per_layer[s + 4] for s in range(4)]


def parameters_per_stage(run: dict[str, Any]) -> list[int]:
    """Parameters added per stage (channels x per-channel cost), over non-rejected events."""
    per_layer = channels_per_layer(run)
    return [per_layer[s] * COST[s] + per_layer[s + 4] * COST[s + 4] for s in range(4)]


def accuracy(run: dict[str, Any]) -> float:
    """Final test accuracy in percent."""
    return 100.0 * run["final_test"]["accuracy"]


def mean_sd(values: list[float]) -> tuple[float, float]:
    """Mean and sample SD (ddof 1)."""
    return statistics.mean(values), statistics.stdev(values)


def same_float(first: Any, second: Any) -> bool:
    """Bitwise equality for JSON-parsed values (repr equality for floats)."""
    if isinstance(first, float) and isinstance(second, float):
        if math.isnan(first) and math.isnan(second):
            return True
        return repr(first) == repr(second)
    return type(first) is type(second) and first == second


def diff_paths(first: Any, second: Any, path: str = "", skip: set[str] | None = None,
               common_only: bool = False) -> list[str]:
    """Every path where two JSON values differ (keys in ``skip`` ignored at any depth).

    With ``common_only``, dict keys present on one side only are ignored at any depth.
    """
    skip = skip or set()
    out: list[str] = []
    if isinstance(first, dict) and isinstance(second, dict):
        for key in sorted(set(first) | set(second)):
            if key in skip:
                continue
            if key not in first or key not in second:
                if common_only:
                    continue
                out.append(f"{path}.{key} (only in {'first' if key in first else 'second'})")
                continue
            out.extend(diff_paths(first[key], second[key], f"{path}.{key}", skip, common_only))
        return out
    if isinstance(first, list) and isinstance(second, list):
        if len(first) != len(second):
            return [f"{path} (length {len(first)} vs {len(second)})"]
        for index, (a, b) in enumerate(zip(first, second)):
            out.extend(diff_paths(a, b, f"{path}[{index}]", skip, common_only))
        return out
    if not same_float(first, second):
        out.append(f"{path}: {first!r} vs {second!r}")
    return out
