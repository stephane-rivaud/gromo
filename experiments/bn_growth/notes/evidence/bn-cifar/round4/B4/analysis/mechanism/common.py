"""Shared loaders and definitions for the B4 mechanism analysis (read-only on the evidence).

Definitions (as in round 4, analysis/q3b.py and q6.py):
- event k is installed at the end of epoch growth[k]["epoch"] (= 2 + 2k), after that
  epoch's record; the epoch record of epoch e holds the channel state at the end of
  epoch e's training, before any growth at e. So "+1" is epoch install+1 and "+2" is
  epoch install+2, the record just before the next growth.
- first install: channel_range[0] == 0 (block-opening); regrowth: channel_range[0] > 0.
- gain = median |gamma| over the event's channels (channel_state's gain_new);
  install gain = growth[k]["channels_installed"]["gain_new"].
- a channel is dead if beta/|gamma| < -3; an event counts as dead when
  dead_fraction_new >= 0.5. Runs without dead_fraction_new (round-2 runs) use the
  round-2 proxy: median beta / median |gamma| < -3 (flagged "proxy").
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

EV = Path("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar")
NAMES = ("S0B0", "S1B0", "S2B0", "S3B0", "S0B1", "S1B1", "S2B1", "S3B1")
SEEDS = (0, 1, 2)
DEAD_THRESHOLD = 0.5

PATHS: dict[str, str] = {
    "B4 V3 lr0.005": str(EV / "round4/B4/resnet18_sgd_V3_eval_seed{s}_lr0.005_lsall.json"),
    "B4 base lr0.005": str(EV / "round4/B4/resnet18_sgd_baseline_eval_seed{s}_lr0.005_lsall.json"),
    "r3 V3 lr0.05": str(EV / "round3/results/resnet18_sgd_V3_eval_seed{s}.json"),
    "r2 base lr0.05": str(EV / "followup/results/resnet18_sgd_baseline_eval_seed{s}.json"),
    "adam V3": str(EV / "followup/results/resnet18_adam_V3_eval_seed{s}.json"),
    "adam base": str(EV / "followup/results/resnet18_adam_baseline_eval_seed{s}.json"),
    "first1 (adam)": str(EV / "round4/stageB/resnet18_adam_V3_eval_seed{s}_fgf1_replay-V3_lsall.json"),
}

_CACHE: dict[tuple[str, int], dict[str, Any]] = {}


def load(arm: str, seed: int) -> dict[str, Any]:
    """The run's JSON (cached)."""
    key = (arm, seed)
    if key not in _CACHE:
        with open(PATHS[arm].format(s=seed)) as handle:
            _CACHE[key] = json.load(handle)
    return _CACHE[key]


def epoch_record(run: dict[str, Any], epoch: int) -> dict[str, Any] | None:
    """The epoch record with this epoch number, or None."""
    for record in run["epochs"]:
        if record["epoch"] == epoch:
            return record
    return None


def channel_entry(entries: list[dict[str, Any]] | None, event: int) -> dict[str, Any] | None:
    """The tracked event's entry in a channels list, or None."""
    if not entries:
        return None
    for entry in entries:
        if entry.get("event") == event:
            return entry
    return None


def state_at(run: dict[str, Any], event: int, offset: int | str) -> dict[str, Any] | None:
    """Channel state of an event: 'install', +offset epochs after install, or 'end' (epoch 50)."""
    growth = run["growth"][event]
    if offset == "install":
        return growth.get("channels_installed")
    if offset == "end":
        return channel_entry(run["epochs"][-1]["channels"], event)
    record = epoch_record(run, growth["epoch"] + int(offset))
    return None if record is None else channel_entry(record["channels"], event)


def is_dead(entry: dict[str, Any] | None) -> tuple[bool | None, str]:
    """(dead?, method) for one event's state."""
    if entry is None:
        return None, "-"
    fraction = entry.get("dead_fraction_new")
    if fraction is not None:
        return fraction >= DEAD_THRESHOLD, "per-channel"
    gain, bias = entry.get("gain_new"), entry.get("bias_new")
    if not gain or bias is None:
        return None, "-"
    return bias / gain < -3, "proxy"


def is_first(growth: dict[str, Any]) -> bool:
    """Block-opening install."""
    return growth["channel_range"][0] == 0


def layer_name(growth: dict[str, Any]) -> str:
    """Short layer name of an event."""
    return NAMES[growth["layer_index"]]
