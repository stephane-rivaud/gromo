#!/usr/bin/env python3
"""Two checks used in the write-up.

1. Max and min of the V3 - baseline train-loss gap over all 50 epochs, both learning rates,
   and the final train losses.
2. Whole-network 'output-scale budget' proxy at epoch 50: sum over tracked events of
   channels x median|gamma| x median fan-out (first installs, regrowths, total), per run,
   and V3 / baseline per seed, at lr 0.005 (B4) and lr 0.05 (r3 V3 vs r2 baseline).
   Crude: it sums across stages with different fan-out scales; dead channels are
   included (also shown with each event weighted by 1 - dead fraction where available).
"""
from __future__ import annotations

from common import SEEDS, is_first, load, state_at

PAIRS = {"lr0.005": ("B4 V3 lr0.005", "B4 base lr0.005"), "lr0.05": ("r3 V3 lr0.05", "r2 base lr0.05")}


def budget(run):
    """(first, regrowth, alive-weighted total) budgets at epoch 50."""
    first = regrowth = alive = 0.0
    for k, g in enumerate(run["growth"]):
        end = state_at(run, k, "end")
        channels = g["channel_range"][1] - g["channel_range"][0]
        value = channels * end["gain_new"] * end["fan_out_new"]
        if is_first(g):
            first += value
        else:
            regrowth += value
        dead = end.get("dead_fraction_new")
        alive += value * (1 - dead) if dead is not None else value
    return first, regrowth, alive


def main() -> None:
    print("1. Train-loss gap V3 - baseline over epochs 1-50")
    for label, (v3_arm, base_arm) in PAIRS.items():
        for seed in SEEDS:
            v3, base = load(v3_arm, seed), load(base_arm, seed)
            gaps = [a["train_loss"] - b["train_loss"] for a, b in zip(v3["epochs"], base["epochs"])]
            i_max = max(range(50), key=lambda i: gaps[i])
            print(f"   {label} s{seed}: max {gaps[i_max]:+.4f} at ep{i_max + 1}; min {min(gaps):+.4f}; "
                  f"final train loss V3 {v3['epochs'][-1]['train_loss']:.4f} base {base['epochs'][-1]['train_loss']:.4f}")
    print("\n2. Output-scale budget proxy at epoch 50 (first / regrowths / total; alive-weighted total)")
    for label, (v3_arm, base_arm) in PAIRS.items():
        for seed in SEEDS:
            f3, r3, a3 = budget(load(v3_arm, seed))
            fb, rb, ab = budget(load(base_arm, seed))
            print(f"   {label} s{seed}: V3 {f3:.1f} / {r3:.1f} / {f3 + r3:.1f} (alive {a3:.1f});  "
                  f"base {fb:.1f} / {rb:.1f} / {fb + rb:.1f} (alive {ab:.1f});  "
                  f"V3/base total {(f3 + r3) / (fb + rb):.2f}, first {f3 / fb:.2f}, regrowths {r3 / rb:.3f}")


if __name__ == "__main__":
    main()
