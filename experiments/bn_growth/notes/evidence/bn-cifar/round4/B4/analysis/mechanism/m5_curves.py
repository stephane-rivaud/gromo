#!/usr/bin/env python3
"""Q5: train loss and test accuracy over epochs, V3 - baseline, per seed (same seed).

SGD lr 0.005 (B4) and, for comparison, SGD lr 0.05 (round-3 V3 38-40 against
round-2 baseline 25-27). Also the epoch at which the gap first reaches and then
stays beyond thresholds, the gap averaged over epoch windows, and the S2B0
channel counts of both arms at each epoch (from the growth records).
"""
from __future__ import annotations

import numpy as np

from common import SEEDS, layer_name, load

PAIRS = {
    "lr0.005": ("B4 V3 lr0.005", "B4 base lr0.005"),
    "lr0.05": ("r3 V3 lr0.05", "r2 base lr0.05"),
}


def series(run, key):
    """Per-epoch values, epochs 1..50."""
    return np.array([record[key] for record in run["epochs"]], dtype=float)


def layer_channels(run, layer, epoch):
    """Channels of a layer after the growths at or before this epoch (growth at the end of the epoch included)."""
    return sum(g["added_neurons"] for g in run["growth"] if layer_name(g) == layer and g["epoch"] <= epoch)


def first_sustained(gap, threshold):
    """First epoch (1-based) from which gap <= threshold at every later epoch, or None."""
    for i in range(len(gap)):
        if np.all(gap[i:] <= threshold):
            return i + 1
    return None


def main() -> None:
    for label, (v3_arm, base_arm) in PAIRS.items():
        print(f"\n######## {label}: {v3_arm} - {base_arm}")
        acc_gaps, loss_gaps = [], []
        for seed in SEEDS:
            v3, base = load(v3_arm, seed), load(base_arm, seed)
            acc_gap = 100 * (series(v3, "test_accuracy") - series(base, "test_accuracy"))
            loss_gap = series(v3, "train_loss") - series(base, "train_loss")
            tacc_gap = 100 * (series(v3, "train_accuracy") - series(base, "train_accuracy"))
            acc_gaps.append(acc_gap)
            loss_gaps.append(loss_gap)
            final_gap = 100 * (v3["final_test"]["accuracy"] - base["final_test"]["accuracy"])
            print(f"\nseed {seed}: final_test gap {final_gap:+.2f} pt; epoch-50 record test gap {acc_gap[-1]:+.2f} pt")
            print("  ep | test acc V3  base   gap | train loss V3   base    gap | train acc gap | "
                  "S2B0 ch V3/base | S0 ch V3/base")
            for epoch in (1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 25, 30, 35, 40, 45, 50):
                i = epoch - 1
                s0_v3 = layer_channels(v3, "S0B0", epoch) + layer_channels(v3, "S0B1", epoch)
                s0_base = layer_channels(base, "S0B0", epoch) + layer_channels(base, "S0B1", epoch)
                print(f"  {epoch:>2} | {100 * v3['epochs'][i]['test_accuracy']:6.2f} "
                      f"{100 * base['epochs'][i]['test_accuracy']:6.2f} {acc_gap[i]:+6.2f} | "
                      f"{v3['epochs'][i]['train_loss']:.4f} {base['epochs'][i]['train_loss']:.4f} {loss_gap[i]:+.4f} | "
                      f"{tacc_gap[i]:+6.2f} | {layer_channels(v3, 'S2B0', epoch):>4}/{layer_channels(base, 'S2B0', epoch):<4} | "
                      f"{s0_v3:>4}/{s0_base:<4}")
            for threshold in (-0.5, -1.0, -1.5, -2.0, -3.0):
                print(f"  test-acc gap <= {threshold:+.1f} pt at every epoch from epoch {first_sustained(acc_gap, threshold)}")
            for threshold in (0.01, 0.02, 0.05):
                print(f"  train-loss gap >= +{threshold} at every epoch from epoch {first_sustained(-loss_gap, -threshold)}")
        acc_gaps = np.array(acc_gaps)
        loss_gaps = np.array(loss_gaps)
        print(f"\n{label}: mean over seeds of the gap, by epoch window (test acc pt; train loss nats)")
        for lo, hi in ((1, 2), (3, 4), (5, 6), (7, 10), (11, 14), (15, 20), (21, 30), (31, 40), (41, 45), (46, 50)):
            window = slice(lo - 1, hi)
            per_seed_acc = acc_gaps[:, window].mean(axis=1)
            per_seed_loss = loss_gaps[:, window].mean(axis=1)
            print(f"  epochs {lo:>2}-{hi:<2}: test acc {per_seed_acc.mean():+6.2f} "
                  f"(seeds {' / '.join(f'{x:+.2f}' for x in per_seed_acc)}); train loss {per_seed_loss.mean():+.4f} "
                  f"(seeds {' / '.join(f'{x:+.4f}' for x in per_seed_loss)})")


if __name__ == "__main__":
    main()
