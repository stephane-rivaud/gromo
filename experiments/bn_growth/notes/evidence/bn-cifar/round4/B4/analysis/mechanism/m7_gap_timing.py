#!/usr/bin/env python3
"""Timing of the V3 - baseline train-loss gap at SGD lr 0.005 (B4) against V3's stage-0 phase.

Per seed: number of stage-0 events (layers 0 and 4) in V3, the epoch of V3's first
install outside stage 0, the train-loss gap at epochs 4 (same architecture as the
baseline: both only have event 0), at the exit, its maximum and the epoch of the
maximum, and the gaps at epoch 50. Also the per-epoch change of the gap, averaged
over epochs 3-4 (same architecture), 5 to exit, exit to 20, 21-40, 41-50.
Small n (3 seeds): orderings are reported, not tested.
"""
from __future__ import annotations

import numpy as np

from common import SEEDS, load

STAGE0 = (0, 4)


def main() -> None:
    for seed in SEEDS:
        v3, base = load("B4 V3 lr0.005", seed), load("B4 base lr0.005", seed)
        loss_gap = np.array([a["train_loss"] - b["train_loss"] for a, b in zip(v3["epochs"], base["epochs"])])
        acc_gap = np.array([100 * (a["test_accuracy"] - b["test_accuracy"]) for a, b in zip(v3["epochs"], base["epochs"])])
        stage0_events = [k for k, g in enumerate(v3["growth"]) if g["layer_index"] in STAGE0]
        exit_event = next(k for k, g in enumerate(v3["growth"]) if g["layer_index"] not in STAGE0)
        exit_epoch = v3["growth"][exit_event]["epoch"]
        peak = int(np.argmax(loss_gap))
        same_arch = all(v3["growth"][0]["layer_index"] == base["growth"][0]["layer_index"] for _ in [0])
        print(f"seed {seed}: V3 stage-0 events {len(stage0_events)} ({stage0_events}); first non-stage-0 install "
              f"event {exit_event} at end of epoch {exit_epoch}; event 0 same layer in both arms: {same_arch}")
        print(f"   train-loss gap: ep3 {loss_gap[2]:+.4f}  ep4 {loss_gap[3]:+.4f}  at exit (ep{exit_epoch}) "
              f"{loss_gap[exit_epoch - 1]:+.4f}  max {loss_gap[peak]:+.4f} at ep{peak + 1}  ep50 {loss_gap[-1]:+.4f}")
        print(f"   test-acc gap:   ep3 {acc_gap[2]:+.2f}  ep4 {acc_gap[3]:+.2f}  at exit {acc_gap[exit_epoch - 1]:+.2f}  "
              f"min {acc_gap.min():+.2f} at ep{int(np.argmin(acc_gap)) + 1}  ep50 {acc_gap[-1]:+.2f}")
        diffs = np.diff(np.concatenate([[0.0], loss_gap]))  # diffs[i] = gap(ep i+1) - gap(ep i)
        windows = {"ep3-4": (3, 4), f"ep5-{exit_epoch}": (5, exit_epoch), f"ep{exit_epoch + 1}-20": (exit_epoch + 1, 20),
                   "ep21-40": (21, 40), "ep41-50": (41, 50)}
        print(f"   change of the train-loss gap ep2->3 {diffs[2]:+.4f}, ep3->4 {diffs[3]:+.4f} (same architecture)")
        print("   mean per-epoch change of the train-loss gap: "
              + "  ".join(f"{name} {diffs[lo - 1:hi].mean():+.4f}" for name, (lo, hi) in windows.items()))


if __name__ == "__main__":
    main()
