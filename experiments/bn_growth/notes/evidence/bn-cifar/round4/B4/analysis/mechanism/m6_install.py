#!/usr/bin/env python3
"""Install-time details for V3 against the baseline (SGD lr 0.005, B4) and V3 at SGD lr 0.05.

1. Event 0 in B4: layer, s*, test accuracy before/after install, installed eval- and
   train-mode losses, BN gain and fan-out at install, train-mode survival: shows
   whether V3 and the baseline start from the same network after event 0.
2. Per regrowth: s*, install gain, gain/s* (= sqrt(var z + eps), the unit-scale new
   pre-activation's std, by identity_init_parameters), fan-out at install; medians
   by arm and layer (V3 lr 0.005, V3 lr 0.05; baseline fan-out at install for context).
3. Immediate effect of each growth on the scoring batches: eval drop = loss_before_eval -
   loss_installed_eval, train drop = loss_before_train - loss_installed_train, summed
   over event groups, per seed.
"""
from __future__ import annotations

import numpy as np

from common import SEEDS, is_first, layer_name, load

ARMS = ("B4 V3 lr0.005", "B4 base lr0.005", "r3 V3 lr0.05", "r2 base lr0.05")


def main() -> None:
    print("1. Event 0 (B4)")
    for arm in ("B4 V3 lr0.005", "B4 base lr0.005"):
        for seed in SEEDS:
            g = load(arm, seed)["growth"][0]
            ci = g["channels_installed"]
            print(f"   {arm:16s} s{seed}: {layer_name(g)} s*={g['amplitude']:g} test acc {g['test_accuracy_before']:.4f}"
                  f" -> {g['test_accuracy_after']:.4f}; loss eval {g['loss_before_eval']:.4f} -> {g['loss_installed_eval']:.4f};"
                  f" loss train {g['loss_before_train']:.4f} -> {g['loss_installed_train']:.4f}; gain {ci['gain_new']:.4f}"
                  f" fan-out {ci['fan_out_new']:.4f} eval-gain {ci['eval_gain_new']:.3f}; survival_train median "
                  f"{g['survival_train']['median']:.3f}")

    print("\n2. Regrowths: s*, install gain, gain/s*, fan-out at install (medians pooled over seeds, by layer)")
    for arm in ARMS:
        pooled = {}
        for seed in SEEDS:
            for g in load(arm, seed)["growth"]:
                if is_first(g):
                    continue
                ci = g["channels_installed"]
                pooled.setdefault(layer_name(g), []).append(
                    (g["amplitude"], ci["gain_new"], ci["gain_new"] / g["amplitude"], ci["fan_out_new"]))
        for layer, rows in sorted(pooled.items()):
            arr = np.array(rows)
            print(f"   {arm:16s} {layer}: n={len(rows):>2} s* median {np.median(arr[:, 0]):g} "
                  f"[{arr[:, 0].min():g}, {arr[:, 0].max():g}]  gain {np.median(arr[:, 1]):.2e}  "
                  f"gain/s* {np.median(arr[:, 2]):.3f} [{arr[:, 2].min():.3f}, {arr[:, 2].max():.3f}]  "
                  f"fan-out@install {np.median(arr[:, 3]):.3f} [{arr[:, 3].min():.3f}, {arr[:, 3].max():.3f}]")

    print("\n3. Immediate drops on the scoring batches (nats), summed per seed over: event 0, events 1-4, events 5-19")
    for arm in ARMS:
        for seed in SEEDS:
            growth = load(arm, seed)["growth"]
            eval_drop = np.array([g["loss_before_eval"] - g["loss_installed_eval"] for g in growth])
            train_drop = np.array([g["loss_before_train"] - g["loss_installed_train"] for g in growth])
            groups = {"ev0": slice(0, 1), "ev1-4": slice(1, 5), "ev5-19": slice(5, 20)}
            text = "  ".join(f"{name}: eval {eval_drop[s].sum():+.4f} train {train_drop[s].sum():+.4f}"
                             for name, s in groups.items())
            print(f"   {arm:16s} s{seed}: {text}")


if __name__ == "__main__":
    main()
