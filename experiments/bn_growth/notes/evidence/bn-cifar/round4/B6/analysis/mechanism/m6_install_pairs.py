"""Install-only contrasts: B6 V3 and baseline runs of the same seed and mode that grow the same layer
at event 0 with the same s* and neuron count. Through epoch 4 (before event 1) they differ only by
the install (V3 identity init against the baseline's gain-1 install).

Also the same check against the round-2 partners (V3 and baseline, score selection, both S0B0).

Run: python3 m6_install_pairs.py > m6_install_pairs.txt
"""
from __future__ import annotations

from common import LAYER, SEEDS, load, table

rows = []
pairs = [("V3-eval", "base-eval"), ("V3-train", "base-train"), ("V3", "base"), ("V3-train", "base-eval"),
         ("V3-eval", "base-train")]
for a, b in pairs:
    for s in SEEDS:
        ra, rb = load(a, s), load(b, s)
        ga, gb = ra["growth"][0], rb["growth"][0]
        same = (ga["layer_index"] == gb["layer_index"] and ga["amplitude"] == gb["amplitude"]
                and ga["added_neurons"] == gb["added_neurons"])
        if not same:
            continue
        ea, eb = ra["epochs"], rb["epochs"]
        rows.append([
            f"{a} vs {b}", s, LAYER[ga["layer_index"]], ga["amplitude"], ga["added_neurons"],
            f"{ga['channels_installed']['gain_new']:.3f}",
            f"{ga['loss_installed_eval'] - gb['loss_installed_eval']:+.1e}",
            f"{ga['loss_installed_train'] - gb['loss_installed_train']:+.4f}",
            f"{ea[2]['train_loss'] - eb[2]['train_loss']:+.4f}",
            f"{ea[3]['train_loss'] - eb[3]['train_loss']:+.4f}",
            f"{100 * (ea[2]['test_accuracy'] - eb[2]['test_accuracy']):+.2f}",
            f"{100 * (ea[3]['test_accuracy'] - eb[3]['test_accuracy']):+.2f}",
            LAYER[ra["growth"][1]["layer_index"]] + "/" + LAYER[rb["growth"][1]["layer_index"]],
        ])
print("Pairs with the same event-0 layer, s* and neuron count (V3 install - baseline install)")
print(table(["pair", "seed", "event-0 layer", "s*", "added", "V3 g@inst", "installed eval loss diff",
             "installed train loss diff", "train loss diff ep3", "train loss diff ep4", "test acc diff ep3 (pt)",
             "test acc diff ep4 (pt)", "event-1 layers (V3/base)"], rows))
