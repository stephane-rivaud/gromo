"""C11: V3 vs baseline pairs that grow the same layer at event 0 (same seed)."""
from __future__ import annotations

from vcommon import NAMES, SEEDS, load

pairs = []
for va, ba in (("V3-train", "base-train"), ("V3-eval", "base-eval"), ("V3", "base"), ("V3-train", "base"),
               ("V3", "base-train"), ("V3-eval", "base"), ("V3", "base-eval"), ("V3-train", "base-eval"),
               ("V3-eval", "base-train")):
    for s in SEEDS:
        gv, gb = load(va, s)["growth"][0], load(ba, s)["growth"][0]
        if gv["layer_index"] == gb["layer_index"]:
            pairs.append((va, ba, s))

KEYS_EVAL = ("loss_before_eval", "loss_scored_eval", "loss_installed_eval")
for va, ba, s in pairs:
    rv, rb = load(va, s), load(ba, s)
    gv, gb = rv["growth"][0], rb["growth"][0]
    curve_dev = max(abs(a - b) for a, b in zip(gv["line_search"], gb["line_search"]) if abs(a) < 1e3)
    evdev = {k: gv[k] - gb[k] for k in KEYS_EVAL}
    tl4 = rv["epochs"][3]["train_loss"] - rb["epochs"][3]["train_loss"]
    ta4 = 100 * (rv["epochs"][3]["test_accuracy"] - rb["epochs"][3]["test_accuracy"])
    tl3 = rv["epochs"][2]["train_loss"] - rb["epochs"][2]["train_loss"]
    inst_tr = gv["loss_installed_train"] - gb["loss_installed_train"]
    print(f"{va:9s} vs {ba:10s} s{s}: {NAMES[gv['layer_index']]} s* {gv['amplitude']}/{gb['amplitude']} n {gv['added_neurons']}/{gb['added_neurons']};"
          f" V3 gain inst {gv['channels_installed']['gain_new']:.3f}")
    print(f"      eval diffs: " + ", ".join(f"{k} {v:+.2e}" for k, v in evdev.items()) + f"; eval line-search curve max |diff| (finite<1e3) {curve_dev:.2e}")
    print(f"      installed train loss V3-base {inst_tr:+.4f}; train loss V3-base ep3 {tl3:+.4f} ep4 {tl4:+.4f}; test acc ep4 {ta4:+.2f}")
