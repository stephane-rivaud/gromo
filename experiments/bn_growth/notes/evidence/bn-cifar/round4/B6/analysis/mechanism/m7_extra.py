"""Extra numbers for the interpretation.

1. Recovered fraction (V3-by-drop - V3) / (baseline - V3), per seed, against the score partner baseline.
2. Final train-loss gaps against the baseline partner at epoch 50.
3. TINY's own choice (free_choice_index) inside the B6 runs: stage-0 count, events 0-19.
4. Across the 6 V3-by-drop runs (descriptive, n = 6): final accuracy against final parameters,
   stage-3 channels, dead regrowth channels at epoch 50 (per-channel flag, event-level), and the
   channel-level dead count sum(dead_fraction_new x width) over all tracked events at epoch 50.
   Spearman by hand (average ranks).

Run: python3 m7_extra.py > m7_extra.txt
"""
from __future__ import annotations

import numpy as np

from common import (SEEDS, STAGE0, channel_record, dead_pc, is_first, load, stage_channels, table)


def ranks(values: list[float]) -> np.ndarray:
    """Average ranks (1 = smallest)."""
    arr = np.asarray(values, dtype=float)
    order = arr.argsort()
    r = np.empty(len(arr))
    r[order] = np.arange(1, len(arr) + 1)
    for v in np.unique(arr):
        idx = arr == v
        r[idx] = r[idx].mean()
    return r


def spearman(x: list[float], y: list[float]) -> float:
    """Spearman rank correlation with average ranks."""
    rx, ry = ranks(x), ranks(y)
    return float(np.corrcoef(rx, ry)[0, 1])


print("1. Recovered fraction (V3-by-drop - V3) / (base - V3), score-selection partners")
for arm in ("V3-train", "V3-eval"):
    fr = []
    for s in SEEDS:
        v3 = load("V3", s)["final_test"]["accuracy"]
        b = load("base", s)["final_test"]["accuracy"]
        d = load(arm, s)["final_test"]["accuracy"]
        fr.append((d - v3) / (b - v3))
    print(f"  {arm}: " + " / ".join(f"{f:.2f}" for f in fr) + f"  mean {np.mean(fr):.2f}")

print("\n2. Train loss at epoch 50, minus the baseline partner's (nats)")
for arm in ("V3-train", "V3-eval", "V3", "gf1", "base-train", "base-eval"):
    d = [load(arm, s)["epochs"][-1]["train_loss"] - load("base", s)["epochs"][-1]["train_loss"] for s in SEEDS]
    print(f"  {arm:10s}: " + " / ".join(f"{x:+.3f}" for x in d))

print("\n3. TINY's own choice inside the B6 runs: events whose free_choice_index is in stage 0 (of 20),"
      " and events 4-19")
rows = []
for arm in ("V3-train", "V3-eval", "base-train", "base-eval"):
    for s in SEEDS:
        fc = [g["free_choice_index"] for g in load(arm, s)["growth"]]
        rows.append([arm, s, sum(f in STAGE0 for f in fc), sum(f in STAGE0 for f in fc[4:])])
print(table(["arm", "seed", "TINY choice in stage 0, ev 0-19", "ev 4-19"], rows))

print("\n4. The 6 V3-by-drop runs (descriptive)")
names, acc, params, st3, dead_re_ch, dead_ch_level, st0 = [], [], [], [], [], [], []
for arm in ("V3-train", "V3-eval"):
    for s in SEEDS:
        run = load(arm, s)
        names.append(f"{arm} s{s}")
        acc.append(100 * run["final_test"]["accuracy"])
        params.append(run["final_parameters"])
        ch = stage_channels(run)
        st3.append(ch[3])
        st0.append(ch[0])
        dr = 0
        dc = 0.0
        for k, g in enumerate(run["growth"]):
            end = channel_record(run, 50, k)
            if not is_first(g) and dead_pc(end):
                dr += g["added_neurons"]
            dc += end["dead_fraction_new"] * (end["end"] - end["start"])
        dead_re_ch.append(dr)
        dead_ch_level.append(dc)
rows = [[n, f"{a:.2f}", p, c3, c0, d, f"{dc:.0f}"] for n, a, p, c3, c0, d, dc in
        zip(names, acc, params, st3, st0, dead_re_ch, dead_ch_level)]
print(table(["run", "final %", "params", "stage-3 ch", "stage-0 ch", "dead regrowth ch (event flag)",
             "dead ch (channel level)"], rows))
print(f"  Spearman(final acc, params) = {spearman(acc, params):+.2f}")
print(f"  Spearman(final acc, stage-3 channels) = {spearman(acc, st3):+.2f}")
print(f"  Spearman(final acc, dead regrowth channels) = {spearman(acc, dead_re_ch):+.2f}")
print(f"  Spearman(final acc, channel-level dead count) = {spearman(acc, dead_ch_level):+.2f}")
print(f"  Spearman(params, channel-level dead count) = {spearman(params, dead_ch_level):+.2f}")


print("\n5. Parameter attribution: initial + sum(added x per-channel cost) against final_parameters, and grown")
print("   parameters per stage (k = thousands)")
from common import COST_PER_CHANNEL, ARMS, stage
rows = []
for arm in ARMS:
    for s in SEEDS:
        run = load(arm, s)
        per_stage = {0: 0, 1: 0, 2: 0, 3: 0}
        for g in run["growth"]:
            if not g.get("rejected"):
                per_stage[stage(g["layer_index"])] += g["added_neurons"] * COST_PER_CHANNEL[g["layer_index"]]
        recon = run["initial_parameters"] + sum(per_stage.values())
        rows.append([arm, s, run["final_parameters"], recon - run["final_parameters"]]
                    + [f"{per_stage[i] / 1e3:.0f}k" for i in range(4)])
print(table(["arm", "seed", "final params", "reconstruction - final", "S0 grown", "S1 grown", "S2 grown",
             "S3 grown"], rows))
