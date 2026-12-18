"""Q2 (exploratory): does a grown layer's eval drop fall at the next event, relative to ungrown layers?

For each event k < 19 of a B6 run, grown layer L:
  r_grown = d_{k+1}[L] / d_k[L]  (eval drops, scoring images; only if both > 0)
  r_other = median over layers i != L with d_k[i] > 0 and d_{k+1}[i] > 0 of d_{k+1}[i] / d_k[i]
  relative retention = r_grown / r_other
Grouped by variant and install class: V3 regrowth with g@inst < 0.05, V3 regrowth >= 0.05, V3 first
install, baseline (gain 1).

Also: eval lead distribution over events 1-19 per run, and train-mode survival / train-to-eval drop
ratio of the grown layer, by stage and kind, for the V3 B6 runs.

Run: python3 m4_retention.py > m4_retention.txt
"""
from __future__ import annotations

import numpy as np

from common import (LAYER, SEEDS, STAGE0, drops, fmt, is_first, lead, load, med, stage, table)

B6_ARMS = ("V3-eval", "V3-train", "base-eval", "base-train")

groups: dict[str, list[float]] = {}
per_run: dict[tuple[str, int], list[tuple[int, int, str, float]]] = {}
for arm in B6_ARMS:
    for s in SEEDS:
        run = load(arm, s)
        out = []
        for k in range(19):
            g, g1 = run["growth"][k], run["growth"][k + 1]
            d0, d1 = drops(g, "eval"), drops(g1, "eval")
            L = g["layer_index"]
            if d0[L] <= 0 or d1[L] <= 0:
                continue
            r_grown = d1[L] / d0[L]
            others = [d1[i] / d0[i] for i in range(8) if i != L and d0[i] > 0 and d1[i] > 0]
            rel = r_grown / float(np.median(others))
            if arm.startswith("base"):
                cls = "baseline"
            elif is_first(g):
                cls = "V3 first"
            elif g["channels_installed"]["gain_new"] < 0.05:
                cls = "V3 regrow g<0.05"
            else:
                cls = "V3 regrow g>=0.05"
            st = "st0" if L in STAGE0 else "other"
            groups.setdefault(f"{cls} | {st}", []).append(rel)
            groups.setdefault(cls, []).append(rel)
            out.append((k, L, cls, rel))
        per_run[(arm, s)] = out

print("A. Relative retention of the grown layer's eval drop at the next event (all B6 runs pooled)")
rows = []
for key in sorted(groups):
    vals = groups[key]
    rows.append([key, len(vals), f"{np.median(vals):.2f}", f"{np.percentile(vals, 25):.2f}",
                 f"{np.percentile(vals, 75):.2f}"])
print(table(["group", "n", "median", "q25", "q75"], rows))

print("\nA2. V3-eval seed 0, per event: grown layer, class, relative retention")
print("   " + ", ".join(f"{k}:{LAYER[L]}:{rel:.2f}" for k, L, cls, rel in per_run[("V3-eval", 0)]))

print("\nB. Eval lead over events 1-19 per run: median, number > 1, max")
rows = []
for arm in B6_ARMS:
    for s in SEEDS:
        run = load(arm, s)
        leads = [lead(drops(g, "eval")) for g in run["growth"][1:]]
        leads = [x for x in leads if x is not None]
        rows.append([arm, s, f"{np.median(leads):.2f}", sum(x > 1 for x in leads), f"{max(leads):.2f}"])
print(table(["arm", "seed", "median eval lead ev1-19", "n > 1", "max"], rows))

print("\nC. V3 B6 runs (both modes pooled): grown layer's train-mode survival (median of growth.survival_train"
      " median) and train drop / eval drop of the grown layer, by stage and kind")
rows = []
for kind in ("first", "re"):
    for st in range(4):
        surv, ratio = [], []
        for arm in ("V3-eval", "V3-train"):
            for s in SEEDS:
                for g in load(arm, s)["growth"]:
                    if stage(g["layer_index"]) != st or is_first(g) != (kind == "first"):
                        continue
                    sv = (g.get("survival_train") or {}).get("median")
                    if sv is not None:
                        surv.append(sv)
                    de = drops(g, "eval")[g["layer_index"]]
                    dt = drops(g, "train")[g["layer_index"]]
                    if de > 0:
                        ratio.append(dt / de)
        if surv or ratio:
            rows.append([kind, st, len(ratio), fmt(med(surv)), fmt(med(ratio))])
print(table(["kind", "stage", "n", "median survival_train", "median train drop / eval drop"], rows))

print("\nC2. Same for the baseline B6 runs")
rows = []
for kind in ("first", "re"):
    for st in range(4):
        surv, ratio = [], []
        for arm in ("base-eval", "base-train"):
            for s in SEEDS:
                for g in load(arm, s)["growth"]:
                    if stage(g["layer_index"]) != st or is_first(g) != (kind == "first"):
                        continue
                    sv = (g.get("survival_train") or {}).get("median")
                    if sv is not None:
                        surv.append(sv)
                    de = drops(g, "eval")[g["layer_index"]]
                    dt = drops(g, "train")[g["layer_index"]]
                    if de > 0:
                        ratio.append(dt / de)
        if surv or ratio:
            rows.append([kind, st, len(ratio), fmt(med(surv)), fmt(med(ratio))])
print(table(["kind", "stage", "n", "median survival_train", "median train drop / eval drop"], rows))

print("\nD. All candidates (not only grown), V3 B6 runs pooled: median train drop / eval drop per layer,")
print("   over events where the eval drop > 0; split events 0-3 / 4-19")
rows = []
for L in range(8):
    early, late = [], []
    for arm in ("V3-eval", "V3-train"):
        for s in SEEDS:
            for k, g in enumerate(load(arm, s)["growth"]):
                de, dt = drops(g, "eval")[L], drops(g, "train")[L]
                if de > 0:
                    (early if k < 4 else late).append(dt / de)
    rows.append([LAYER[L], len(early), fmt(med(early)), len(late), fmt(med(late))])
print(table(["layer", "n ev0-3", "median ratio ev0-3", "n ev4-19", "median ratio ev4-19"], rows))
print("\nD2. Same for the baseline B6 runs")
rows = []
for L in range(8):
    early, late = [], []
    for arm in ("base-eval", "base-train"):
        for s in SEEDS:
            for k, g in enumerate(load(arm, s)["growth"]):
                de, dt = drops(g, "eval")[L], drops(g, "train")[L]
                if de > 0:
                    (early if k < 4 else late).append(dt / de)
    rows.append([LAYER[L], len(early), fmt(med(early)), len(late), fmt(med(late))])
print(table(["layer", "n ev0-3", "median ratio ev0-3", "n ev4-19", "median ratio ev4-19"], rows))
