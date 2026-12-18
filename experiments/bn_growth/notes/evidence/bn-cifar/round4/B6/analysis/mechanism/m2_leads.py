"""Q2: per-event stage-0 drops and leads in the B6 runs, focus on V3 drop-eval seed 0.

Per event: grown layer, TINY's choice, best stage-0 eval drop (layer) and best eval drop elsewhere,
eval lead, train lead, held-out eval and train leads, score lead (first_order_improvements),
chosen s* and install gain. Lead = max over layers 0/4 / max over the six others (None if den <= 0).

Run: python3 m2_leads.py > m2_leads.txt
"""
from __future__ import annotations

import numpy as np

from common import (LAYER, OTHERS, SEEDS, STAGE0, drops, fmt, lead, load, med, table)

B6_ARMS = ("V3-eval", "base-eval", "V3-train", "base-train")


def best(values: list[float], idx: tuple[int, ...]) -> tuple[int, float]:
    """(layer, value) of the maximum over idx (lowest index on ties)."""
    top = max(values[i] for i in idx)
    return min(i for i in idx if values[i] == top), top


def lead_s(v: float | None) -> str:
    """Format a lead."""
    return "n/a" if v is None else f"{v:.2f}"


def event_table(arm: str, seed: int) -> list[dict]:
    """Per-event dicts of drops and leads."""
    run = load(arm, seed)
    out = []
    for k, g in enumerate(run["growth"]):
        de, dt = drops(g, "eval"), drops(g, "train")
        he, ht = drops(g, "eval", True), drops(g, "train", True)
        sc = g["first_order_improvements"]
        b0e, v0e = best(de, STAGE0)
        boe, voe = best(de, OTHERS)
        b0t, v0t = best(dt, STAGE0)
        bot, vot = best(dt, OTHERS)
        out.append(dict(
            event=k, layer=g["layer_index"], free=g["free_choice_index"], s=g["amplitude"],
            g_inst=g["channels_installed"]["gain_new"],
            b0e=b0e, v0e=v0e, boe=boe, voe=voe, b0t=b0t, v0t=v0t, bot=bot, vot=vot,
            le=lead(de), lt=lead(dt), lhe=lead(he), lht=lead(ht), ls=lead(sc),
            chosen_e=de[g["layer_index"]], chosen_t=dt[g["layer_index"]],
            chosen_he=he[g["layer_index"]], chosen_ht=ht[g["layer_index"]],
            amp0=g["line_search_all"]["best_amplitude"][b0e],
            train_best=int(np.argmax(dt)), eval_best=int(np.argmax(de)),
            heval_best=int(np.argmax(he)),
        ))
    return out


TABLES = {(arm, s): event_table(arm, s) for arm in B6_ARMS for s in SEEDS}

print("=" * 100)
print("A. V3 drop-eval seed 0, per event")
print("=" * 100)
for arm, s in (("V3-eval", 0), ("base-eval", 0), ("V3-eval", 1), ("V3-eval", 2)):
    print(f"\n  {arm} seed {s}")
    rows = []
    for r in TABLES[(arm, s)]:
        rows.append([r["event"], LAYER[r["layer"]], LAYER[r["free"]],
                     f"{LAYER[r['b0e']]} {r['v0e']:.4f}", f"{LAYER[r['boe']]} {r['voe']:.4f}",
                     lead_s(r["le"]), lead_s(r["lhe"]),
                     f"{LAYER[r['b0t']]} {r['v0t']:+.4f}", f"{LAYER[r['bot']]} {r['vot']:+.4f}",
                     lead_s(r["lt"]), lead_s(r["lht"]), lead_s(r["ls"]), LAYER[r["train_best"]],
                     r["s"], fmt(r["g_inst"])])
    print(table(["ev", "grown", "TINY", "best st0 eval drop", "best other eval drop", "eval lead",
                 "held-out eval lead", "best st0 train drop", "best other train drop", "train lead",
                 "held-out train lead", "score lead", "train-best layer", "s*", "g@inst"], rows))

print("\n" + "=" * 100)
print("B. Summary per B6 run: events with eval lead > 1; at the stage-0 events grown: median eval lead,")
print("   held-out eval lead > 1 count, train lead < 1 count, median train lead, score lead > 1 count")
print("=" * 100)
rows = []
for arm in B6_ARMS:
    for s in SEEDS:
        tt = TABLES[(arm, s)]
        st0 = [r for r in tt if r["layer"] in STAGE0]
        n_le = sum(1 for r in tt if r["le"] is not None and r["le"] > 1)
        n_lt = sum(1 for r in tt if r["lt"] is not None and r["lt"] > 1)
        n_ls = sum(1 for r in tt if r["ls"] is not None and r["ls"] > 1)
        rows.append([
            arm, s, len(st0), n_le, n_lt, n_ls,
            fmt(med([r["le"] for r in st0])) if st0 else "-",
            f"{sum(1 for r in st0 if r['lhe'] is not None and r['lhe'] > 1)}/{len(st0)}",
            f"{sum(1 for r in st0 if r['lt'] is not None and r['lt'] < 1)}/{len(st0)}",
            fmt(med([r["lt"] for r in st0])) if st0 else "-",
            f"{sum(1 for r in st0 if r['ls'] is not None and r['ls'] > 1)}/{len(st0)}",
            fmt(med([r["ls"] for r in st0])) if st0 else "-",
        ])
print(table(["arm", "seed", "stage-0 events grown", "events eval lead>1", "events train lead>1",
             "events score lead>1", "st0 grown: med eval lead", "st0 grown: held-out eval lead>1",
             "st0 grown: train lead<1", "st0 grown: med train lead", "st0 grown: score lead>1",
             "st0 grown: med score lead"], rows))

print("\nC. V3 drop-eval seed 0, stage-0 events grown: eval lead margin (best st0 - best other, nats),")
print("   held-out margin, and the train-mode drop of the grown stage-0 layer and of the train-best layer")
rows = []
for r in TABLES[("V3-eval", 0)]:
    if r["layer"] not in STAGE0:
        continue
    run = load("V3-eval", 0)
    g = run["growth"][r["event"]]
    he = drops(g, "eval", True)
    dt = drops(g, "train")
    margin_ho = max(he[i] for i in STAGE0) - max(he[i] for i in OTHERS)
    rows.append([r["event"], LAYER[r["layer"]], f"{r['v0e'] - r['voe']:+.4f}", f"{margin_ho:+.4f}",
                 f"{r['chosen_e']:.4f}", f"{r['chosen_t']:+.4f}", f"{LAYER[r['train_best']]} {max(dt):+.4f}",
                 f"{r['chosen_ht']:+.4f}"])
print(table(["ev", "grown", "eval margin (scoring)", "eval margin (held-out)", "grown eval drop",
             "grown train drop", "train-best layer: drop", "grown held-out train drop"], rows))

print("\nD. Per run, median over events of: best-minus-second eval drop among eligible layers, and")
print("   |eval drop(scoring) - eval drop(held-out)| of the grown layer")
rows = []
for arm in B6_ARMS:
    for s in SEEDS:
        run = load(arm, s)
        gaps, errs = [], []
        mode = arm.split("-")[1]
        for g in run["growth"]:
            d = drops(g, mode)
            h = drops(g, mode, True)
            elig = g["selection"]["eligible"]
            vals = sorted((d[i] for i in elig), reverse=True)
            if len(vals) > 1:
                gaps.append(vals[0] - vals[1])
            errs.append(abs(d[g["layer_index"]] - h[g["layer_index"]]))
        rows.append([arm, s, mode, f"{np.median(gaps):.4f}", f"{np.median(errs):.4f}"])
print(table(["arm", "seed", "selection mode", "median best-second gap", "median |scoring - held-out| grown"],
            rows))
