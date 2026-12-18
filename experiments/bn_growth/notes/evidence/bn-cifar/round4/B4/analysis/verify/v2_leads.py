"""Verify rule-C6..C10: score lead, realised lead, score vs drop agreement in B4 (and context leads)."""
from __future__ import annotations

import math
from collections import Counter

from vcommon import NAMES, OTHERS, SEEDS, STAGE0, adam, b4, median, sgd05


def lead(v):
    """max over stage 0 / max over six others (ratio; sign kept)."""
    num = max(v[i] for i in STAGE0)
    den = max(v[i] for i in OTHERS)
    return num / den if den > 0 else (math.inf if num > 0 else math.nan), num, den


def drops(g, mode):
    """Per-layer drops from line_search_all."""
    ls = g["line_search_all"]
    if mode == "eval":
        return [ls["loss_before_eval"] - x for x in ls["loss_best_eval"]]
    return [ls["loss_before_train"] - x for x in ls["loss_best_train_installed"]]


def argset(v):
    """Exact maximum set."""
    m = max(v)
    return {i for i, x in enumerate(v) if x == m}


def binom_tail(k, n, p):
    """P(X >= k)."""
    return sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1))


runs = {(v, s): b4(v, s) for v in ("V3", "baseline") for s in SEEDS}

print("=== C6: score lead per event ===")
for (v, s), r in runs.items():
    leads = [lead(g["first_order_improvements"])[0] for g in r["growth"]]
    above = [k for k, x in enumerate(leads) if x > 1]
    st0 = [k for k, g in enumerate(r["growth"]) if g["layer_index"] in STAGE0]
    first_le1 = next(k for k, x in enumerate(leads) if x <= 1)
    later = [x for k, x in enumerate(leads) if k >= first_le1]
    print(f"{v:8s} s{s}: leads ev0-6 {[round(x, 3) for x in leads[:7]]}; >1 at {above}; stage-0 growths {st0};"
          f" equal {above == st0}; max {max(leads):.3f} at ev{leads.index(max(leads))}; first <=1 at ev{first_le1};"
          f" largest from then {max(later):.3f}; ev1-19 >1: {sum(1 for x in leads[1:] if x > 1)};"
          f" late (ev10-19) range {min(leads[10:]):.3f}-{max(leads[10:]):.3f}; ev5-19 range {min(leads[5:]):.3f}-{max(leads[5:]):.3f}")

print("\ncontext leads")
for label, fn in (("Adam", adam), ("SGD lr0.05", sgd05)):
    for v in ("V3", "baseline"):
        for s in SEEDS:
            r = fn(v, s)
            leads = [lead(g["first_order_improvements"])[0] for g in r["growth"]]
            print(f"{label} {v} s{s}: >1 at {sum(1 for x in leads if x > 1)} events, max {max(leads):.3f}, ev0 {leads[0]:.3f}")

print("\n=== C7/C8: realised lead at stage-0 growths ===")
rows = []
for (v, s), r in runs.items():
    for k, g in enumerate(r["growth"]):
        if g["layer_index"] not in STAGE0:
            continue
        de, dt = drops(g, "eval"), drops(g, "train")
        le, ne, dne = lead(de)
        lt, nt, dnt = lead(dt)
        li = g["layer_index"]
        ce = de[li] / max(de[i] for i in OTHERS)
        ct = dt[li] / max(dt[i] for i in OTHERS)
        sc = lead(g["first_order_improvements"])[0]
        rows.append((v, s, k, li, le, lt, ce, ct, sc))
        print(f"{v:8s} s{s} ev{k} layer {NAMES[li]}: score {sc:.3f} realised eval {le:.3f} train {lt:.3f}"
              f" | chosen eval {ce:.3f} train {ct:.3f} | stage0 train drop {nt:.5f} (d0 {dt[0]:.5f} d4 {dt[4]:.5f}) den_t {dnt:.5f}"
              f" | d0e {de[0]:.6f} d4e {de[4]:.6f}")
v3rows = [x for x in rows if x[0] == "V3"]
for name, idx in (("eval", 4), ("train", 5), ("chosen eval", 6), ("chosen train", 7), ("score", 8)):
    vals = [x[idx] for x in v3rows]
    print(f"V3 all {len(vals)}: {name} range {min(vals):.3f}-{max(vals):.3f}, below 1 at {sum(1 for x in vals if x < 1)}")
    later = [x[idx] for x in v3rows if x[2] >= 1]
    print(f"   events 1+ ({len(later)}): range {min(later):.3f}-{max(later):.3f}, below 1 at {sum(1 for x in later if x < 1)}")
    for s in SEEDS:
        ls_ = [x[idx] for x in v3rows if x[2] >= 1 and x[1] == s]
        print(f"     s{s}: n {len(ls_)} below1 {sum(1 for x in ls_ if x < 1)}")
diffs = [(x[1], x[2], round(x[4], 3), round(x[6], 3), round(x[5], 3), round(x[7], 3)) for x in v3rows
         if abs(x[4] - x[6]) > 1e-12 or abs(x[5] - x[7]) > 1e-12]
print("chosen != stage-level at (seed, ev, stage eval, chosen eval, stage train, chosen train):", diffs)
regrowths = [x for x in v3rows if x[2] >= 1 and x[3] == 0]
print(f"V3 stage-0 events 1+ that are S0B0 regrowths: {len(regrowths)}; other events 1+: {[(x[1], x[2], NAMES[x[3]]) for x in v3rows if x[2] >= 1 and x[3] != 0]}")
for name, idx in (("eval", 4), ("train", 5)):
    vals = [x[idx] for x in regrowths]
    print(f"   S0B0 regrowths only: {name} below 1 at {sum(1 for x in vals if x < 1)}/{len(vals)}")
# eval equality V3 vs baseline at ev0
for s in SEEDS:
    a = [x for x in rows if x[0] == "V3" and x[1] == s and x[2] == 0][0]
    b = [x for x in rows if x[0] == "baseline" and x[1] == s and x[2] == 0][0]
    print(f"ev0 s{s}: eval lead V3 {a[4]!r} baseline {b[4]!r} diff {a[4] - b[4]:.2e}")

print("\n=== C9/C10: agreement over all 120 events ===")
stats = Counter()
exp_e = exp_t = 0.0
miss_e, miss_t = [], []
per = {}
score_best_s2b0 = Counter()
eval_best_layers = Counter()
stage0_eval_best = Counter()
stage0_score_best = Counter()
ties = Counter()
neg_train_events = 0
zero_amp = 0
sub = {}
for (v, s), r in runs.items():
    for k, g in enumerate(r["growth"]):
        F = g["first_order_improvements"]
        de, dt = drops(g, "eval"), drops(g, "train")
        S, De, Dt = argset(F), argset(de), argset(dt)
        ch = g["layer_index"]
        assert ch in S
        if len(S) > 1: ties["score"] += 1
        if len(De) > 1: ties["eval"] += 1
        if len(Dt) > 1: ties["train"] += 1
        ae, at = bool(S & De), bool(S & Dt)
        ce, ct = ch in De, ch in Dt
        both = bool(De & Dt)
        ident = De == Dt
        for key, val in (("ae", ae), ("at", at), ("ce", ce), ("ct", ct), ("both", both), ("ident", ident)):
            stats[(v, key)] += val
            stats[(v, s, key)] += val
            if k >= 1:
                stats[("1+", key)] += val
        exp_e += len(De) / 8
        exp_t += len(Dt) / 8
        sub.setdefault(v, [0.0, 0.0])
        sub[v][0] += len(De) / 8
        sub[v][1] += len(Dt) / 8
        if not ce:
            best = max(de)
            miss_e.append((best - de[ch]) / best if best > 0 else None)
        if not ct:
            best = max(dt)
            miss_t.append((best - dt[ch]) / best if best > 0 else None)
        if 2 in S: score_best_s2b0[v] += 1
        for i in De: eval_best_layers[NAMES[i]] += 1
        if De & set(STAGE0): stage0_eval_best[v] += 1
        if S & set(STAGE0): stage0_score_best[v] += 1
        if any(x < 0 for x in dt): neg_train_events += 1
        if any(a == 0 for a in g["line_search_all"]["best_amplitude"]): zero_amp += 1
n = 120
for key, label, exp in (("ae", "eval", exp_e), ("at", "train", exp_t)):
    cnt = stats[("V3", key)] + stats[("baseline", key)]
    print(f"{label}-best (score set meets): {cnt}/{n} = {100 * cnt / n:.1f}% expected {exp:.2f} = {100 * exp / n:.2f}% p={binom_tail(cnt, n, 0.125):.4f}")
    c2 = stats[("V3", "c" + key[1])] + stats[("baseline", "c" + key[1])]
    print(f"   chosen layer in set: {c2}/{n}")
    c1 = stats[("1+", key)]
    print(f"   events 1-19: {c1}/114 = {100 * c1 / 114:.1f}%")
    for v in ("V3", "baseline"):
        c = stats[(v, key)]
        print(f"   {v}: {c}/60 = {100 * c / 60:.1f}% p={binom_tail(c, 60, 0.125):.4f} expected {sub[v][0 if key == 'ae' else 1]:.2f}")
me = [x for x in miss_e if x is not None]
mt = [x for x in miss_t if x is not None]
print(f"miss eval: n={len(miss_e)} (valid {len(me)}) median given up {100 * median(me):.2f}%")
print(f"miss train: n={len(miss_t)} (valid {len(mt)}) median given up {100 * median(mt):.2f}%")
print(f"score best includes S2B0: {dict(score_best_s2b0)}")
print(f"eval-best layers: {dict(eval_best_layers)}")
print(f"stage0 eval-best: {dict(stage0_eval_best)}; stage0 score-best: {dict(stage0_score_best)}")
print(f"tie events: {dict(ties)}; events with a best amplitude 0: {zero_amp}; events with >=1 negative train drop: {neg_train_events}")
both = stats[("V3", "both")] + stats[("baseline", "both")]
ident = stats[("V3", "ident")] + stats[("baseline", "ident")]
print(f"C10: eval-best meets train-best {both}/120, identical {ident}; V3 {stats[('V3', 'both')]} baseline {stats[('baseline', 'both')]}; 1+ {stats[('1+', 'both')]}")
for v in ("V3", "baseline"):
    print(f"   {v}: per run {[stats[(v, s, 'both')] for s in SEEDS]}")
