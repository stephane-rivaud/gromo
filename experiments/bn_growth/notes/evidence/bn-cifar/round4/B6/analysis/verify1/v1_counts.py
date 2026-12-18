"""C1, C2, C17, C3: placement counts, rule verdicts, layer sequences, TINY's choice and score lead."""
from __future__ import annotations

from collections import Counter

from vcommon import ALL, B6ARMS, COST, NAMES, S0, SEEDS, first, lead, load

info = {}
for arm in ALL:
    for s in SEEDS:
        r = load(arm, s)
        seq = [g["layer_index"] for g in r["growth"]]
        st0 = [k for k, L in enumerate(seq) if L in S0]
        ch = {st: sum(g["added_neurons"] for g in r["growth"] if g["layer_index"] % 4 == st) for st in range(4)}
        p3 = sum(g["added_neurons"] * COST[g["layer_index"]] for g in r["growth"] if g["layer_index"] % 4 == 3)
        nfirst = sum(first(g) for g in r["growth"])
        info[(arm, s)] = dict(seq=seq, st0=st0, n0=len(st0), n0_late=sum(k >= 4 for k in st0), ch=ch, p3=p3,
                              nfirst=nfirst, nreg=20 - nfirst)
        c = Counter(NAMES[L] for L in seq)
        print(f"{arm:10s} s{s}: stage0 events {len(st0):2d} (4-19: {sum(k >= 4 for k in st0):2d}) at {st0}; "
              f"ch/stage {ch}; params stage3 {p3}; ev0 {NAMES[seq[0]]}; first/regrow {nfirst}/{20 - nfirst}; "
              f"layers {dict(sorted(c.items()))}")
        print(f"{'':15s}seq {' '.join(NAMES[L] for L in seq)}")

print("\n== C2 rules ==")
for mode in ("train", "eval"):
    v = [info[(f"V3-{mode}", s)]["n0"] for s in SEEDS]
    b = [info[(f"base-{mode}", s)]["n0"] for s in SEEDS]
    art = sum(v[i] <= b[i] + 2 for i in range(3))
    surv = sum(v[i] >= 6 and v[i] >= b[i] + 4 for i in range(3))
    verdict = "selection artefact" if art == 3 else ("lock-in survives" if surv == 3 else "partial")
    plan = sum(x <= 3 for x in v)
    print(f"drop-{mode}: V3 {v} base {b}; V3<=base+2 in {art}/3; survives-condition in {surv}/3 -> {verdict};"
          f" plan rule (<=3 per seed) holds in {plan}/3")
    vl = [info[(f"V3-{mode}", s)]["n0_late"] for s in SEEDS]
    bl = [info[(f"base-{mode}", s)]["n0_late"] for s in SEEDS]
    print(f"    events 4-19: V3 {vl} base {bl}; same comparator on 4-19: artefact {sum(vl[i] <= bl[i] + 2 for i in range(3))}/3,"
          f" survives {sum(vl[i] >= 6 and vl[i] >= bl[i] + 4 for i in range(3))}/3")

print("\n== C3: TINY's choice inside drop runs, score lead ==")
for arm in B6ARMS:
    for s in SEEDS:
        r = load(arm, s)
        free0 = sum(g["free_choice_index"] in S0 for g in r["growth"])
        agree = sum(g["free_choice_index"] == g["layer_index"] for g in r["growth"])
        # score lead while stage 0 empty / after opened
        opened = None
        opener_first_gain = None
        empty_leads, after_leads = [], []
        for k, g in enumerate(r["growth"]):
            L = lead(g["first_order_improvements"])
            if opened is None:
                empty_leads.append(L)
            else:
                after_leads.append(L)
            if opened is None and g["layer_index"] in S0:
                opened = k
        print(f"{arm:10s} s{s}: TINY choice in stage0 {free0}/20; grown==TINY {agree}/20; stage0 opened at {opened}; "
              f"empty-stage0 events {len(empty_leads)}: score lead >1 {sum(x > 1 for x in empty_leads)}/{len(empty_leads)} "
              f"range {min(empty_leads):.3f}-{max(empty_leads):.3f}; after opening: >1 {sum(x > 1 for x in after_leads)}/{len(after_leads)}")
