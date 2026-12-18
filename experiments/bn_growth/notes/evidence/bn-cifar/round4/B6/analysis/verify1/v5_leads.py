"""C4, C12, C13, C22, C16 and C3's range: leads, margins, ratios, gaps, retention."""
from __future__ import annotations

import statistics

from vcommon import B6ARMS, NAMES, OTH, S0, SEEDS, drop, first, lead, load, margin, med

print("== C3: score lead while stage 0 empty, drop-train runs, exact min/max ==")
vals = []
for a in ("V3-train", "base-train"):
    for s in SEEDS:
        r = load(a, s)
        for g in r["growth"]:
            if any(x["layer_index"] in S0 for x in r["growth"][:r["growth"].index(g)]):
                break
            vals.append((lead(g["first_order_improvements"]), a, s))
print("  min", min(vals), "max", max(vals), "n", len(vals))

print("\n== C4: train/eval drop ratio per layer, all candidates, V3 B6 runs (eval drop > 0) ==")
for L in range(8):
    early, late = [], []
    for a in ("V3-train", "V3-eval"):
        for s in SEEDS:
            for k, g in enumerate(load(a, s)["growth"]):
                de, dt = drop(g, "eval")[L], drop(g, "train")[L]
                if de > 0:
                    (early if k < 4 else late).append(dt / de)
    print(f"  {NAMES[L]}: ev0-3 n={len(early)} median {med(early):.3f}; ev4-19 n={len(late)} median {med(late):.3f}")
print("  V3-train: train lead > 1 count; eval lead median over events 1-19")
for s in SEEDS:
    r = load("V3-train", s)
    tl = [lead(drop(g, "train")) for g in r["growth"]]
    el = [lead(drop(g, "eval")) for g in r["growth"]]
    above = sum(1 for x in tl if x is None or x > 1)  # None = den <= 0
    nonepos = sum(1 for g in r["growth"] if max(drop(g, "train")[i] for i in OTH) <= 0)
    print(f"   s{s}: train lead > 1 at {sum(1 for x in tl if x is not None and x > 1)} events (den<=0 at {nonepos});"
          f" events with train lead > 1: {[k for k, x in enumerate(tl) if x is not None and x > 1]};"
          f" eval lead median ev1-19 {med(el[1:]):.3f}")

print("\n== C12: V3-eval eval leads ==")
for s in SEEDS:
    r = load("V3-eval", s)
    el = [lead(drop(g, "eval")) for g in r["growth"]]
    hl = [lead(drop(g, "eval", True)) for g in r["growth"]]
    g0 = r["growth"][0]
    d0 = drop(g0, "eval")
    best_oth = max(OTH, key=lambda i: d0[i])
    print(f"  s{s}: ev0 drops S0B0 {d0[0]:.4f} S0B1 {d0[4]:.4f} (bit-equal {d0[0] == d0[4]}), best other {NAMES[best_oth]} {d0[best_oth]:.4f};"
          f" ev0 lead {el[0]:.3f} held-out {hl[0]:.3f}")
    print(f"      ev1-19 lead: median {med(el[1:]):.3f} max {max(el[1:]):.3f}; events >1 {sum(x > 1 for x in el[1:])};"
          f" events 2-5 {[round(x, 3) for x in el[2:6]]}")
    print(f"      all leads: {[round(x, 3) for x in el]}")

print("\n== C13: V3-eval s0 at its stage-0 events ==")
r = load("V3-eval", 0)
rows = []
for k, g in enumerate(r["growth"]):
    if g["layer_index"] not in S0:
        continue
    de, dh, dt = drop(g, "eval"), drop(g, "eval", True), drop(g, "train")
    rows.append(dict(k=k, el=lead(de), em=margin(de), hm=margin(dh), hl=lead(dh), tl=lead(dt),
                     sl=lead(g["first_order_improvements"])))
for x in rows:
    print(f"  ev{x['k']:2d}: eval lead {x['el']:.3f} margin {x['em']:+.4f}; held-out margin {x['hm']:+.4f} lead {x['hl']:.3f};"
          f" train lead {x['tl']:.3f}; score lead {x['sl']:.3f}")
print(f"  n={len(rows)}; eval lead {min(x['el'] for x in rows):.3f}-{max(x['el'] for x in rows):.3f} median {med([x['el'] for x in rows]):.4f};"
      f" margin {min(x['em'] for x in rows):+.4f}..{max(x['em'] for x in rows):+.4f}; held-out margin {min(x['hm'] for x in rows):+.4f}..{max(x['hm'] for x in rows):+.4f};"
      f" held-out lead>1 {sum(x['hl'] > 1 for x in rows)}; train lead<1 {sum(x['tl'] < 1 for x in rows)} median {med([x['tl'] for x in rows]):.3f};"
      f" score lead median {med([x['sl'] for x in rows]):.3f} >1 {sum(x['sl'] > 1 for x in rows)}")
print("  V3 partners at their stage-0 events: score lead")
for s in SEEDS:
    rr = load("V3", s)
    sl = [(k, lead(g["first_order_improvements"])) for k, g in enumerate(rr["growth"]) if g["layer_index"] in S0]
    print(f"   s{s}: n={len(sl)} median {med([x for _, x in sl]):.3f}; events 1-3 {[round(x, 2) for k, x in sl if 1 <= k <= 3]}")

print("\n== C22 (and C13 noise): per run median best-second gap (eligible, own mode) and |scoring - held-out| grown ==")
for a in B6ARMS:
    mode = a.split("-")[1]
    for s in SEEDS:
        r = load(a, s)
        gaps, gaps_dedup, errs = [], [], []
        for g in r["growth"]:
            d, h = drop(g, mode), drop(g, mode, True)
            el = g["selection"]["eligible"]
            v = sorted((d[i] for i in el), reverse=True)
            gaps.append(v[0] - v[1])
            # treat the bit-equal empty stage-0 pair as one candidate
            el2 = [i for i in el if not (i == 4 and 0 in el and d[0] == d[4])]
            v2 = sorted((d[i] for i in el2), reverse=True)
            gaps_dedup.append(v2[0] - v2[1])
            L = g["layer_index"]
            errs.append(abs(d[L] - h[L]))
        print(f"  {a:10s} s{s}: gap median {med(gaps):.4f} (0/4 tie merged: {med(gaps_dedup):.4f}; zero gaps {sum(x == 0 for x in gaps)});"
              f" |scoring-held-out| grown median {med(errs):.4f}")

print("\n== C16: relative retention of the grown layer's eval drop ==")
groups: dict[str, list[float]] = {}
for a in B6ARMS:
    for s in SEEDS:
        r = load(a, s)
        for k in range(19):
            g, g1 = r["growth"][k], r["growth"][k + 1]
            d0, d1 = drop(g, "eval"), drop(g1, "eval")
            L = g["layer_index"]
            if d0[L] <= 0 or d1[L] <= 0:
                continue
            oth = [d1[i] / d0[i] for i in range(8) if i != L and d0[i] > 0 and d1[i] > 0]
            rel = (d1[L] / d0[L]) / statistics.median(oth)
            st0 = L in S0
            if a.startswith("base"):
                key = "baseline stage0" if st0 else "baseline elsewhere"
            elif first(g):
                key = "V3 first"
            elif g["channels_installed"]["gain_new"] < 0.05:
                key = "V3 regrow g<0.05 stage0" if st0 else "V3 regrow g<0.05 elsewhere"
            else:
                key = "V3 regrow g>=0.05"
            groups.setdefault(key, []).append(rel)
            if not a.startswith("base") and g["channels_installed"]["gain_new"] >= 0.05:
                groups.setdefault("V3 any g>=0.05 (first+regrow)", []).append(rel)
for key in sorted(groups):
    v = groups[key]
    q = statistics.quantiles(v, n=4) if len(v) > 1 else [v[0]] * 3
    print(f"  {key:32s} n={len(v):3d} median {statistics.median(v):.3f} q25 {q[0]:.3f} q75 {q[2]:.3f}")
