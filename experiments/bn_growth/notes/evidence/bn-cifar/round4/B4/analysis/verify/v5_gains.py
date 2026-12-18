"""Verify mechanism-Q2 (first installs, regrowths), Q3 (dead), Q4 (capacity), proxy-limit, install-drops, not-shown."""
from __future__ import annotations

import statistics
from collections import defaultdict

from vcommon import EV, NAMES, SEEDS, b4, epoch, kinds, load, median, sgd05

med = median


def entry(run, k, e):
    """Channel state of event k at the end of epoch e (None if absent)."""
    for c in epoch(run, e)["channels"]:
        if c["event"] == k:
            return c
    return None


def after_growth(run, k, j):
    """State of event k right after growth j."""
    for c in run["growth"][j].get("channels_after_growth", []):
        if c["event"] == k:
            return c
    return None


def is_dead(c):
    """dead_fraction_new >= 0.5, or the proxy median beta / median |gamma| < -3 when the field is absent."""
    if c is None:
        return None
    if "dead_fraction_new" in c and c["dead_fraction_new"] is not None:
        return c["dead_fraction_new"] >= 0.5
    return c["bias_new"] / c["gain_new"] < -3


R = {}
for s in SEEDS:
    R[("B4 V3", s)] = b4("V3", s)
    R[("B4 bl", s)] = b4("baseline", s)
    R[("05 V3", s)] = sgd05("V3", s)
    R[("05 bl", s)] = sgd05("baseline", s)


def events(run):
    """Per-event dicts with layer, kind, epoch, install state, amplitude."""
    out = []
    for k, (g, kind) in enumerate(zip(run["growth"], kinds(run))):
        out.append({"k": k, "layer": NAMES[g["layer_index"]], "kind": kind, "E": g["epoch"],
                    "inst": g["channels_installed"], "amp": g["amplitude"], "g": g})
    return out


print("=== Q2 first installs ===")
for arm in ("B4 V3", "05 V3"):
    for s in SEEDS:
        r = R[(arm, s)]
        for ev in events(r):
            if ev["kind"] != "first":
                continue
            E = ev["E"]
            vals = [ev["inst"]["gain_new"]]
            for e in (E + 1, E + 2, E + 10, 50):
                c = entry(r, ev["k"], min(e, 50))
                vals.append(c["gain_new"] if c else None)
            print(f"{arm} s{s} ev{ev['k']} {ev['layer']} s*={ev['amp']}: install {vals[0]:.3f} +1 {vals[1]:.3f} +2 {vals[2]:.3f}"
                  f" +10 {vals[3]:.3f} ep50 {vals[4]:.3f}")
for s in SEEDS:
    r = R[("B4 bl", s)]
    ev = events(r)
    f50 = [entry(r, e["k"], 50)["gain_new"] for e in ev if e["kind"] == "first"]
    g50 = [entry(r, e["k"], 50)["gain_new"] for e in ev if e["kind"] == "regrowth"]
    inst = sorted(set(e["inst"]["gain_new"] for e in ev))
    print(f"B4 bl s{s}: install gains {inst}; first installs ep50 {[round(x, 3) for x in f50]} median {med(f50):.3f};"
          f" regrowths ep50 median {med(g50):.3f} min {min(g50):.3f} max {max(g50):.3f}")

print("\n=== Q2 regrowths ===")
pool = defaultdict(list)
for arm in ("B4 V3", "05 V3", "B4 bl"):
    for s in SEEDS:
        r = R[(arm, s)]
        per_run = defaultdict(list)
        for ev in events(r):
            if ev["kind"] != "regrowth":
                continue
            E = ev["E"]
            row = {"arm": arm, "s": s, "k": ev["k"], "layer": ev["layer"], "amp": ev["amp"],
                   "inst": ev["inst"]["gain_new"], "p1": entry(r, ev["k"], E + 1)["gain_new"],
                   "p2": entry(r, ev["k"], E + 2)["gain_new"], "e50": entry(r, ev["k"], 50)["gain_new"],
                   "fo_inst": ev["inst"]["fan_out_new"], "fo50": entry(r, ev["k"], 50)["fan_out_new"]}
            pool[(arm, ev["layer"])].append(row)
            per_run["all"].append(row)
        rr = per_run["all"]
        print(f"{arm} s{s}: {len(rr)} regrowths; medians install {med([x['inst'] for x in rr]):.3g} +1 {med([x['p1'] for x in rr]):.3g}"
              f" +2 {med([x['p2'] for x in rr]):.3g} ep50 {med([x['e50'] for x in rr]):.3g}")
for (arm, layer), rows in sorted(pool.items()):
    inst = [x["inst"] for x in rows]
    e50 = [x["e50"] for x in rows]
    ratio = [x["e50"] / x["inst"] for x in rows]
    amps = [x["amp"] for x in rows]
    gps = [x["inst"] / x["amp"] for x in rows]
    print(f"{arm} {layer}: n {len(rows)} install median {med(inst):.3g} range {min(inst):.3g}-{max(inst):.3g};"
          f" ep50 median {med(e50):.3g} range {min(e50):.3g}-{max(e50):.3g}; ratio median {med(ratio):.3g};"
          f" >=0.1 at ep50 {sum(1 for x in e50 if x >= 0.1)} {[round(x['e50'], 3) for x in rows if x['e50'] >= 0.1]}"
          f" (ratios {[round(x['e50'] / x['inst'], 1) for x in rows if x['e50'] >= 0.1]}, s* {[x['amp'] for x in rows if x['e50'] >= 0.1]});"
          f" ep50>=install {sum(1 for x in rows if x['e50'] >= x['inst'])}; s* median {med(amps)}; gain/s* median {med(gps):.3f};"
          f" s* values {sorted(set(amps))}")
    if arm == "B4 V3" and layer == "S0B0":
        print("    S0B0 regrowths:", [(x["s"], x["k"], x["amp"], round(x["inst"], 4), round(x["e50"], 3)) for x in rows])

print("\n=== Q3 dead regrowths ===")
for arm in ("B4 V3", "05 V3", "B4 bl", "05 bl"):
    tot = within = at50 = 0
    deadlist = []
    for s in SEEDS:
        r = R[(arm, s)]
        for ev in events(r):
            if ev["kind"] != "regrowth":
                continue
            tot += 1
            E = ev["E"]
            w1, w2 = is_dead(entry(r, ev["k"], E + 1)), is_dead(entry(r, ev["k"], E + 2))
            within += bool(w1 or w2)
            d50 = is_dead(entry(r, ev["k"], 50))
            at50 += bool(d50)
            if d50:
                deadlist.append((s, ev["k"], ev["layer"]))
    print(f"{arm}: regrowths {tot}; dead within 2 epochs {within}; dead at ep50 {at50}; {deadlist}")

print("\nkill mechanism in B4 V3 / baseline: fan-out jump at next same-block growth")
for arm in ("B4 V3", "B4 bl"):
    others = []
    for s in SEEDS:
        r = R[(arm, s)]
        evs = events(r)
        firsts_seen = defaultdict(int)
        for ev in evs:
            if ev["kind"] != "regrowth":
                continue
            nxt = next((x for x in evs if x["k"] > ev["k"] and x["layer"] == ev["layer"]), None)
            if nxt is None:
                continue
            before = entry(r, ev["k"], nxt["E"])["fan_out_new"]
            after = after_growth(r, ev["k"], nxt["k"])["fan_out_new"]
            d1 = entry(r, ev["k"], nxt["E"] + 1)
            d50 = entry(r, ev["k"], 50)
            dead50 = d50["dead_fraction_new"] >= 0.5
            order = sum(1 for x in evs if x["layer"] == ev["layer"] and x["kind"] == "regrowth" and x["k"] <= ev["k"])
            row = (s, ev["k"], ev["layer"], order, nxt["k"], nxt["amp"], after / before, d1["dead_fraction_new"], d50["dead_fraction_new"])
            if dead50:
                print(f"  {arm} DEAD s{s} ev{ev['k']} {ev['layer']} (regrowth #{order}) next ev{nxt['k']} s*={nxt['amp']}"
                      f" fan-out x{after / before:.1f}; dead +1 {d1['dead_fraction_new']:.2f}; ep50 {d50['dead_fraction_new']:.2f}")
            else:
                others.append(row)
    if others:
        print(f"  {arm} others (n={len(others)}): fan-out x{min(x[6] for x in others):.2f}-{max(x[6] for x in others):.2f};"
              f" next s* values {sorted(set(x[5] for x in others))}; max dead +1 {max(x[7] for x in others):.2f}")
        big = [x for x in others if x[5] > 0.25]
        print(f"  {arm} others followed by s*>0.25: {[(x[0], x[1], x[2], x[5], round(x[6], 1)) for x in big]}")

print("\n=== Q4 capacity ===")
s2b0 = [x for x in pool[("B4 V3", "S2B0")]]
d50 = []
for x in s2b0:
    c = entry(R[("B4 V3", x["s"])], x["k"], 50)
    d50.append(c["dead_fraction_new"])
print(f"B4 V3 S2B0 regrowths: n {len(s2b0)}; dead>=0.5 {sum(1 for d in d50 if d >= 0.5)}; no dead channel {sum(1 for d in d50 if d == 0)};"
      f" |g| median {med([x['e50'] for x in s2b0]):.3g}; fan-out ep50 median {med([x['fo50'] for x in s2b0]):.3g} install {med([x['fo_inst'] for x in s2b0]):.3g};"
      f" |g|*fo median {med([x['e50'] * x['fo50'] for x in s2b0]):.3g}")
bl = pool[("B4 bl", "S2B0")]
print(f"B4 bl S2B0 regrowths: n {len(bl)}; |g| median {med([x['e50'] for x in bl]):.3g}; fan-out install {med([x['fo_inst'] for x in bl]):.3g}"
      f" ep50 {med([x['fo50'] for x in bl]):.3g}; |g|*fo median {med([x['e50'] * x['fo50'] for x in bl]):.3g}")
print(f"  ratio bl/V3 product medians {med([x['e50'] * x['fo50'] for x in bl]) / med([x['e50'] * x['fo50'] for x in s2b0]):.0f};"
      f" bl fan-out growth {med([x['fo50'] for x in bl]) / med([x['fo_inst'] for x in bl]):.2f}")

# first1
STB = EV / "round4" / "stageB"
f1rows = []
for s in SEEDS:
    r = load(STB / f"resnet18_adam_V3_eval_seed{s}_fgf1_replay-V3_lsall.json")
    for ev in events(r):
        if ev["kind"] != "regrowth":
            continue
        c = entry(r, ev["k"], 50)
        f1rows.append((s, ev["layer"], c["dead_fraction_new"], c["gain_new"], c["fan_out_new"]))
    fa = r.get("final_ablation", {})
    print(f"first1 s{s}: final_ablation keys {list(fa.keys())[:12]}")
    groups = fa.get("groups") or fa
    if isinstance(groups, dict):
        for name in ("regrowths", "regrowths_tiny"):
            gg = groups.get(name)
            print(f"   group {name}: {str(gg)[:400]}")
print(f"first1 regrowths: n {len(f1rows)}; dead>=0.5 {sum(1 for x in f1rows if x[2] >= 0.5)}; median dead fraction {med([x[2] for x in f1rows]):.3f};"
      f" |g| median {med([x[3] for x in f1rows]):.3g}; |g|*fo median {med([x[3] * x[4] for x in f1rows]):.3g}")
for layer in sorted(set(x[1] for x in f1rows)):
    sub = [x for x in f1rows if x[1] == layer]
    print(f"   {layer}: n {len(sub)} |g|*fo median {med([x[3] * x[4] for x in sub]):.3g}")


def block_sums(r, layer=None):
    """Sum of width*|g|*fan-out at ep50 by kind, optionally for one layer."""
    out = defaultdict(float)
    for ev in events(r):
        if layer and ev["layer"] != layer:
            continue
        c = entry(r, ev["k"], 50)
        out[ev["kind"]] += c["width"] * c["gain_new"] * c["fan_out_new"]
    return out


print("\nshare of regrowths in S2B0 block sum (ep50)")
for arm in ("B4 V3", "B4 bl"):
    shares = []
    for s in SEEDS:
        b = block_sums(R[(arm, s)], "S2B0")
        shares.append(b["regrowth"] / (b["regrowth"] + b["first"]))
    print(f"  {arm}: {[round(x, 3) for x in shares]}")
print("config final_ablation:", [R[("B4 V3", s)]["config"]["final_ablation"] for s in SEEDS], [R[("B4 bl", s)]["config"]["final_ablation"] for s in SEEDS])
# check that 'width' in entry equals the event's 32 channels
print("widths seen in ep50 entries (B4 V3 s0):", sorted(set(c["width"] for c in epoch(R[("B4 V3", 0)], 50)["channels"])))

print("\n=== proxy-limit: V3/baseline whole-network sums (32 channels per event x |g| x fan-out, ep50) ===")


def net_sums(r):
    """Per-kind sums using 32 x gain x fan-out."""
    out = defaultdict(float)
    for ev in events(r):
        c = entry(r, ev["k"], 50)
        out[ev["kind"]] += ev["g"]["added_neurons"] * c["gain_new"] * c["fan_out_new"]
    out["total"] = out["first"] + out["regrowth"]
    return out


for lr in ("B4", "05"):
    tot, fi, rg, shv, shb = [], [], [], [], []
    for s in SEEDS:
        a, b = net_sums(R[(f"{lr} V3", s)]), net_sums(R[(f"{lr} bl", s)])
        tot.append(a["total"] / b["total"])
        fi.append(a["first"] / b["first"])
        rg.append(a["regrowth"] / b["regrowth"])
        shv.append(a["regrowth"] / a["total"])
        shb.append(b["regrowth"] / b["total"])
    print(f"{lr}: total {[round(x, 3) for x in tot]} first {[round(x, 3) for x in fi]} regrowth {[round(x, 3) for x in rg]}")
    print(f"    regrowth share of total: V3 {[round(x, 3) for x in shv]} baseline {[round(x, 3) for x in shb]}")

print("\n=== install drops, events 5-19 ===")
for arm in ("B4 V3", "B4 bl"):
    tr, evl, layers = [], [], []
    for s in SEEDS:
        r = R[(arm, s)]
        gs = r["growth"][5:20]
        tr.append(sum(g["loss_before_train"] - g["loss_installed_train"] for g in gs))
        evl.append(sum(g["loss_before_eval"] - g["loss_installed_eval"] for g in gs))
        layers.append("".join(str(g["layer_index"]) for g in gs))
    print(f"{arm}: train {[round(x, 4) for x in tr]} eval {[round(x, 3) for x in evl]} layers {layers}")

print("\n=== not-shown: baseline final train loss, S2B0 regrowth s* ===")
for lr in ("B4", "05"):
    print(f"{lr} baseline final train loss {[round(R[(f'{lr} bl', s)]['epochs'][-1]['train_loss'], 4) for s in SEEDS]}")
print(f"S2B0 regrowth s* median: V3 {med([x['amp'] for x in pool[('B4 V3', 'S2B0')]])} baseline {med([x['amp'] for x in pool[('B4 bl', 'S2B0')]])};"
      f" V3 s* counts {dict((a, sum(1 for x in pool[('B4 V3', 'S2B0')] if x['amp'] == a)) for a in sorted(set(x['amp'] for x in pool[('B4 V3', 'S2B0')])))};"
      f" baseline s* counts {dict((a, sum(1 for x in pool[('B4 bl', 'S2B0')] if x['amp'] == a)) for a in sorted(set(x['amp'] for x in pool[('B4 bl', 'S2B0')])))}")
