"""Check lines 618-673 of the round-4 note (sections 5, 6 and 'What round 4 changes').

Reads only the raw JSON files; writes nothing except stdout.
"""
import json
import os
import numpy as np

BASE = "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar"
A = f"{BASE}/round4/stageA"
B = f"{BASE}/round4/stageB"
R2 = f"{BASE}/followup/results"
R3 = f"{BASE}/round3/results"
STAGE0 = {0, 4}
NAMES = ["S0B0", "S1B0", "S2B0", "S3B0", "S0B1", "S1B1", "S2B1", "S3B1"]


def load(d, name):
    with open(os.path.join(d, name + ".json")) as f:
        return json.load(f)


def acc(run):
    return 100.0 * run["final_test"]["accuracy"]


def score_lead(g):
    fo = g["first_order_improvements"]
    s0 = max(fo[i] for i in STAGE0)
    oth = max(fo[i] for i in range(8) if i not in STAGE0)
    return s0 / oth


def sd(x):
    return float(np.std(x, ddof=1))


print("=" * 70)
print("SECTION 5: SGD gf1 recovery")
sgd_gf1 = [load(B, f"resnet18_sgd_V3_eval_seed{s}_gf1_replay-adam-V3_lsall") for s in range(3)]
sgd_v3 = [load(R3, f"resnet18_sgd_V3_eval_seed{s}_replay-adam-V3") for s in range(3)]
sgd_base = [load(R3, f"resnet18_sgd_baseline_eval_seed{s}_replay-adam-V3") for s in range(3)]
ad_gf1 = [load(R3, f"resnet18_adam_V3_eval_seed{s}_gf1_replay-V3") for s in range(3)]
ad_v3 = [load(R2, f"resnet18_adam_V3_eval_seed{s}") for s in range(3)]
ad_base = [load(R2, f"resnet18_adam_baseline_eval_seed{s}_replay-V3") for s in range(3)]

for lab, G, V, Bs in [("SGD", sgd_gf1, sgd_v3, sgd_base), ("Adam", ad_gf1, ad_v3, ad_base)]:
    g = np.array([acc(r) for r in G])
    v = np.array([acc(r) for r in V])
    b = np.array([acc(r) for r in Bs])
    D = b - v
    f = (g - v) / D
    gb = g - b
    print(lab, "gf1", g, "V3", v, "base", b)
    print(lab, "D", np.round(D, 3), "f", np.round(f, 4), "mean f %.3f sd %.3f" % (f.mean(), sd(f)))
    print(lab, "gf1-base", np.round(gb, 3), "mean %.3f sd %.4f" % (gb.mean(), sd(gb)))
    line = v + 0.75 * D
    print(lab, "f=0.75 line", np.round(line, 4), "margin", np.round(g - line, 4))
    if lab == "SGD":
        sgd_gb, sgd_D = gb, D
    else:
        ad_gb, ad_D = gb, D

# flip threshold seed 0 at 0.01 pt resolution
g0, v0, b0 = acc(sgd_gf1[0]), acc(sgd_v3[0]), acc(sgd_base[0])
for drop in [0.11, 0.12, 0.13]:
    print("seed0 gf1 -%.2f -> f = %.4f" % (drop, (g0 - drop - v0) / (b0 - v0)))

# Is the larger SGD spread in f due to smaller denominators?
f_sgd_with_adam_D = 1 + sgd_gb / ad_D
f_adam_with_sgd_D = 1 + ad_gb / sgd_D
print("SD of f: SGD %.3f, Adam %.3f" % (sd(1 + sgd_gb / sgd_D), sd(1 + ad_gb / ad_D)))
print("SGD gf1-base over Adam's D: f =", np.round(f_sgd_with_adam_D, 3), "SD %.3f" % sd(f_sgd_with_adam_D))
print("Adam gf1-base over SGD's D: f =", np.round(f_adam_with_sgd_D, 3), "SD %.3f" % sd(f_adam_with_sgd_D))
print("SD ratio gf1-base SGD/Adam %.1f; mean D Adam/SGD %.2f" % (sd(sgd_gb) / sd(ad_gb), ad_D.mean() / sgd_D.mean()))

# SGD score lead and free choice agreement across arms on the forced path
print("-" * 70)
print("SGD arms: score lead > 1 counts, and the would-be (free) choice by arm")
for s in range(3):
    arms = {"gf1": sgd_gf1[s], "V3": sgd_v3[s], "base": sgd_base[s]}
    leads = {k: [score_lead(g) for g in r["growth"]] for k, r in arms.items()}
    print(f"seed {s}: max lead", {k: round(max(v), 3) for k, v in leads.items()},
          "n>1", {k: sum(x > 1 for x in v) for k, v in leads.items()})
    fc = {k: [g["free_choice_index"] for g in r["growth"]] for k, r in arms.items()}
    agree_gf1_base = sum(a == b for a, b in zip(fc["gf1"], fc["base"]))
    agree_v3_base = sum(a == b for a, b in zip(fc["V3"], fc["base"]))
    agree_gf1_v3 = sum(a == b for a, b in zip(fc["gf1"], fc["V3"]))
    print(f"   free-choice agreement: gf1=base {agree_gf1_base}/20, V3=base {agree_v3_base}/20, gf1=V3 {agree_gf1_v3}/20")
    print("   gf1 ", [NAMES[i] for i in fc["gf1"]])
    print("   V3  ", [NAMES[i] for i in fc["V3"]])
    print("   base", [NAMES[i] for i in fc["base"]])

# round-3 free SGD runs: placement
print("round-3 free SGD V3 vs round-2 free SGD baseline layer sequences")
for s in range(3):
    fv = load(R3, f"resnet18_sgd_V3_eval_seed{s}")
    fb = load(R2, f"resnet18_sgd_baseline_eval_seed{s}")
    sv = [g["layer_index"] for g in fv["growth"]]
    sb = [g["layer_index"] for g in fb["growth"]]
    print(f"seed {s}: same layer at {sum(a == b for a, b in zip(sv, sb))}/20; stage0 V3 {sum(x in STAGE0 for x in sv)}, base {sum(x in STAGE0 for x in sb)}")

print("=" * 70)
print("SECTION 6: final ablation")
first1 = [load(B, f"resnet18_adam_V3_eval_seed{s}_fgf1_replay-V3_lsall") for s in range(3)]
rgf1 = [load(B, f"resnet18_adam_V3_eval_seed{s}_rgf1_replay-V3_lsall") for s in range(3)]


def grp(run, name):
    fa = run["final_ablation"]
    g = fa["groups"][name]
    if "same_as" in g:
        g = fa["groups"][g["same_as"]]
    ref = fa["reference"]
    raw = 100 * (ref["accuracy"] - g["accuracy"])
    rec = 100 * (ref["recalibrated_accuracy"] - g["recalibrated_accuracy"])
    return g["channels"], raw, rec


for lab, runs in [("first1", first1), ("rgf1", rgf1), ("SGD gf1", sgd_gf1)]:
    for gname in runs[0]["final_ablation"]["groups"]:
        vals = [grp(r, gname) for r in runs]
        print(f"{lab:8s} {gname:18s} ch {[v[0] for v in vals]} raw {[round(v[1], 4) for v in vals]} recal {[round(v[2], 4) for v in vals]}"
              f"  raw/recal {[round(v[1] / v[2], 2) if v[2] else None for v in vals]}")

# share of grown channels that are regrowths in first1
for s, r in enumerate(first1):
    ch_re = grp(r, "regrowths")[0]
    ch_fi = grp(r, "first_installs")[0]
    print(f"first1 seed {s}: regrowths {ch_re} of {ch_re + ch_fi} = {100 * ch_re / (ch_re + ch_fi):.1f}%")

# per-event single costs by order in block, and timing
print("-" * 70)
print("single-event recal cost by order in block (rgf1, SGD gf1), with event index")


def events_by_order(run):
    seq = run["forced_layers"]
    cnt = {}
    out = []
    for k, layer in enumerate(seq):
        cnt[layer] = cnt.get(layer, 0) + 1
        order = cnt[layer] - 1  # 0 = first install, 1 = first regrowth
        e = run["final_ablation"]["events"][k]
        ref = run["final_ablation"]["reference"]
        rec = 100 * (ref["recalibrated_accuracy"] - e["recalibrated_accuracy"])
        raw = 100 * (ref["accuracy"] - e["accuracy"])
        out.append((k, layer, order, raw, rec))
    return out


for lab, runs in [("rgf1", rgf1), ("SGD gf1", sgd_gf1), ("first1", first1)]:
    by = {1: [], 2: [], 3: [], 4: []}
    early4 = []
    late4 = []
    for r in runs:
        for k, layer, order, raw, rec in events_by_order(r):
            if order == 0:
                continue
            key = min(order, 4)
            by[key].append(rec)
            if order >= 4:
                (early4 if k <= 9 else late4).append(rec)
    print(lab, {k: (len(v), round(float(np.median(v)), 3)) for k, v in by.items()},
          "4th+ at events<=9: n=%d median %.3f max %.3f; events>=10: n=%d median %.3f" % (
              len(early4), np.median(early4) if early4 else np.nan, max(early4) if early4 else np.nan,
              len(late4), np.median(late4) if late4 else np.nan))

for lab, runs in [("rgf1", rgf1), ("SGD gf1", sgd_gf1)]:
    for s, r in enumerate(runs):
        rows = events_by_order(r)
        print(lab, "seed", s, " ".join(f"e{k}:{NAMES[l]}#{o}:{rec:+.2f}" for k, l, o, raw, rec in rows))

# first1 dead counts at epoch 50
print("-" * 70)
for s, r in enumerate(first1):
    last = r["epochs"][-1]["channels"]
    dead = [c["dead_fraction_new"] for c in last if c["start"] > 0]
    print(f"first1 seed {s}: regrowths {len(dead)}, dead(>=0.5) {sum(d >= 0.5 for d in dead)}, dead(>0.5) {sum(d > 0.5 for d in dead)}")

print("=" * 70)
print("WHAT ROUND 4 CHANGES")
# score lead of identity-init (V3) networks at events 1-3 under each optimiser (A1)
for name in ["resnet18_adam_V3_eval_seed{s}_forced_lsall_stop8", "resnet18_adamw_V3_eval_seed{s}_wd0.25_forced_lsall_stop8",
             "resnet18_sgd_V3_eval_seed{s}_forced_lsall_stop8", "resnet18_sgd_V3_eval_seed{s}_wd0_forced_lsall_stop8",
             "resnet18_adam_V3_eval_seed{s}_gf1_forced_lsall_stop8"]:
    vals = []
    for s in range(3):
        r = load(A, name.format(s=s))
        vals += [score_lead(r["growth"][k]) for k in (1, 2, 3)]
    print(f"{name.format(s='*'):55s} score lead e1-3: {min(vals):.3f}-{max(vals):.3f}")

# realised leads at Adam event 0
print("Adam event-0 realised eval lead (A0 reference):")
for s in range(3):
    r = load(A, f"resnet18_adam_baseline_eval_seed{s}_lsall_stop2")
    ls = r["growth"][0]["line_search_all"]
    d = [ls["loss_before_eval"] - x for x in ls["loss_best_eval"]]
    print(f"  seed {s}: score {score_lead(r['growth'][0]):.3f} eval {max(d[i] for i in STAGE0) / max(d[i] for i in range(8) if i not in STAGE0):.3f}")


# agreement of best-scored layer with best-drop layer, stage A and stage B
def agree_counts(runs):
    ne = nt = n = 0
    rand_e = rand_t = 0.0
    for r in runs:
        for g in r["growth"]:
            ls = g.get("line_search_all")
            if ls is None:
                continue
            fo = np.array(g["first_order_improvements"])
            de = ls["loss_before_eval"] - np.array(ls["loss_best_eval"])
            dt = ls["loss_before_train"] - np.array(ls["loss_best_train_installed"])
            S = set(np.flatnonzero(fo == fo.max()))
            E = set(np.flatnonzero(de == de.max()))
            T = set(np.flatnonzero(dt == dt.max()))
            ne += bool(S & E)
            nt += bool(S & T)
            rand_e += len(E) / 8
            rand_t += len(T) / 8
            n += 1
    return n, ne, nt, rand_e, rand_t


stA = [load(A, f[:-5]) for f in sorted(os.listdir(A)) if f.endswith(".json")]
stB = first1 + rgf1 + sgd_gf1
for lab, runs in [("stage A", stA), ("stage B", stB), ("stage B first1", first1), ("stage B rgf1", rgf1), ("stage B SGD gf1", sgd_gf1)]:
    n, ne, nt, re_, rt = agree_counts(runs)
    print(f"{lab:16s} n={n} agree eval {ne} ({100 * ne / n:.1f}%) train {nt} ({100 * nt / n:.1f}%) random {re_:.1f} / {rt:.1f}")

# eval-best vs train-best coincidence in stage B
co = n = 0
for r in stB:
    for g in r["growth"]:
        ls = g["line_search_all"]
        de = ls["loss_before_eval"] - np.array(ls["loss_best_eval"])
        dt = ls["loss_before_train"] - np.array(ls["loss_best_train_installed"])
        co += bool(set(np.flatnonzero(de == de.max())) & set(np.flatnonzero(dt == dt.max())))
        n += 1
print(f"stage B eval-best = train-best at {co}/{n}")

# Score spread vs drop spread per stage-B arm
for lab, runs in [("first1", first1), ("rgf1", rgf1), ("SGD gf1", sgd_gf1)]:
    for s, r in enumerate(runs):
        sp = []
        dp = []
        for g in r["growth"]:
            fo = np.array(g["first_order_improvements"])
            ls = g["line_search_all"]
            de = ls["loss_before_eval"] - np.array(ls["loss_best_eval"])
            sp.append(fo.max() / fo.min())
            if de.min() > 0:
                dp.append(de.max() / de.min())
        print(f"{lab} seed {s}: median score max/min {np.median(sp):.0f}, median eval-drop max/min {np.median(dp):.2f} (n={len(dp)})")

# B6 stage-level train reading in stage B (binary stage-0 verdict)
dis = n = 0
for r in stB:
    for g in r["growth"]:
        fo = g["first_order_improvements"]
        ls = g["line_search_all"]
        dt = [ls["loss_before_train"] - x for x in ls["loss_best_train_installed"]]
        s_first = max(fo[i] for i in STAGE0) > max(fo[i] for i in range(8) if i not in STAGE0)
        t_first = max(dt[i] for i in STAGE0) > max(dt[i] for i in range(8) if i not in STAGE0)
        dis += s_first != t_first
        n += 1
print(f"stage B binary stage-level train disagreement: {dis}/{n} = {100 * dis / n:.1f}%")

# Kill mechanism in Adam with the reset (first1): fan-out jump at the block's next growth, and when deaths appear
print("-" * 70)
print("first1 (Adam with reset): each regrowth's fan-out jump at the next same-block growth, s*, and dead fraction")
for s, r in enumerate(first1):
    seq = r["forced_layers"]
    growth = r["growth"]
    epochs = r["epochs"]
    rows = []
    for k in range(1, 20):
        layer = seq[k]
        if growth[k]["channel_range"][0] == 0:
            continue  # first install
        nxt = next((j for j in range(k + 1, 20) if seq[j] == layer), None)
        if nxt is None:
            continue
        ep_g = growth[nxt]["epoch"]  # growth at end of this epoch
        before = [c for c in epochs[ep_g - 1]["channels"] if c["event"] == k]
        after = [c for c in growth[nxt]["channels_after_growth"] if c["event"] == k]
        prev = [c for c in epochs[ep_g - 2]["channels"] if c["event"] == k] if ep_g - 2 >= 0 else []
        nxt_ep = [c for c in epochs[ep_g]["channels"] if c["event"] == k] if ep_g < len(epochs) else []
        if not (before and after):
            continue
        b, a = before[0], after[0]
        rows.append((k, nxt, growth[nxt]["amplitude"], a["fan_out_new"] / b["fan_out_new"], b["gain_new"],
                     b["dead_fraction_new"], nxt_ep[0]["dead_fraction_new"] if nxt_ep else None))
    dead_before = sum(1 for x in rows if x[5] >= 0.5)
    print(f" seed {s}: {len(rows)} regrowths followed by a same-block growth; dead already before it: {dead_before}")
    for x in rows[:6]:
        print("   e%d -> e%d s*=%.3g jump x%.2f gain %.4f dead before %.2f dead after %.2f" % x)
    jumps = [x[3] for x in rows]
    print(f"   jump median x{np.median(jumps):.2f}, range {min(jumps):.2f}-{max(jumps):.2f}; s* values {sorted(set(round(x[2], 3) for x in rows))}")

# when does each first1 regrowth die, relative to its install
print("first1: epochs from install to first dead record")
for s, r in enumerate(first1):
    lags = []
    for k in range(1, 20):
        g = r["growth"][k]
        if g["channel_range"][0] == 0:
            continue
        ep_inst = g["epoch"]
        lag = None
        for e in r["epochs"][ep_inst:]:
            c = [c for c in e["channels"] if c["event"] == k]
            if c and c[0]["dead_fraction_new"] >= 0.5:
                lag = e["epoch"] - ep_inst
                break
        lags.append(lag)
    print(f" seed {s}: lags {lags}")

print("=" * 70)
print("EXTRA: Adam-with-reset V3 (A1 probe): event-1 regrowth state by record")
for s in range(3):
    r = load(A, f"resnet18_adam_V3_eval_seed{s}_forced_lsall_stop8")
    rows = []
    for e in r["epochs"]:
        c = [c for c in e["channels"] if c["event"] == 1]
        if c:
            rows.append(f"ep{e['epoch']}: fan {c[0]['fan_out_new']:.4f} gain {c[0]['gain_new']:.4f} dead {c[0]['dead_fraction_new']:.2f}")
    g2 = r["growth"][2]
    ca = [c for c in g2["channels_after_growth"] if c["event"] == 1][0]
    print(f" seed {s}: s*(e2)={g2['amplitude']}; after e2 growth: fan {ca['fan_out_new']:.4f} dead {ca['dead_fraction_new']:.2f}")
    print("   " + " | ".join(rows))

print("Adam-with-reset V3 (round-2 free runs): regrowths dead (proxy median beta/median|gamma| < -3) one epoch after install")
for s in range(3):
    r = load(R2, f"resnet18_adam_V3_eval_seed{s}")
    n = dead1 = dead2 = 0
    for k, g in enumerate(r["growth"]):
        if g["channel_range"][0] == 0:
            continue
        ep = g["epoch"]
        def proxy(epi):
            if epi >= len(r["epochs"]):
                return None
            c = [c for c in r["epochs"][epi]["channels"] if c["event"] == k]
            if not c:
                return None
            c = c[0]
            return c["bias_new"] / abs(c["gain_new"]) < -3 if c["gain_new"] else None
        p1 = proxy(ep)      # record one epoch after install
        p2 = proxy(ep + 1)  # record two epochs after install (just before next growth)
        n += 1
        dead1 += bool(p1)
        dead2 += bool(p2)
    print(f" seed {s}: regrowths {n}, dead 1 epoch after install {dead1}, 2 epochs after {dead2}")

# stage A eval-best vs train-best coincidence
co = n = 0
for r in stA:
    for g in r["growth"]:
        ls = g["line_search_all"]
        de = ls["loss_before_eval"] - np.array(ls["loss_best_eval"])
        dt = ls["loss_before_train"] - np.array(ls["loss_best_train_installed"])
        co += bool(set(np.flatnonzero(de == de.max())) & set(np.flatnonzero(dt == dt.max())))
        n += 1
print(f"stage A eval-best = train-best at {co}/{n} = {100 * co / n:.1f}%")

# gain-1 arms agreement pooled
g1 = [r for r in stA if "gf1" in r["run"] and "fgf" not in r["run"]]
n, ne, nt, re_, rt = agree_counts(g1)
print(f"A1 gf1 arms (n={n}): agree eval {ne} ({100*ne/n:.0f}%) train {nt} ({100*nt/n:.0f}%)")
a0 = [r for r in stA if "baseline" in r["run"]]
n, ne, nt, re_, rt = agree_counts(a0)
print(f"A0 baseline probes (n={n}): agree eval {ne} train {nt}")
