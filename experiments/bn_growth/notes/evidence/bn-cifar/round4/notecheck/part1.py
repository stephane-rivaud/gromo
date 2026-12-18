"""Check lines 23-30, 429-465 and 472-539 of 2026-12-bn-growth-cifar.md against the round-4 JSON."""
from __future__ import annotations

import glob
import json
import os
from collections import Counter, defaultdict

import numpy as np

EV = "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar"
A_DIR, B_DIR = f"{EV}/round4/stageA", f"{EV}/round4/stageB"
R2, R3 = f"{EV}/followup/results", f"{EV}/round3/results"
STAGE0 = {0, 4}
NAMES = ["S0B0", "S1B0", "S2B0", "S3B0", "S0B1", "S1B1", "S2B1", "S3B1"]


def load(directory: str) -> dict[str, dict]:
    """Load every run JSON in a directory, keyed by run name."""
    return {os.path.basename(p)[:-5]: json.load(open(p)) for p in sorted(glob.glob(f"{directory}/*.json"))}


A, B = load(A_DIR), load(B_DIR)
print("files", len(A), len(B))


def section(title: str) -> None:
    print("\n=== " + title)


# ---------------------------------------------------------------- inventory
section("inventory")
for label, runs in (("A", A), ("B", B)):
    print(label, "status", Counter(r["status"] for r in runs.values()))
    print(label, "gpu", Counter(r["environment"]["gpu"] for r in runs.values()))
    print(label, "sha", Counter(r["environment"]["gromo_sha"][:8] for r in runs.values()))
    print(label, "scoring", Counter(r["config"]["scoring"] for r in runs.values()),
          "model", Counter(r["config"]["model"] for r in runs.values()),
          "seed", Counter(r["config"]["seed"] for r in runs.values()))
    print(label, "events", Counter(len(r["growth"]) for r in runs.values()),
          "rejected", sum(r.get("rejected_events", 0) for r in runs.values()))

# ---------------------------------------------------------------- memory
section("memory")
peaks = []
for name, r in {**A, **B}.items():
    g = max((x.get("peak_memory_gib") or 0) for x in r["growth"])
    e = max((x.get("peak_memory_gib") or 0) for x in r["epochs"])
    peaks.append((g, e, name))
peaks.sort(reverse=True)
for g, e, n in peaks[:4]:
    print(f"growth peak {g:.3f} epoch peak {e:.3f} {n}")
print("max epoch peak", max(p[1] for p in peaks))

# ---------------------------------------------------------------- installed vs search
section("installed minus search, unprotected events")
for label, runs in (("A", A), ("B", B)):
    me = mt = 0.0
    curve_eq = sstar_eq = n = 0
    for name, r in runs.items():
        for k, g in enumerate(r["growth"]):
            ls = g["line_search_all"]
            n += 1
            curve_eq += g["line_search"] == ls["curves"][g["layer_index"]]
            sstar_eq += g["amplitude"] == ls["best_amplitude"][g["layer_index"]]
            if "protection" in g and g["protection"].get("protected_channels", 0) > 0:
                continue
            me = max(me, abs(ls["chosen_installed_minus_search_eval"]))
            mt = max(mt, abs(ls["chosen_installed_minus_search_train"]))
    print(label, "events", n, "curve==", curve_eq, "s*==", sstar_eq, f"max eval {me:.3g} train {mt:.3g}")

# ---------------------------------------------------------------- ablation
section("final ablation")
shifts = []
for name, r in B.items():
    ab = r["final_ablation"]
    ref, chk, ft = ab["reference"], ab["check"], r["final_test"]
    shift = 100 * (ref["recalibrated_accuracy"] - ref["accuracy"])
    shifts.append(shift)
    print(name, "check==final", chk["loss"] == ft["loss"] and chk["accuracy"] == ft["accuracy"],
          "ref==final", ref["loss"] == ft["loss"] and ref["accuracy"] == ft["accuracy"], f"recal shift {shift:+.2f}")
print("recal shift range", min(shifts), max(shifts))


# ---------------------------------------------------------------- per-event quantities
def event_quantities(g: dict) -> dict:
    """Scores and realised drops of one growth event."""
    ls = g["line_search_all"]
    fo = np.array(g["first_order_improvements"], dtype=float)
    de = ls["loss_before_eval"] - np.array(ls["loss_best_eval"], dtype=float)
    tr = ls["loss_best_train_installed"]
    dt = ls["loss_before_train"] - np.array(tr, dtype=float)
    return {"fo": fo, "de": de, "dt": dt, "chosen": g["layer_index"]}


def best_set(values: np.ndarray) -> set[int]:
    """Indices that attain the maximum."""
    m = values.max()
    return {i for i, v in enumerate(values) if v == m}


def lead(values: np.ndarray, numerator: set[int] = STAGE0) -> float:
    """Best stage-0 value over the best value outside stage 0."""
    num = max(values[i] for i in numerator)
    den = max(values[i] for i in range(8) if i not in STAGE0)
    return num / den if den > 0 else (float("inf") if num > den else float("nan"))


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation with average ranks for ties."""
    def rank(v):
        order = np.argsort(v, kind="mergesort")
        ranks = np.empty(len(v))
        ranks[order] = np.arange(len(v))
        for value in np.unique(v):
            idx = np.where(v == value)[0]
            ranks[idx] = ranks[idx].mean()
        return ranks
    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def arm_of(name: str) -> str:
    """Strip the seed from a run name."""
    return name.replace("_seed0", "_seedX").replace("_seed1", "_seedX").replace("_seed2", "_seedX")


def agreement(runs: dict, label: str, events=None) -> None:
    """Layer-level agreement of score-best and drop-best, random expectation, Spearman."""
    tot = Counter()
    per_arm = defaultdict(Counter)
    sp = {"e": [], "t": []}
    sp_arm = defaultdict(lambda: {"e": [], "t": []})
    for name, r in runs.items():
        for k, g in enumerate(r["growth"]):
            if events is not None and k not in events:
                continue
            q = event_quantities(g)
            sb, eb, tb = best_set(q["fo"]), best_set(q["de"]), best_set(q["dt"])
            a = arm_of(name)
            for key, val in (("n", 1), ("agree_e", bool(sb & eb)), ("agree_t", bool(sb & tb)),
                             ("rand_e", len(eb) / 8), ("rand_t", len(tb) / 8), ("e_eq_t", bool(eb & tb))):
                tot[key] += val
                per_arm[a][key] += val
            se, st = spearman(q["fo"], q["de"]), spearman(q["fo"], q["dt"])
            sp["e"].append(se); sp["t"].append(st)
            sp_arm[a]["e"].append(se); sp_arm[a]["t"].append(st)
    n = tot["n"]
    print(f"{label}: n={n} agree eval {tot['agree_e']} ({tot['agree_e']/n:.1%}) train {tot['agree_t']} "
          f"({tot['agree_t']/n:.1%}); random eval {tot['rand_e']:.1f} train {tot['rand_t']:.1f}; "
          f"eval-best==train-best {tot['e_eq_t']}; median Spearman eval {np.nanmedian(sp['e']):+.3f} "
          f"train {np.nanmedian(sp['t']):+.3f}")
    for a in sorted(per_arm):
        c = per_arm[a]
        print(f"   {a:60s} n={c['n']:3d} agree e {c['agree_e']:3d} t {c['agree_t']:3d} "
              f"| Spearman e {np.nanmedian(sp_arm[a]['e']):+.2f} t {np.nanmedian(sp_arm[a]['t']):+.2f}")


section("agreement stage A")
agreement(A, "stage A")
section("agreement stage B")
agreement(B, "stage B")

# gain-1 arms only
section("gain-1 install arms")
g1A = {n: r for n, r in A.items() if "_gf1_" in n}
agreement(g1A, "stage A gf1 (all optimisers)")
g1B = {n: r for n, r in B.items() if "_gf1_" in n}
agreement(g1B, "stage B SGD gf1")
a0 = {n: r for n, r in A.items() if n.endswith("_stop2")}
agreement(a0, "A0 baseline event 0")

# ---------------------------------------------------------------- miss size stage B
section("miss size, stage B, layer-level disagreements")
for mode in ("de", "dt"):
    rel, absd = [], []
    for name, r in B.items():
        for g in r["growth"]:
            q = event_quantities(g)
            sb, db = best_set(q["fo"]), best_set(q[mode])
            if sb & db:
                continue
            best = q[mode].max()
            chosen_drop = max(q[mode][i] for i in sb)
            if best <= 0:
                continue
            rel.append((best - chosen_drop) / best)
            absd.append(best - chosen_drop)
    rel = np.array(rel)
    print(mode, "n", len(rel), f"median {np.median(rel):.3f} IQR {np.percentile(rel,25):.3f}-{np.percentile(rel,75):.3f}"
          f" abs median {np.median(absd):.4f}")
# stage A miss
for mode in ("de", "dt"):
    rel = []
    for name, r in A.items():
        for g in r["growth"]:
            q = event_quantities(g)
            sb, db = best_set(q["fo"]), best_set(q[mode])
            if sb & db:
                continue
            best = q[mode].max()
            if best <= 0:
                continue
            rel.append((best - max(q[mode][i] for i in sb)) / best)
    print("stage A", mode, "n", len(rel), f"median {np.median(rel):.3f}")

# ---------------------------------------------------------------- top-2 gap per run
section("top-2 eval gap per full run (median over events)")
for name, r in B.items():
    gaps = []
    for g in r["growth"]:
        d = np.sort(event_quantities(g)["de"])[::-1]
        gaps.append((d[0] - d[1]) / d[0] if d[0] > 0 else np.nan)
    print(f"{name:55s} {np.nanmedian(gaps):.3%}")

# ---------------------------------------------------------------- modal score layer
section("modal best-scored layer per full run")
for name, r in B.items():
    c = Counter()
    for g in r["growth"]:
        q = event_quantities(g)
        for i in best_set(q["fo"]):
            c[NAMES[i]] += 1 / len(best_set(q["fo"]))
    print(f"{name:55s}", {k: round(v, 1) for k, v in c.most_common(3)})

# ---------------------------------------------------------------- SGD gf1 stage-0
section("SGD gf1 full runs: stage-0 first by score / by eval drop")
for name, r in B.items():
    if "sgd" not in name:
        continue
    s_first = e_first_all = e_first_1 = 0
    for k, g in enumerate(r["growth"]):
        q = event_quantities(g)
        s_first += lead(q["fo"]) > 1
        e = lead(q["de"]) > 1
        e_first_all += e
        e_first_1 += e and k >= 1
    print(name, "score stage0 first", s_first, "eval-drop stage0 first e0-19", e_first_all, "e1-19", e_first_1)
    spans = []
    for g in r["growth"]:
        q = event_quantities(g)
        spans.append((q["fo"].max() / q["fo"].min(), q["de"].max() / q["de"].min()))
    print("   median score span", np.median([s[0] for s in spans]), "median eval-drop span", np.median([s[1] for s in spans]))

# ---------------------------------------------------------------- rule 1 and rule 2
section("rule 1: A1 Adam V3 events 1-3")
for s in range(3):
    r = A[f"resnet18_adam_V3_eval_seed{s}_forced_lsall_stop8"]
    for k in (1, 2, 3):
        q = event_quantities(r["growth"][k])
        print(f"s{s} e{k} score {lead(q['fo']):.3f} eval {lead(q['de']):.3f} train {lead(q['dt']):.3f} "
              f"L0-only eval {lead(q['de'], {0}):.3f} train {lead(q['dt'], {0}):.3f}")

section("rule 2: A0 Adam ref event 0, all A0 eval leads")
below = 0
for name, r in a0.items():
    q = event_quantities(r["growth"][0])
    le = lead(q["de"])
    below += le < 1
    if "adam_baseline_eval_seed" in name and "lr" not in name:
        print(name, f"score {lead(q['fo']):.3f} eval {le:.3f} stage-0 train drop {max(q['dt'][0], q['dt'][4]):+.4f}")
print("A0 eval lead < 1:", below, "of", len(a0))
for s in range(3):
    q = event_quantities(A[f"resnet18_adam_V3_eval_seed{s}_forced_lsall_stop8"]["growth"][0])
    print(f"V3 install s{s} train lead {lead(q['dt']):.3f}")

section("Adam gf1 (identity init at gain 1) stage-A leads, events 1-3")
for s in range(3):
    r = A[f"resnet18_adam_V3_eval_seed{s}_gf1_forced_lsall_stop8"]
    print(f"s{s}", " | ".join(
        f"e{k} S {lead(event_quantities(r['growth'][k])['fo']):.2f} E {lead(event_quantities(r['growth'][k])['de']):.2f}"
        f" T {lead(event_quantities(r['growth'][k])['dt']):.2f}" for k in (1, 2, 3)))
for opt in ("adamw", "sgd"):
    for s in range(3):
        nm = (f"resnet18_adamw_V3_eval_seed{s}_wd0.25_forced_lsall_stop8" if opt == "adamw"
              else f"resnet18_sgd_V3_eval_seed{s}_forced_lsall_stop8")
        r = A[nm]
        print(opt, "V3", f"s{s}", " | ".join(
            f"e{k} S {lead(event_quantities(r['growth'][k])['fo']):.2f} E {lead(event_quantities(r['growth'][k])['de']):.2f}"
            for k in (1, 2, 3)))

# ---------------------------------------------------------------- round-2 V3 sequences
section("round-2 Adam V3 free runs: layers at events 0-5")
for s in range(3):
    r = json.load(open(f"{R2}/resnet18_adam_V3_eval_seed{s}.json"))
    print(s, [g["layer_index"] for g in r["growth"][:6]])

# ---------------------------------------------------------------- line_search_all equality in round-4 twin pairs
section("line_search_all equality in round-4 twin pairs")
allr = {**A, **B}


def strip(ls: dict) -> dict:
    return {k: v for k, v in ls.items() if k != "seconds"}


pairs = []
for s in range(3):
    base = f"resnet18_adam_V3_eval_seed{s}"
    pairs += [
        (f"{base}_keepopt_prot0.05_forced_lsall_stop8", f"{base}_keepopt_forced_lsall_stop8", 2),
        (f"resnet18_sgd_V3_eval_seed{s}_prot0.05_forced_lsall_stop8", f"resnet18_sgd_V3_eval_seed{s}_forced_lsall_stop8", 2),
        (f"{base}_fgf1_forced_lsall_stop8", f"{base}_gf1_forced_lsall_stop8", 1),
        (f"{base}_rgf1_forced_lsall_stop8", f"{base}_forced_lsall_stop8", 1),
        (f"{base}_fgf1_replay-V3_lsall", f"{base}_fgf1_forced_lsall_stop8", 4),
        (f"{base}_rgf1_replay-V3_lsall", f"{base}_rgf1_forced_lsall_stop8", 4),
        (f"resnet18_sgd_V3_eval_seed{s}_gf1_replay-adam-V3_lsall", f"resnet18_sgd_V3_eval_seed{s}_gf1_forced_lsall_stop8", 4),
    ]
for a, b, n in pairs:
    eq = [strip(allr[a]["growth"][k]["line_search_all"]) == strip(allr[b]["growth"][k]["line_search_all"]) for k in range(n)]
    print(f"{a[:60]:60s} vs ... events 0-{n-1}: {eq}")
for s in range(3):
    print("round-2 V3 has line_search_all:", "line_search_all" in json.load(open(f"{R2}/resnet18_adam_V3_eval_seed{s}.json"))["growth"][0])

# ---------------------------------------------------------------- stage B score leads and 2x2 accuracy
section("stage B: score lead per event (events 1-19), first1 / rgf1")
for arm in ("fgf1", "rgf1"):
    for s in range(3):
        r = B[f"resnet18_adam_V3_eval_seed{s}_{arm}_replay-V3_lsall"]
        leads = [lead(event_quantities(g)["fo"]) for g in r["growth"]]
        above = [k for k in range(1, 20) if leads[k] > 1]
        print(arm, s, "events>1:", above, "max from e2 %.3f from e4 %.3f" % (max(leads[2:]), max(leads[4:])))

section("2x2 final accuracy")
acc = defaultdict(list)
for s in range(3):
    acc["first1"].append(100 * B[f"resnet18_adam_V3_eval_seed{s}_fgf1_replay-V3_lsall"]["final_test"]["accuracy"])
    acc["rgf1"].append(100 * B[f"resnet18_adam_V3_eval_seed{s}_rgf1_replay-V3_lsall"]["final_test"]["accuracy"])
    acc["gf1"].append(100 * json.load(open(f"{R3}/resnet18_adam_V3_eval_seed{s}_gf1_replay-V3.json"))["final_test"]["accuracy"])
    acc["V3"].append(100 * json.load(open(f"{R2}/resnet18_adam_V3_eval_seed{s}.json"))["final_test"]["accuracy"])
    acc["base"].append(100 * json.load(open(f"{R2}/resnet18_adam_baseline_eval_seed{s}_replay-V3.json"))["final_test"]["accuracy"])
acc = {k: np.array(v) for k, v in acc.items()}
for k, v in acc.items():
    print(k, np.round(v, 2), f"{v.mean():.2f} +- {v.std(ddof=1):.2f}")
for lbl, d in (("first1-gf1", acc["first1"] - acc["gf1"]), ("rgf1-gf1", acc["rgf1"] - acc["gf1"]),
               ("V3-gf1", acc["V3"] - acc["gf1"])):
    print(lbl, np.round(d, 2), f"{d.mean():.2f} +- {d.std(ddof=1):.2f}")

section("A3 protected - control at epoch 8 (test acc pt)")
for s in range(3):
    for p, c in ((f"resnet18_adam_V3_eval_seed{s}_keepopt_prot0.05_forced_lsall_stop8", f"resnet18_adam_V3_eval_seed{s}_keepopt_forced_lsall_stop8"),
                 (f"resnet18_sgd_V3_eval_seed{s}_prot0.05_forced_lsall_stop8", f"resnet18_sgd_V3_eval_seed{s}_forced_lsall_stop8")):
        ep = {e["epoch"]: e for e in A[p]["epochs"]}, {e["epoch"]: e for e in A[c]["epochs"]}
        print(p[:45], f"ep8 {100*(ep[0][8]['test_accuracy']-ep[1][8]['test_accuracy']):+.2f}",
              f"ep7 {100*(ep[0][7]['test_accuracy']-ep[1][7]['test_accuracy']):+.2f}",
              f"final_test {100*(A[p]['final_test']['accuracy']-A[c]['final_test']['accuracy']):+.2f}")

section("Spearman and top-1 train agreement by optimiser family, stage A")
fam = defaultdict(lambda: {"e": [], "t": [], "ae": 0, "at": 0, "n": 0})
for name, r in A.items():
    c = r["config"]
    lr = c["adam_lr"] if c["optimizer"] in ("adam", "adamw") else c["sgd_lr"]
    key = f"{c['optimizer']} lr{lr}"
    for g in r["growth"]:
        q = event_quantities(g)
        f = fam[key]
        f["e"].append(spearman(q["fo"], q["de"])); f["t"].append(spearman(q["fo"], q["dt"]))
        sb = best_set(q["fo"])
        f["ae"] += bool(sb & best_set(q["de"])); f["at"] += bool(sb & best_set(q["dt"])); f["n"] += 1
for k, f in sorted(fam.items()):
    print(f"{k:16s} n={f['n']:3d} Spearman e {np.nanmedian(f['e']):+.2f} t {np.nanmedian(f['t']):+.2f} "
          f"agree e {f['ae']} ({f['ae']/f['n']:.0%}) t {f['at']} ({f['at']/f['n']:.0%})")

section("A3 protected - control: test accuracy right after events 2 and 3")
for s in range(3):
    for p, c in ((f"resnet18_adam_V3_eval_seed{s}_keepopt_prot0.05_forced_lsall_stop8", f"resnet18_adam_V3_eval_seed{s}_keepopt_forced_lsall_stop8"),
                 (f"resnet18_sgd_V3_eval_seed{s}_prot0.05_forced_lsall_stop8", f"resnet18_sgd_V3_eval_seed{s}_forced_lsall_stop8")):
        gp, gc = A[p]["growth"], A[c]["growth"]
        print(p[:45], "after e2 %+.2f" % (100 * (gp[2]["test_accuracy_after"] - gc[2]["test_accuracy_after"])),
              "after e3 %+.2f" % (100 * (gp[3]["test_accuracy_after"] - gc[3]["test_accuracy_after"])),
              "final==after e3", A[p]["final_test"]["accuracy"] == gp[3]["test_accuracy_after"],
              "s* e3 prot/ctrl", gp[3]["amplitude"], gc[3]["amplitude"])
