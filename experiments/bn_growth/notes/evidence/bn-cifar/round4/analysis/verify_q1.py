"""Independent verification of question 1 (score against realised drop), round-4 stage A.

Reads only the stage-A JSON files (and the round-2 files for the plan's
"What changed" cross-check). Writes nothing but its stdout.
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
from collections import defaultdict

import numpy as np

STAGE_A = "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/round4/stageA"
ROUND2 = "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/followup/results"
INDEX_MAP = "/private/tmp/claude-1188235592/s/874500987710/scratchpad/bn-cifar/r4/analysis/index_map.txt"

STAGE0 = (0, 4)
OTHERS = (1, 2, 3, 5, 6, 7)


def load(path: str) -> dict:
    with open(path) as handle:
        return json.load(handle)


def argmax_set(values: list[float]) -> set[int]:
    top = max(values)
    return {i for i, v in enumerate(values) if v == top}


def lead(values: list[float]) -> tuple[float, float, float]:
    """Return (numerator, denominator, ratio or sentinel)."""
    numerator = max(values[i] for i in STAGE0)
    denominator = max(values[i] for i in OTHERS)
    if denominator > 0:
        return numerator, denominator, numerator / denominator
    if numerator > 0:
        return numerator, denominator, math.inf
    return numerator, denominator, math.nan


def above_one(numerator: float, denominator: float) -> bool:
    return numerator > denominator


def rankdata(values: np.ndarray) -> np.ndarray:
    order = values.argsort(kind="mergesort")
    ranks = np.empty(len(values))
    ranks[order] = np.arange(len(values))
    # average ties
    for value in np.unique(values):
        mask = values == value
        if mask.sum() > 1:
            ranks[mask] = ranks[mask].mean()
    return ranks


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = rankdata(np.array(a)), rankdata(np.array(b))
    return float(np.corrcoef(ra, rb)[0, 1])


# --------------------------------------------------------------------------
# run list from the index map, check every file present
# --------------------------------------------------------------------------
names = []
with open(INDEX_MAP) as handle:
    for line in handle:
        index, rest = line.split(" ", 1)
        if 72 <= int(index) <= 143:
            names.append(rest.split(" | ")[0].strip())
print(f"index map 72-143: {len(names)} names")
missing = [n for n in names if not os.path.exists(os.path.join(STAGE_A, n + ".json"))]
extra = sorted(set(os.path.basename(p)[:-5] for p in glob.glob(STAGE_A + "/*.json")) - set(names))
print("missing:", missing, "extra:", extra)


def arm_of(name: str) -> str:
    if "_stop2" in name:
        return "A0 " + re.sub(r"_seed\d", "", name).replace("resnet18_", "").replace("_lsall_stop2", "")
    if any(tag in name for tag in ("fgf", "rgf")):
        return "A2"
    if "keepopt" in name or "prot" in name:
        return "A3"
    return "A1 " + re.sub(r"_seed\d", "", name).replace("resnet18_", "").replace("_forced_lsall_stop8", "")


def seed_of(name: str) -> int:
    return int(re.search(r"_seed(\d)", name).group(1))


rows = []
problems = []
runs = {}
for name in names:
    data = load(os.path.join(STAGE_A, name + ".json"))
    runs[name] = data
    if data["status"] != "stopped":
        problems.append(f"{name}: status {data['status']}")
    expected_events = 1 if "_stop2" in name else 4
    if len(data["growth"]) != expected_events:
        problems.append(f"{name}: {len(data['growth'])} growth events")
    config = data["config"]
    if config["seed"] != seed_of(name):
        problems.append(f"{name}: config seed {config['seed']}")
    for k, g in enumerate(data["growth"]):
        if g["epoch"] != 2 * (k + 1):
            problems.append(f"{name} e{k}: epoch {g['epoch']}")
        if "_forced" in name and g["layer_index"] != 0:
            problems.append(f"{name} e{k}: layer {g['layer_index']} not forced 0")
        if "_stop2" in name and g["layer_index"] != g["free_choice_index"]:
            problems.append(f"{name} e{k}: baseline chose {g['layer_index']} free {g['free_choice_index']}")
        ls = g["line_search_all"]
        if ls["mode"] != "eval":
            problems.append(f"{name} e{k}: line search mode {ls['mode']}")
        score = g["first_order_improvements"]
        drop_eval = [ls["loss_before_eval"] - v for v in ls["loss_best_eval"]]
        drop_train = [ls["loss_before_train"] - v for v in ls["loss_best_train_installed"]]
        drop_train_pass = [ls["loss_before_train"] - v for v in ls["loss_best_train"]]
        # own check: eval drop recomputed from curve minimum
        curve_min_drop = [ls["loss_before_eval"] - min(c) for c in ls["curves"]]
        rows.append(dict(
            name=name, arm=arm_of(name), seed=seed_of(name), event=k, variant=ls["variant"],
            optimizer=config["optimizer"], lr=config["adam_lr"] if config["optimizer"] != "sgd" else config["sgd_lr"],
            score=score, drop_eval=drop_eval, drop_train=drop_train, drop_train_pass=drop_train_pass,
            curve_min_drop=curve_min_drop, growth=g, ls=ls,
        ))
print("data problems:", problems or "none")
print(f"probe-events: {len(rows)}")

# --------------------------------------------------------------------------
# per-event quantities
# --------------------------------------------------------------------------
for r in rows:
    for key in ("score", "drop_eval", "drop_train", "drop_train_pass"):
        n, d, ratio = lead(r[key])
        r[key + "_lead"] = ratio
        r[key + "_num"], r[key + "_den"] = n, d
        r[key + "_above"] = above_one(n, d)
        r[key + "_best"] = argmax_set(r[key])
    # stage of the best layer
    for key in ("score", "drop_eval", "drop_train"):
        best = r[key + "_best"]
        stages = {i in STAGE0 for i in best}
        r[key + "_mixed"] = len(stages) > 1
        r[key + "_stage0"] = all(i in STAGE0 for i in best)
    for mode in ("eval", "train"):
        r[f"layer_agree_{mode}"] = bool(r["score_best"] & r[f"drop_{mode}_best"])
        # event 0: treat 0 and 4 as one candidate regardless of float noise
        def merge(s: set[int]) -> set[int]:
            return {0 if i == 4 else i for i in s} if r["event"] == 0 else s
        r[f"layer_agree_{mode}_merged04"] = bool(merge(r["score_best"]) & merge(r[f"drop_{mode}_best"]))
        r[f"stage_agree_{mode}"] = r["score_stage0"] == r[f"drop_{mode}_stage0"]
        r[f"spearman_{mode}"] = spearman(r["score"], r[f"drop_{mode}"])

print("\nEdge cases")
for key in ("score", "drop_eval", "drop_train"):
    nonpos_den = [(r["name"], r["event"]) for r in rows if r[key + "_den"] <= 0]
    neg_num = [(r["name"], r["event"]) for r in rows if r[key + "_num"] < 0]
    mixed = [(r["name"], r["event"]) for r in rows if r[key + "_mixed"]]
    print(f"  {key}: denominator <= 0 at {len(nonpos_den)}; numerator < 0 at {len(neg_num)}; best set mixing stages at {len(mixed)}")
    if neg_num:
        print("    negative numerators:", sorted(set(n for n, _ in neg_num)), "events", sorted(set(e for _, e in neg_num)))
neg_scores = [(r["name"], r["event"], i) for r in rows for i, v in enumerate(r["score"]) if v <= 0]
print("  non-positive scores:", len(neg_scores))
ties = defaultdict(int)
for r in rows:
    for key in ("score", "drop_eval", "drop_train"):
        if len(r[key + "_best"]) > 1:
            ties[(key, tuple(sorted(r[key + "_best"])), r["event"])] += 1
print("  exact ties in best sets:", dict(ties))
# event 0: are layers 0 and 4 equal?
e0 = [r for r in rows if r["event"] == 0]
for key in ("score", "drop_eval", "drop_train"):
    equal = sum(r[key][0] == r[key][4] for r in e0)
    maxrel = max(abs(r[key][0] - r[key][4]) / max(abs(r[key][0]), 1e-30) for r in e0)
    print(f"  event 0, {key}: layer 0 == layer 4 at {equal}/{len(e0)}; max rel diff {maxrel:.3g}")
# where 0/4 differ in score at event 0: which arms?
diff04 = sorted({r["arm"] + f" s{r['seed']}" for r in e0 if r["score"][0] != r["score"][4]})
print("  event-0 probes whose score of 0 and 4 differ:", len(diff04), diff04)

# drops recomputed from curve minimum vs loss_best_eval
maxdiff = max(abs(a - b) for r in rows for a, b in zip(r["drop_eval"], r["curve_min_drop"]))
print(f"  max |drop from loss_best_eval - drop from min(curve)| = {maxdiff:.3g}")
# best amplitude consistent with argmin curve
bad_amp = 0
for r in rows:
    ls = r["ls"]
    for i, c in enumerate(ls["curves"]):
        finite = [(v, a) for v, a in zip(c, ls["amplitudes"]) if math.isfinite(v)]
        if min(finite)[1] != ls["best_amplitude"][i]:
            bad_amp += 1
print("  best_amplitude != argmin(curve):", bad_amp)

# --------------------------------------------------------------------------
# Rule 1
# --------------------------------------------------------------------------
print("\nRULE 1: A1 Adam V3 probes, events 1-3")
for mode in ("eval", "train"):
    seeds_holding = 0
    for seed in range(3):
        name = f"resnet18_adam_V3_eval_seed{seed}_forced_lsall_stop8"
        sel = [r for r in rows if r["name"] == name and r["event"] in (1, 2, 3)]
        qualifying = [r for r in sel if r["score_lead"] > 1.5]
        below = [r for r in qualifying if r[f"drop_{mode}_num"] < r[f"drop_{mode}_den"]]
        holds = len(qualifying) > 0 and 2 * len(below) >= len(qualifying)
        seeds_holding += holds
        detail = " ".join(
            f"e{r['event']}:score {r['score_lead']:.3f} real {r[f'drop_{mode}_lead']:.3f} "
            f"(stage0 best L{sorted(i for i in STAGE0 if r[f'drop_{mode}'][i]==r[f'drop_{mode}_num'])} "
            f"other best L{[i for i in OTHERS if r[f'drop_{mode}'][i]==r[f'drop_{mode}_den']]}; "
            f"L0-only {r[f'drop_{mode}'][0]/r[f'drop_{mode}_den']:.3f})"
            for r in sel
        )
        print(f"  {mode} seed {seed}: qualifying {len(qualifying)}, below 1 {len(below)} -> {'holds' if holds else 'fails'}; {detail}")
    print(f"  {mode}: {seeds_holding}/3 seeds -> rule {'HOLDS' if seeds_holding >= 2 else 'FAILS'}")
# sensitivity: score lead of layer 0 alone over others, and realised lead layer 0 alone
for seed in range(3):
    name = f"resnet18_adam_V3_eval_seed{seed}_forced_lsall_stop8"
    for r in [r for r in rows if r["name"] == name and r["event"] in (1, 2, 3)]:
        print(f"    s{seed} e{r['event']} drops eval " + " ".join(f"{v:.4f}" for v in r["drop_eval"]))
        print(f"    s{seed} e{r['event']} drops train " + " ".join(f"{v:.4f}" for v in r["drop_train"]))
        print(f"    s{seed} e{r['event']} score " + " ".join(f"{v:.3e}" for v in r["score"]))

# --------------------------------------------------------------------------
# Rule 2
# --------------------------------------------------------------------------
print("\nRULE 2: A0 Adam reference, event 0")
for mode in ("eval", "train", "train_pass"):
    count = 0
    vals = []
    for seed in range(3):
        name = f"resnet18_adam_baseline_eval_seed{seed}_lsall_stop2"
        r = next(r for r in rows if r["name"] == name and r["event"] == 0)
        n, d = r[f"drop_{mode}_num"], r[f"drop_{mode}_den"]
        count += n > d
        best_other = [i for i in OTHERS if r[f"drop_{mode}"][i] == d]
        vals.append(f"s{seed} score {r['score_lead']:.3f} real {r[f'drop_{mode}_lead']:.3f} (num {n:.4f} L0 {r[f'drop_{mode}'][0]:.4f} L4 {r[f'drop_{mode}'][4]:.4f}, den {d:.4f} L{best_other})")
    print(f"  {mode}: above 1 in {count}/3 -> {'HOLDS' if count == 3 else 'FAILS'}; " + "; ".join(vals))
# under V3 install (A1 V3 probe event 0)
for mode in ("eval", "train"):
    vals = []
    for seed in range(3):
        r = next(r for r in rows if r["name"] == f"resnet18_adam_V3_eval_seed{seed}_forced_lsall_stop8" and r["event"] == 0)
        vals.append(f"{r[f'drop_{mode}_lead']:.3f}")
    print(f"  V3 install (A1 V3 event 0) {mode}: {'/'.join(vals)}")
# event-0 identity across Adam-reference probes of a seed
print("  event-0 identity across Adam-reference probes (lr 1e-3, no decay):")
for seed in range(3):
    group = [r for r in e0 if r["seed"] == seed and r["optimizer"] == "adam" and r["lr"] == 0.001]
    reference = group[0]
    score_same = all(r["score"] == reference["score"] for r in group)
    v3 = [r for r in group if r["variant"] == "V3"]
    base = [r for r in group if r["variant"] == "baseline"]
    fields = ("curves", "best_amplitude", "added_neurons", "loss_before_eval", "loss_before_train",
              "loss_best_eval", "loss_best_train", "loss_best_train_installed")
    v3_same = all(all(r["ls"][f] == v3[0]["ls"][f] for f in fields) for r in v3)
    b = base[0]["ls"]
    v = v3[0]["ls"]
    curve_rel = max(abs(x - y) / abs(y) for cb, cv in zip(b["curves"], v["curves"]) for x, y in zip(cb, cv))
    lbe = max(abs(x - y) for x, y in zip(b["loss_best_eval"], v["loss_best_eval"]))
    print(f"    seed {seed}: {len(group)} probes ({len(base)} baseline, {len(v3)} V3); scores identical {score_same}; "
          f"V3 copies identical in all ls fields {v3_same}; baseline vs V3: curves max rel {curve_rel:.2g}, "
          f"loss_best_eval max |d| {lbe:.2g}, best_amp same {b['best_amplitude']==v['best_amplitude']}, "
          f"loss_before same {b['loss_before_eval']==v['loss_before_eval'] and b['loss_before_train']==v['loss_before_train']}, "
          f"eval lead base {base[0]['drop_eval_lead']:.4f} V3 {v3[0]['drop_eval_lead']:.4f}; "
          f"stage0 train loss base {b['loss_best_train_installed'][0]:.4f} V3 {v['loss_best_train_installed'][0]:.4f} before {b['loss_before_train']:.4f}")
# other A0 settings with score lead > 1
print("  A0 settings, event 0 (score / eval / train):")
for arm in sorted({r["arm"] for r in rows if r["arm"].startswith("A0")}):
    sel = sorted([r for r in rows if r["arm"] == arm], key=lambda r: r["seed"])
    print(f"    {arm}: " + " | ".join(
        f"s{r['seed']} {r['score_lead']:.3f}/{r['drop_eval_lead']:.3f}/{r['drop_train_lead']:.3f}" for r in sel))
a0 = [r for r in rows if r["arm"].startswith("A0")]
score_first = [r for r in a0 if r["score_above"]]
print(f"  A0 probe-events with score lead > 1: {len(score_first)}; of them eval lead > 1: "
      f"{[(r['name'], round(r['drop_eval_lead'],3)) for r in score_first if r['drop_eval_above']]}")
print(f"  A0 probe-events with negative stage-0 train drop: {sum(r['drop_train_num'] < 0 for r in a0)}/21")

# --------------------------------------------------------------------------
# B6 disagreement
# --------------------------------------------------------------------------
print("\nB6: disagreement fractions")


def frac(sel: list[dict], key: str) -> str:
    bad = sum(not r[key] for r in sel)
    return f"{bad}/{len(sel)} ({100*bad/len(sel):.0f}%)"


def report(label: str, sel: list[dict]) -> None:
    print(f"  {label:40s} n={len(sel):3d} layer eval {frac(sel,'layer_agree_eval')}, train {frac(sel,'layer_agree_train')}; "
          f"stage eval {frac(sel,'stage_agree_eval')}, train {frac(sel,'stage_agree_train')}; "
          f"layer(0~4 at e0) eval {frac(sel,'layer_agree_eval_merged04')}, train {frac(sel,'layer_agree_train_merged04')}")


report("all stage-A probe-events", rows)
report("events 1-3 only", [r for r in rows if r["event"] > 0])
report("event 0 only", [r for r in rows if r["event"] == 0])
report("Adam lr 1e-3 (adam+adamw) events", [r for r in rows if r["optimizer"] in ("adam", "adamw") and r["lr"] == 0.001])
for arm in sorted({r["arm"] for r in rows}):
    report(arm, [r for r in rows if r["arm"] == arm])

# deduplication by content
print("  dedup:")


def signature(r: dict, mode: str) -> str:
    ls = r["ls"]
    loss_key = "loss_best_eval" if mode == "eval" else "loss_best_train_installed"
    return json.dumps([r["score"], ls["loss_before_" + mode], ls[loss_key]])


for mode in ("eval", "train"):
    unique = {}
    for r in rows:
        unique.setdefault(signature(r, mode), r)
    sel = list(unique.values())
    bad_layer = sum(not r[f"layer_agree_{mode}"] for r in sel)
    bad_stage = sum(not r[f"stage_agree_{mode}"] for r in sel)
    print(f"    {mode}: {len(sel)} unique decisions; layer disagree {bad_layer} ({100*bad_layer/len(sel):.0f}%), "
          f"stage disagree {bad_stage} ({100*bad_stage/len(sel):.0f}%)")
# dedup treating the A0 baseline event 0 as the same decision as the V3 variants' (score + seed + optimiser setting)
for mode in ("eval", "train"):
    unique = {}
    for r in rows:
        key = json.dumps(r["score"]) if r["event"] == 0 else signature(r, mode)
        unique.setdefault(key, []).append(r)
    print(f"    {mode}: {len(unique)} unique score vectors (event 0 merged across variants)")
# margin reading
for mode in ("eval", "train"):
    shortfall = []
    beyond5 = 0
    for r in rows:
        best = max(r[f"drop_{mode}"])
        chosen = max(r[f"drop_{mode}"][i] for i in r["score_best"])
        shortfall.append((best - chosen) / best if best > 0 else math.nan)
        if chosen < 0.95 * best:
            beyond5 += 1
    print(f"    {mode}: median shortfall {np.nanmedian(shortfall):.3f}; layer disagreement beyond 5%: {beyond5}/{len(rows)}")
    print(f"    {mode}: median Spearman(score, drop) {np.median([r[f'spearman_{mode}'] for r in rows]):+.3f}")

# --------------------------------------------------------------------------
# Sanity
# --------------------------------------------------------------------------
print("\nSANITY")
prot_events = []
max_eval = max_train = (0.0, None)
max_eval_np = max_train_np = (0.0, None)
curve_equal = amp_equal = before_equal = s0_equal = 0
for r in rows:
    g, ls = r["growth"], r["ls"]
    chosen = g["layer_index"]
    protected = bool(g.get("protection") and g["protection"].get("protected_channels", 0) > 0)
    if protected:
        prot_events.append((r["name"], r["event"]))
    de, dt = abs(ls["chosen_installed_minus_search_eval"]), abs(ls["chosen_installed_minus_search_train"])
    # recompute it independently
    re_e = g["loss_installed_eval"] - ls["loss_best_eval"][chosen]
    re_t = g["loss_installed_train"] - ls["loss_best_train_installed"][chosen]
    assert re_e == ls["chosen_installed_minus_search_eval"] and re_t == ls["chosen_installed_minus_search_train"]
    if de > max_eval[0]:
        max_eval = (de, (r["name"], r["event"]))
    if dt > max_train[0]:
        max_train = (dt, (r["name"], r["event"]))
    if not protected:
        if de > max_eval_np[0]:
            max_eval_np = (de, (r["name"], r["event"]))
        if dt > max_train_np[0]:
            max_train_np = (dt, (r["name"], r["event"]))
    curve_equal += g["line_search"] == ls["curves"][chosen] and g["amplitudes"] == ls["amplitudes"] and len(ls["amplitudes"]) == 20
    amp_equal += g["amplitude"] == ls["best_amplitude"][chosen]
    before_equal += g["loss_before_eval"] == ls["loss_before_eval"] and g["loss_before_train"] == ls["loss_before_train"]
    s0_equal += all(c[0] == ls["loss_before_eval"] for c in ls["curves"])
print(f"  protected events: {len(prot_events)}: {sorted(set((n.split('_eval_')[1][:5], e) for n, e in prot_events))}")
print(f"  max |inst-search| eval {max_eval[0]:.4g} at {max_eval[1]}; train {max_train[0]:.4g} at {max_train[1]}")
print(f"  without protected events: eval {max_eval_np[0]:.3g} at {max_eval_np[1]}; train {max_train_np[0]:.3g} at {max_train_np[1]}")
print(f"  line_search == curves[chosen] (20 amplitudes): {curve_equal}/{len(rows)}; s* == best_amplitude[chosen]: {amp_equal}/{len(rows)}")
print(f"  loss_before equal: {before_equal}/{len(rows)}; every curve's s=0 value == loss_before_eval: {s0_equal}/{len(rows)}")
for r in rows:
    g = r["growth"]
    if g.get("protection") and g["protection"].get("protected_channels", 0) > 0:
        ls = r["ls"]
        chosen = g["layer_index"]
        drop_e = ls["loss_before_eval"] - ls["loss_best_eval"][chosen]
        drop_t = ls["loss_before_train"] - ls["loss_best_train_installed"][chosen]
        print(f"    {r['name']} e{r['event']}: inst-search eval {ls['chosen_installed_minus_search_eval']:.4f} "
              f"({ls['chosen_installed_minus_search_eval']/drop_e:.2f} of search drop), train "
              f"{ls['chosen_installed_minus_search_train']:.4f} ({ls['chosen_installed_minus_search_train']/drop_t:.2f}); "
              f"protected {g['protection']['protected_channels']}")

# --------------------------------------------------------------------------
# "What changed": layer 0 vs layer 6 at V3's lock-in decisions
# --------------------------------------------------------------------------
print("\nWHAT CHANGED: V3's lock-in decisions")
for seed in range(3):
    free = load(os.path.join(ROUND2, f"resnet18_adam_V3_eval_seed{seed}.json"))
    replay = load(os.path.join(ROUND2, f"resnet18_adam_V3_eval_seed{seed}_replay-baseline.json"))
    k = next(i for i, (a, b) in enumerate(zip(free["growth"], replay["growth"])) if a["layer_index"] != b["layer_index"])
    fa, fb = free["growth"][k], replay["growth"][k]
    same_scores = fa["first_order_improvements"] == fb["first_order_improvements"]
    r2_score = fa["first_order_improvements"][0] / fa["first_order_improvements"][fb["layer_index"]]
    r2_eval = (fa["loss_before_eval"] - fa["loss_installed_eval"]) / (fb["loss_before_eval"] - fb["loss_installed_eval"])
    r2_train = (fa["loss_before_train"] - fa["loss_installed_train"]) / (fb["loss_before_train"] - fb["loss_installed_train"])
    r = next(r for r in rows if r["name"] == f"resnet18_adam_V3_eval_seed{seed}_forced_lsall_stop8" and r["event"] == k)
    j = fb["layer_index"]
    probe_same = r["score"] == fa["first_order_improvements"]
    print(f"  seed {seed}: decision at event {k}; free grows {fa['layer_index']}, replay grows {j}; scores identical {same_scores}; probe scores identical {probe_same}")
    print(f"    round 2 (installed, two runs): score 0/{j} {r2_score:.3f}, eval {r2_eval:.3f}, train {r2_train:.3f}")
    print(f"    probe 0 vs {j}: score {r['score'][0]/r['score'][j]:.3f}, eval {r['drop_eval'][0]/r['drop_eval'][j]:.3f}, train {r['drop_train'][0]/r['drop_train'][j]:.3f}")
    print(f"    probe all 8: score {r['score_lead']:.3f}, eval {r['drop_eval_lead']:.3f}, train {r['drop_train_lead']:.3f}; "
          f"best other eval L{[i for i in OTHERS if r['drop_eval'][i]==r['drop_eval_den']]}, train L{[i for i in OTHERS if r['drop_train'][i]==r['drop_train_den']]}; "
          f"best overall eval L{sorted(r['drop_eval_best'])}, train L{sorted(r['drop_train_best'])}")
print("  probe events 1-3, A1 Adam V3, layer 0 vs layer 6:")
for seed in range(3):
    for r in [r for r in rows if r["name"] == f"resnet18_adam_V3_eval_seed{seed}_forced_lsall_stop8" and r["event"] > 0]:
        print(f"    s{seed} e{r['event']}: score {r['score'][0]/r['score'][6]:.3f}, eval {r['drop_eval'][0]/r['drop_eval'][6]:.3f}, "
              f"train {r['drop_train'][0]/r['drop_train'][6]:.3f}; all 8: {r['score_lead']:.3f}/{r['drop_eval_lead']:.3f}/{r['drop_train_lead']:.3f}; "
              f"score best L{sorted(r['score_best'])}, drop best eval L{sorted(r['drop_eval_best'])} train L{sorted(r['drop_train_best'])}")
