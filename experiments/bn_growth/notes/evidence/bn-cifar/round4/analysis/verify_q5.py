"""Independent verification of question 5 (SGD and gain 1, B3), round 4.

Reads only the JSON files. Prints every number a verdict rests on.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import median

import numpy as np

EVIDENCE = Path("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar")
STAGE_B = EVIDENCE / "round4" / "stageB"
STAGE_A = EVIDENCE / "round4" / "stageA"
ROUND2 = EVIDENCE / "followup" / "results"
ROUND3 = EVIDENCE / "round3" / "results"
SEEDS = (0, 1, 2)
STAGE0 = (0, 4)
OTHERS = (1, 2, 3, 5, 6, 7)


def load(directory: Path, name: str) -> dict | None:
    path = directory / f"{name}.json"
    if not path.exists():
        print(f"MISSING: {path}")
        return None
    with path.open() as handle:
        return json.load(handle)


ARMS = {
    "sgd_gf1": lambda s: (STAGE_B, f"resnet18_sgd_V3_eval_seed{s}_gf1_replay-adam-V3_lsall"),
    "sgd_V3": lambda s: (ROUND3, f"resnet18_sgd_V3_eval_seed{s}_replay-adam-V3"),
    "sgd_base": lambda s: (ROUND3, f"resnet18_sgd_baseline_eval_seed{s}_replay-adam-V3"),
    "adam_gf1": lambda s: (ROUND3, f"resnet18_adam_V3_eval_seed{s}_gf1_replay-V3"),
    "adam_V3": lambda s: (ROUND2, f"resnet18_adam_V3_eval_seed{s}"),
    "adam_base": lambda s: (ROUND2, f"resnet18_adam_baseline_eval_seed{s}_replay-V3"),
}

runs: dict[str, dict[int, dict]] = {}
for arm, locate in ARMS.items():
    runs[arm] = {}
    for seed in SEEDS:
        directory, name = locate(seed)
        data = load(directory, name)
        if data is not None:
            runs[arm][seed] = data


def mean_sd(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    return float(array.mean()), float(array.std(ddof=1))


def fmt(values, digits=2):
    return " / ".join(f"{v:.{digits}f}" if v is not None and not (isinstance(v, float) and math.isnan(v)) else "nan" for v in values)


print("=" * 80)
print("0. Data quality")
for arm in ARMS:
    for seed in SEEDS:
        run = runs[arm].get(seed)
        if run is None:
            continue
        env = run.get("environment", {})
        growth = run["growth"]
        forced = [g.get("forced") for g in growth]
        layers = [g["layer_index"] for g in growth]
        rejected = sum(bool(g.get("rejected")) for g in growth)
        print(f"{arm:9s} s{seed} {run['run']:55s} status={run['status']} gpu={env.get('gpu')} sha={str(env.get('gromo_sha'))[:8]} "
              f"events={len(growth)} forced={sum(bool(f) for f in forced)} rejected={rejected} epochs={len(run['epochs'])}")
# sequence identity: every arm's layer sequence equals Adam V3's own layers
for seed in SEEDS:
    reference = [g["layer_index"] for g in runs["adam_V3"][seed]["growth"]]
    print(f"seed {seed} Adam V3 sequence: {reference}; stage-0 events {sum(l in STAGE0 for l in reference)}")
    for arm in ARMS:
        if arm == "adam_V3":
            continue
        layers = [g["layer_index"] for g in runs[arm][seed]["growth"]]
        print(f"   {arm:9s} equal={layers == reference}  forced_layers==ref: {runs[arm][seed].get('forced_layers') == reference}")
for seed in SEEDS:
    run = runs["sgd_gf1"][seed]
    check = run["final_ablation"]["check"]
    print(f"B3 s{seed} final_ablation check == final_test: {check['loss'] == run['final_test']['loss'] and check['accuracy'] == run['final_test']['accuracy']}"
          f" ({check} vs {run['final_test']})")

print("=" * 80)
print("1. Recovered fraction")
accuracy = {arm: [100 * runs[arm][s]["final_test"]["accuracy"] for s in SEEDS] for arm in ARMS}
for arm in ARMS:
    print(f"{arm:9s} final accuracy: {fmt(accuracy[arm])}")


def fraction_block(prefix: str, gf1: str, v3: str, base: str) -> list[float]:
    denominators = [b - v for b, v in zip(accuracy[base], accuracy[v3])]
    numerators = [g - v for g, v in zip(accuracy[gf1], accuracy[v3])]
    fractions = [n / d if d != 0 else float("nan") for n, d in zip(numerators, denominators)]
    gf1_minus_base = [g - b for g, b in zip(accuracy[gf1], accuracy[base])]
    line = [v + 0.75 * d for v, d in zip(accuracy[v3], denominators)]
    margin = [g - l for g, l in zip(accuracy[gf1], line)]
    print(f"{prefix}: D = base - V3 = {fmt(denominators)}  mean+-sd {mean_sd(denominators)[0]:.2f} +- {mean_sd(denominators)[1]:.2f}")
    print(f"{prefix}: gf1 - V3 = {fmt(numerators)}  mean+-sd {mean_sd(numerators)[0]:.2f} +- {mean_sd(numerators)[1]:.2f}")
    print(f"{prefix}: f = {fmt(fractions, 3)}  mean+-sd {mean_sd(fractions)[0]:.3f} +- {mean_sd(fractions)[1]:.3f}")
    print(f"{prefix}: gf1 - base = {fmt(gf1_minus_base)}  mean+-sd {mean_sd(gf1_minus_base)[0]:.3f} +- {mean_sd(gf1_minus_base)[1]:.4f}")
    print(f"{prefix}: f=0.75 line = {fmt(line, 3)}; gf1 above it by {fmt(margin, 3)}")
    # smallest integer-hundredth drop of gf1 that turns f below 0.75
    for seed, g, v, d in zip(SEEDS, accuracy[gf1], accuracy[v3], denominators):
        drop = 0
        while drop < 1000 and ((round(g * 100) - drop) / 100 - v) / d >= 0.75:
            drop += 1
        print(f"   seed {seed}: gf1 lower by {drop / 100:.2f} pt (one test image = 0.01 pt) would give f < 0.75")
    above = sum(f >= 0.75 for f in fractions)
    below = sum(f <= 0.25 for f in fractions)
    if above == 3:
        label = "generalises"
    elif below >= 2:
        label = "fails"
    else:
        label = "partial"
    print(f"{prefix}: f >= 0.75 in {above}/3, f <= 0.25 in {below}/3 -> {label}")
    return fractions


sgd_f = fraction_block("SGD", "sgd_gf1", "sgd_V3", "sgd_base")
adam_f = fraction_block("Adam", "adam_gf1", "adam_V3", "adam_base")
print("SGD gf1 - Adam gf1:", fmt([a - b for a, b in zip(accuracy["sgd_gf1"], accuracy["adam_gf1"])]))
print("SGD base - Adam base:", fmt([a - b for a, b in zip(accuracy["sgd_base"], accuracy["adam_base"])]))
print("SGD V3 - Adam V3:", fmt([a - b for a, b in zip(accuracy["sgd_V3"], accuracy["adam_V3"])]))
denominators = [b - v for b, v in zip(accuracy["sgd_base"], accuracy["sgd_V3"])]
for scale, label in ((0.20, "median within-arm SD"), (0.76, "max within-arm SD"), (0.95, "paired SD"), (0.20 * math.sqrt(2), "sqrt2 x median SD")):
    print(f"D / {scale:.3f} ({label}): {fmt([d / scale for d in denominators])};  shift in f from {scale:.3f} pt: {fmt([scale / d for d in denominators])}")

print("=" * 80)
print("Size and train loss")
for arm in ("sgd_gf1", "sgd_base", "sgd_V3"):
    print(f"{arm:9s} final_parameters {[runs[arm][s]['final_parameters'] for s in SEEDS]}  "
          f"final train loss {fmt([runs[arm][s]['epochs'][-1]['train_loss'] for s in SEEDS], 4)}")

print("=" * 80)
print("3. Fan-out growth in the first epoch")


def epoch_entry(run: dict, epoch: int, event: int) -> dict | None:
    for record in run["epochs"]:
        if record["epoch"] == epoch:
            for entry in record.get("channels", []) or []:
                if entry.get("event") == event:
                    return entry
            return None
    return None


def installs(run: dict) -> list[dict]:
    rows = []
    for k, growth in enumerate(run["growth"]):
        if growth.get("rejected") or "channel_range" not in growth:
            continue
        installed = growth.get("channels_installed")
        start = growth["channel_range"][0]
        epoch = growth["epoch"]
        plus1 = epoch_entry(run, epoch + 1, k)
        plus2 = epoch_entry(run, epoch + 2, k)
        final = epoch_entry(run, run["epochs"][-1]["epoch"], k)
        after = None
        if "channels_after_growth" in growth:
            after = next((e for e in growth["channels_after_growth"] if e.get("event") == k), None)
        rows.append(dict(
            event=k, layer=growth["layer_index"], first=start == 0, start=start,
            fan_install=installed["fan_out_new"], gain_install=installed["gain_new"],
            fan_after=None if after is None else after["fan_out_new"],
            after_equal=None if after is None else all(after.get(key) == installed.get(key) for key in installed),
            fan_plus1=None if plus1 is None else plus1["fan_out_new"],
            gain_plus1=None if plus1 is None else plus1["gain_new"],
            dead_install=installed.get("dead_fraction_new"),
            dead_plus1=None if plus1 is None else plus1.get("dead_fraction_new"),
            dead_plus2=None if plus2 is None else plus2.get("dead_fraction_new"),
            dead_final=None if final is None else final.get("dead_fraction_new"),
            floor=growth.get("gain_floor"),
            epoch=epoch,
        ))
    return rows


table = {arm: {s: installs(runs[arm][s]) for s in SEEDS} for arm in ARMS}
for arm in ("sgd_gf1", "adam_gf1", "sgd_V3", "sgd_base", "adam_base", "adam_V3"):
    for kind, wanted in (("regrowths", False), ("first installs", True)):
        rows = [r for s in SEEDS for r in table[arm][s] if r["first"] == wanted]
        missing = [r for r in rows if r["fan_plus1"] is None]
        good = [r for r in rows if r["fan_plus1"] is not None]
        ratios = [r["fan_plus1"] / r["fan_install"] for r in good]
        gains = [r["gain_plus1"] / r["gain_install"] for r in good]
        per_seed = [median([r["fan_plus1"] / r["fan_install"] for r in table[arm][s] if r["first"] == wanted and r["fan_plus1"] is not None]) for s in SEEDS]
        print(f"{arm:9s} {kind:14s} n={len(rows)} missing+1={len(missing)} fan@install med {median(r['fan_install'] for r in rows):.3g} "
              f"x1 med {median(ratios):.3g} ({min(ratios):.3g}-{max(ratios):.4g}) per seed {fmt(per_seed, 1)} "
              f"fan@+1 med {median(r['fan_plus1'] for r in good):.3g} gain x1 med {median(gains):.3f} gain@install med {median(r['gain_install'] for r in rows):.4g}")
        if kind == "regrowths":
            first_half = [r["fan_plus1"] / r["fan_install"] for r in good if r["event"] <= 9]
            second_half = [r["fan_plus1"] / r["fan_install"] for r in good if r["event"] >= 10]
            print(f"           regrowths events 1-9: n={len(first_half)} x1 med {median(first_half):.4g}; events 10-19: n={len(second_half)} x1 med {median(second_half):.4g}")
            for label, key in (("+1", "dead_plus1"), ("+2", "dead_plus2"), ("ep50", "dead_final")):
                values = [r[key] for r in rows]
                if any(v is None for v in values):
                    print(f"           dead {label}: some None ({sum(v is None for v in values)})")
                dead = sum(1 for v in values if v is not None and v >= 0.5)
                print(f"           dead (>= half channels, beta/|gamma| < -3) at {label}: {dead}/{len(rows)}")
# floors applied in gf1 arms
for arm in ("sgd_gf1", "adam_gf1"):
    raised_events = sum(1 for s in SEEDS for r in table[arm][s] if r["floor"] and r["floor"].get("raised", 0) > 0)
    total = sum(len(table[arm][s]) for s in SEEDS)
    unraised = [(s, r["event"], r["floor"]) for s in SEEDS for r in table[arm][s] if not (r["floor"] and r["floor"].get("raised", 0) > 0)]
    gains = [r["gain_install"] for s in SEEDS for r in table[arm][s]]
    print(f"{arm}: installs with raised channels {raised_events}/{total}; gain_new at install min {min(gains):.6f} max {max(gains):.6f}; unraised {unraised}")
    after_eq = [r["after_equal"] for s in SEEDS for r in table[arm][s]]
    print(f"{arm}: channels_after_growth present {sum(a is not None for a in after_eq)}, equal to channels_installed {sum(bool(a) for a in after_eq)}")

# gf1 / baseline fan-out at the same event (regrowths)
for gf1, base in (("sgd_gf1", "sgd_base"), ("adam_gf1", "adam_base")):
    at_install, at_plus1 = [], []
    for s in SEEDS:
        by_event = {r["event"]: r for r in table[base][s]}
        for r in table[gf1][s]:
            if r["first"]:
                continue
            other = by_event.get(r["event"])
            if other is None or other["first"]:
                print(f"  {gf1} s{s} e{r['event']}: baseline partner missing or first")
                continue
            at_install.append(r["fan_install"] / other["fan_install"])
            at_plus1.append(r["fan_plus1"] / other["fan_plus1"])
    print(f"{gf1}/{base} regrowth fan-out ratio: install med {median(at_install):.4f}; +1 epoch med {median(at_plus1):.4f} ({min(at_plus1):.3f}-{max(at_plus1):.3f}) n={len(at_plus1)}")

print("=" * 80)
print("4. Score lead")


def score_leads(run: dict) -> list[float]:
    leads = []
    for growth in run["growth"]:
        scores = growth["first_order_improvements"]
        top0 = max(scores[i] for i in STAGE0)
        top_other = max(scores[i] for i in OTHERS)
        leads.append(top0 / top_other if top_other > 0 else float("nan"))
    return leads


leads = {arm: {s: score_leads(runs[arm][s]) for s in SEEDS} for arm in ARMS}
for arm in ARMS:
    counts_all = [sum(l > 1 for l in leads[arm][s]) for s in SEEDS]
    counts_1_19 = [sum(l > 1 for l in leads[arm][s][1:]) for s in SEEDS]
    event0 = [leads[arm][s][0] for s in SEEDS]
    med = [median(leads[arm][s][1:]) for s in SEEDS]
    nonpos = sum(1 for s in SEEDS for g in runs[arm][s]["growth"] for v in g["first_order_improvements"] if v <= 0)
    print(f"{arm:9s} lead>1 events 0-19 {counts_all}  events 1-19 {counts_1_19}  event0 {fmt(event0, 3)}  median 1-19 {fmt(med, 3)}  max lead {max(max(leads[arm][s]) for s in SEEDS):.3f} nonpositive scores {nonpos}")
for seed in SEEDS:
    identical = [runs[a][seed]["growth"][0]["first_order_improvements"] == runs["sgd_gf1"][seed]["growth"][0]["first_order_improvements"] for a in ("sgd_V3", "sgd_base")]
    scores0 = runs["sgd_gf1"][seed]["growth"][0]["first_order_improvements"]
    print(f"seed {seed}: SGD event-0 scores identical gf1==V3, gf1==base: {identical}; layer0 {scores0[0]:.6g} layer4 {scores0[4]:.6g}")
for opt, v3, gf1 in (("SGD", "sgd_V3", "sgd_gf1"), ("Adam", "adam_V3", "adam_gf1")):
    ratios = {s: [leads[v3][s][k] / leads[gf1][s][k] for k in (1, 2, 3)] for s in SEEDS}
    print(f"{opt} V3/gf1 lead ratio events 1-3: " + "; ".join(f"s{s} {fmt(ratios[s], 2)}" for s in SEEDS)
          + f"  range {min(min(v) for v in ratios.values()):.2f}-{max(max(v) for v in ratios.values()):.2f}")
    print(f"{opt} V3 lead e1 {fmt([leads[v3][s][1] for s in SEEDS], 3)}; gf1 lead e1 {fmt([leads[gf1][s][1] for s in SEEDS], 3)}")

print("=" * 80)
print("Realised lead under B3 (line_search_all)")
for seed in SEEDS:
    run = runs["sgd_gf1"][seed]
    counts = {"eval": 0, "train": 0}
    disagree = {"eval": 0, "train": 0}
    undefined = {"eval": [], "train": []}
    negden = {"eval": [], "train": []}
    flatness, spread = [], []
    for k, growth in enumerate(run["growth"]):
        search = growth["line_search_all"]
        scores = growth["first_order_improvements"]
        score_top = int(np.argmax(scores))
        spread.append(max(scores) / min(scores))
        drops = {
            "eval": [search["loss_before_eval"] - v for v in search["loss_best_eval"]],
            "train": [search["loss_before_train"] - v for v in search["loss_best_train_installed"]],
        }
        flatness.append(max(drops["eval"]) / min(drops["eval"]) if min(drops["eval"]) > 0 else float("nan"))
        for mode in ("eval", "train"):
            d = drops[mode]
            top0 = max(d[i] for i in STAGE0)
            top_other = max(d[i] for i in OTHERS)
            if top_other > 0:
                lead = top0 / top_other
                if lead > 1:
                    counts[mode] += 1
            else:
                negden[mode].append((k, round(top0, 5), round(top_other, 5)))
                if top0 > 0:
                    counts[mode] += 1  # stage 0 is the only positive drop
                else:
                    undefined[mode].append(k)
            realised_top = int(np.argmax(d))
            if realised_top != score_top:
                disagree[mode] += 1
        # chosen layer's curve equals the main line search
        chosen = growth["layer_index"]
        if search["curves"][chosen] != growth["line_search"]:
            print(f"   s{seed} e{k}: chosen curve differs from the main line search")
    print(f"seed {seed}: realised lead > 1 eval {counts['eval']}/20 train {counts['train']}/20; "
          f"nonpositive denominators eval {negden['eval']} train {negden['train']}; undefined eval {undefined['eval']} train {undefined['train']}")
    print(f"         score top != realised top: eval {disagree['eval']}/20 train {disagree['train']}/20; "
          f"median eval drop max/min {np.nanmedian(flatness):.2f}; median score max/min {median(spread):.0f} (range {min(spread):.0f}-{max(spread):.0f})")

print("=" * 80)
print("Extra checks")
for seed in SEEDS:
    run = runs["sgd_gf1"][seed]
    same_installed = all(g["line_search_all"]["loss_best_train_installed"] == g["line_search_all"]["loss_best_train"] for g in run["growth"])
    eq_one = sum(1 for g in run["growth"] for mode in ("eval",)
                 if (lambda d: max(d[i] for i in STAGE0) == max(d[i] for i in OTHERS))(
                     [g["line_search_all"]["loss_before_eval"] - v for v in g["line_search_all"]["loss_best_eval"]]))
    search0 = run["growth"][0]["line_search_all"]
    d0 = [search0["loss_before_eval"] - v for v in search0["loss_best_eval"]]
    print(f"s{seed}: installed==train in all events {same_installed}; realised eval lead exactly 1 at {eq_one} events; "
          f"event-0 eval drops layer0 {d0[0]:.6g} layer4 {d0[4]:.6g} max other {max(d0[i] for i in OTHERS):.6g} -> lead {max(d0[0], d0[4]) / max(d0[i] for i in OTHERS):.3f}")
    # cross-harness: B3 vs round-3 SGD V3, before any install differs
    r3 = runs["sgd_V3"][seed]
    same_epochs = all(run["epochs"][j][key] == r3["epochs"][j][key] for j in (0, 1) for key in ("train_loss", "test_loss", "test_accuracy"))
    same_scores0 = run["growth"][0]["first_order_improvements"] == r3["growth"][0]["first_order_improvements"]
    same_amp0 = run["growth"][0]["amplitude"] == r3["growth"][0]["amplitude"]
    same_curve0 = run["growth"][0]["line_search"] == r3["growth"][0]["line_search"]
    print(f"   B3 vs round-3 SGD V3: epochs 1-2 equal {same_epochs}; event-0 scores equal {same_scores0}; s* equal {same_amp0}; line search equal {same_curve0}; "
          f"epoch-3 train loss {run['epochs'][2]['train_loss']:.6f} vs {r3['epochs'][2]['train_loss']:.6f}")
for opt, v3, base in (("SGD", "sgd_V3", "sgd_base"), ("Adam", "adam_V3", "adam_base")):
    print(f"{opt} V3/baseline lead ratio event 1: {fmt([leads[v3][s][1] / leads[base][s][1] for s in SEEDS], 2)}; gf1/baseline event 1: "
          f"{fmt([leads[opt.lower() + '_gf1'][s][1] / leads[base][s][1] for s in SEEDS], 2)}")
# per-seed realised-lead values and the score leads for B3
for seed in SEEDS:
    run = runs["sgd_gf1"][seed]
    values = []
    for g in run["growth"]:
        s = g["line_search_all"]
        d = [s["loss_before_eval"] - v for v in s["loss_best_eval"]]
        values.append(max(d[i] for i in STAGE0) / max(d[i] for i in OTHERS))
    print(f"s{seed} realised eval leads: " + " ".join(f"{v:.2f}" for v in values))
# fan-out ratio per optimiser normalised by own baseline level: fraction of baseline +1 fan-out reached

print("=" * 80)
print("Search residuals and gain shrink against weight decay")
for seed in SEEDS:
    g = runs["sgd_gf1"][seed]["growth"]
    ev = [abs(x["line_search_all"]["chosen_installed_minus_search_eval"]) for x in g]
    tr = [abs(x["line_search_all"]["chosen_installed_minus_search_train"]) for x in g]
    print(f"s{seed}: max |installed - search| eval {max(ev):.2e} train {max(tr):.2e}")
config = runs["sgd_gf1"][0]["config"]
print("SGD config:", {k: config.get(k) for k in ("learning_rate", "lr", "weight_decay", "momentum", "nesterov", "batch_size", "epochs")})
steps = math.ceil(50000 / 128)
for arm in ("sgd_gf1", "adam_gf1", "sgd_base"):
    for lo, hi in ((1, 9), (10, 19)):
        rows = [r for s in SEEDS for r in table[arm][s] if not r["first"] and lo <= r["event"] <= hi]
        observed = median(r["gain_plus1"] / r["gain_install"] for r in rows)
        # decay-only prediction for SGD with momentum 0.9: per-step shrink lr*wd/(1-0.9), lr of epoch e+1 (cosine)
        predicted = []
        for r in rows:
            epoch_index = r["epoch"]  # training epoch after growth at end of epoch r["epoch"] has 0-based index r["epoch"]
            lr = 0.05 * 0.5 * (1 + math.cos(math.pi * epoch_index / 50))
            predicted.append((1 - lr * 5e-4 / (1 - 0.9)) ** steps)
        print(f"{arm:9s} regrowths events {lo}-{hi}: observed gain x1 median {observed:.3f}; SGD decay-only prediction median {median(predicted):.3f}")

print("=" * 80)
print("Closeness of B3 realised eval leads to 1")
for seed in SEEDS:
    values = []
    for g in runs["sgd_gf1"][seed]["growth"]:
        s = g["line_search_all"]
        d = [s["loss_before_eval"] - v for v in s["loss_best_eval"]]
        values.append(max(d[i] for i in STAGE0) / max(d[i] for i in OTHERS))
    near = sum(abs(v - 1) <= 0.05 for v in values)
    above_105 = sum(v > 1.05 for v in values)
    print(f"s{seed}: within 1 +- 0.05 at {near}/20; above 1 {sum(v > 1 for v in values)}; above 1.05 {above_105}; range {min(values):.2f}-{max(values):.2f}")
