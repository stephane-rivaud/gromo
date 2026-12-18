"""Round 4, question 1: TINY's first-order score against the realised loss drop, stage A.

Reads the 72 stage-A probe JSONs (round4/stageA) and, for the comparison with the
plan's "What changed" numbers, the round-2 V3 runs and their replay-baseline twins
(followup/results). Writes nothing but stdout; run as

    .venv/bin/python q1.py > q1.txt

Definitions (layer order 0 S0B0, 1 S1B0, 2 S2B0, 3 S3B0, 4 S0B1, 5 S1B1, 6 S2B1, 7 S3B1):

- score F[i] = growth[k].first_order_improvements[i].
- eval drop  d_e[i] = line_search_all.loss_before_eval  - line_search_all.loss_best_eval[i].
- train drop d_t[i] = line_search_all.loss_before_train - line_search_all.loss_best_train_installed[i]
  (both at layer i's own best amplitude, which the search picks in eval mode, the
  probes' scoring mode).
- lead of a vector v: num = max(v[0], v[4]) (stage 0), den = max over the six other
  layers; lead = num / den.
  Convention when den <= 0 (only possible for drops; reported, never silently
  dropped): the ratio is not formed. "lead above 1" is read as num > den and
  "lead below 1" as num < den, which for den > 0 is exactly ratio > 1 / ratio < 1.
  The printed value is "+inf" when num > 0 >= den, "n/a(<=0)" when num <= 0 and
  den <= 0; the difference num - den is printed beside every lead.
- best layer set: every layer whose value equals the maximum exactly (so layers 0
  and 4 tie when their values are bit-equal, as at event 0). Layer-level agreement:
  the best-score set and the best-drop set intersect. Stage-level agreement: the
  best layer is in stage 0 under both or under neither (a set that straddles
  stages would be flagged; none does).
"""

from __future__ import annotations

import glob
import json
import math
import os
from collections import defaultdict
from typing import Any

import numpy as np

STAGE_A = (
    "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/"
    "evidence/bn-cifar/round4/stageA"
)
ROUND2 = (
    "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/"
    "evidence/bn-cifar/followup/results"
)
STAGE0 = (0, 4)
OTHERS = (1, 2, 3, 5, 6, 7)
LAYER_SHORT = ["S0B0", "S1B0", "S2B0", "S3B0", "S0B1", "S1B1", "S2B1", "S3B1"]


# ---------------------------------------------------------------------------
# Run classification
# ---------------------------------------------------------------------------


def classify(name: str) -> tuple[str, str, int]:
    """Return (stage, arm label, seed) of a stage-A run name.

    Parameters
    ----------
    name : str
        run name (file name without ``.json``)

    Returns
    -------
    tuple[str, str, int]
        stage ("A0".."A3"), arm label, seed
    """
    seed = int(name.split("_seed")[1][0])
    optimiser = name.split("_")[1]  # adam, adamw, sgd
    if name.endswith("_stop2"):
        setting = optimiser
        if optimiser == "adam" and "_lr0.0001" in name:
            setting = "adam lr1e-4"
        elif optimiser == "adamw":
            setting = "adamw wd0.25"
        elif optimiser == "sgd":
            lr = "lr0.005" if "_lr0.005" in name else "lr0.05"
            wd = "wd0" if "_wd0_" in name else "wd5e-4"
            setting = f"sgd {lr} {wd}"
        if setting == "adam":
            setting = "adam lr1e-3 (ref)"
        if setting == "sgd lr0.05 wd5e-4":
            setting = "sgd lr0.05 wd5e-4 (ref)"
        return "A0", f"A0 {setting}", seed
    if "_prot" in name:
        return "A3", ("A3 adam keep prot0.05" if optimiser == "adam" else "A3 sgd prot0.05"), seed
    if "_keepopt" in name:
        return "A3", "A3 adam keep control", seed
    for floor in ("fgf0.2", "fgf0.3", "fgf0.5", "fgf0.7", "fgf1", "rgf1"):
        if f"_{floor}_" in name:
            return "A2", f"A2 {floor}", seed
    setting = {"adam": "adam", "adamw": "adamw wd0.25", "sgd": "sgd"}[optimiser]
    if optimiser == "sgd" and "_wd0_" in name:
        setting = "sgd wd0"
    floor = "gf1" if "_gf1_" in name else "V3"
    return "A1", f"A1 {setting} {floor}", seed


# ---------------------------------------------------------------------------
# Per-event quantities
# ---------------------------------------------------------------------------


def lead(values: list[float]) -> dict[str, Any]:
    """Stage-0 lead of a per-layer vector, with the convention for den <= 0.

    Parameters
    ----------
    values : list[float]
        one value per layer, larger is better

    Returns
    -------
    dict[str, Any]
        num, den, diff = num - den, ratio (float or None), text, above (num > den),
        below (num < den)
    """
    numerator = max(values[i] for i in STAGE0)
    denominator = max(values[i] for i in OTHERS)
    if denominator > 0:
        ratio = numerator / denominator
        text = f"{ratio:.3f}"
    else:
        ratio = None
        text = "+inf" if numerator > 0 else "n/a(<=0)"
    return dict(
        num=numerator, den=denominator, diff=numerator - denominator, ratio=ratio, text=text,
        above=numerator > denominator, below=numerator < denominator,
        den_nonpositive=denominator <= 0,
    )


def best_set(values: list[float]) -> set[int]:
    """Layers whose value equals the maximum exactly."""
    top = max(values)
    return {i for i, v in enumerate(values) if v == top}


def in_stage0(layers: set[int]) -> bool | None:
    """True if every layer of the set is in stage 0, False if none is, None if mixed."""
    flags = {i in STAGE0 for i in layers}
    return flags.pop() if len(flags) == 1 else None


def ranks_average(values: list[float]) -> np.ndarray:
    """Descending ranks (1 = best) with ties averaged."""
    array = np.asarray(values, dtype=float)
    order = np.argsort(-array, kind="mergesort")
    ranks = np.empty(len(array))
    position = 0
    while position < len(array):
        end = position
        while end + 1 < len(array) and array[order[end + 1]] == array[order[position]]:
            end += 1
        ranks[order[position:end + 1]] = (position + end) / 2 + 1
        position = end + 1
    return ranks


def spearman(a: list[float], b: list[float]) -> float:
    """Spearman rank correlation with average ranks for ties."""
    ra, rb = ranks_average(a), ranks_average(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / math.sqrt((ra * ra).sum() * (rb * rb).sum()))


def analyse_event(growth: dict[str, Any]) -> dict[str, Any]:
    """All question-1 quantities of one growth event."""
    search = growth["line_search_all"]
    scores = [float(x) for x in growth["first_order_improvements"]]
    drops = {
        "eval": [search["loss_before_eval"] - x for x in search["loss_best_eval"]],
        "train": [search["loss_before_train"] - x for x in search["loss_best_train_installed"]],
    }
    score_best = best_set(scores)
    out: dict[str, Any] = dict(
        scores=scores, drops=drops, score_lead=lead(scores), score_best=score_best,
        score_stage0=in_stage0(score_best), chosen=growth["layer_index"],
        free_choice=growth["free_choice_index"], forced=growth["forced"],
    )
    for mode in ("eval", "train"):
        drop_best = best_set(drops[mode])
        out[f"lead_{mode}"] = lead(drops[mode])
        out[f"best_{mode}"] = drop_best
        out[f"stage0_{mode}"] = in_stage0(drop_best)
        out[f"agree_layer_{mode}"] = bool(score_best & drop_best)
        out[f"agree_stage_{mode}"] = out["score_stage0"] == out[f"stage0_{mode}"]
        # how much drop the score-best layer gives up against the best layer
        best_drop = max(drops[mode])
        shortfall = best_drop - max(drops[mode][i] for i in score_best)
        out[f"shortfall_{mode}"] = shortfall
        out[f"shortfall_rel_{mode}"] = shortfall / best_drop if best_drop > 0 else None
        # rank (1 = best) of the score-best layer in the drop order, ties averaged
        drop_ranks = ranks_average(drops[mode])
        out[f"rank_of_score_best_{mode}"] = min(drop_ranks[i] for i in score_best)
        out[f"spearman_{mode}"] = spearman(scores, drops[mode])
    return out


def fmt_set(layers: set[int]) -> str:
    return "/".join(str(i) for i in sorted(layers))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Run every part of question 1 and print the results."""
    runs: dict[str, dict[str, Any]] = {}
    for path in sorted(glob.glob(os.path.join(STAGE_A, "*.json"))):
        with open(path) as handle:
            runs[os.path.basename(path)[:-5]] = json.load(handle)
    print(f"stage-A files: {len(runs)}")
    statuses = defaultdict(int)
    for run in runs.values():
        statuses[run["status"]] += 1
    print(f"statuses: {dict(statuses)}")

    events: list[dict[str, Any]] = []
    sanity_problems: list[str] = []
    for name, run in runs.items():
        stage, arm, seed = classify(name)
        expected = 1 if name.endswith("_stop2") else 4
        if len(run["growth"]) != expected:
            sanity_problems.append(f"{name}: {len(run['growth'])} events, expected {expected}")
        for k, growth in enumerate(run["growth"]):
            if growth.get("rejected"):
                sanity_problems.append(f"{name} event {k}: rejected")
            search = growth["line_search_all"]
            if search["mode"] != "eval":
                sanity_problems.append(f"{name} event {k}: search mode {search['mode']}")
            for mode in ("eval", "train"):
                if search[f"loss_before_{mode}"] != growth[f"loss_before_{mode}"]:
                    sanity_problems.append(f"{name} event {k}: loss_before_{mode} differs from the growth record")
            for i, curve in enumerate(search["curves"]):
                if curve[0] != search["loss_before_eval"]:
                    sanity_problems.append(f"{name} event {k} layer {i}: curve at s=0 != loss_before_eval")
            record = analyse_event(growth)
            record.update(run=name, stage=stage, arm=arm, seed=seed, event=k, growth=growth)
            events.append(record)
    print(f"events: {len(events)}")
    print("structural problems:", sanity_problems if sanity_problems else "none")
    straddle = [e for e in events if e["score_stage0"] is None or e["stage0_eval"] is None or e["stage0_train"] is None]
    print(f"best sets straddling stages: {len(straddle)}")
    other_ties = []
    for e in events:
        for label, s in (("score", e["score_best"]), ("eval", e["best_eval"]), ("train", e["best_train"])):
            if len(s) > 1 and s != {0, 4}:
                other_ties.append((e["run"], e["event"], label, s))
    print(f"ties other than layers 0/4: {other_ties if other_ties else 'none'}")
    ties04 = defaultdict(int)
    for e in events:
        for label, s in (("score", e["score_best"]), ("eval", e["best_eval"]), ("train", e["best_train"])):
            if s == {0, 4}:
                ties04[(label, e["event"])] += 1
    print(f"0/4 ties in the best set, by (quantity, event): {dict(ties04)}")
    neg_scores = [(e["run"], e["event"]) for e in events if min(e["scores"]) < 0]
    print(f"events with a negative first-order score: {len(neg_scores)}")
    for mode in ("eval", "train"):
        nonpos = [(e["run"], e["event"], e[f"lead_{mode}"]["text"]) for e in events if e[f"lead_{mode}"]["den_nonpositive"]]
        print(f"{mode}: events whose realised-lead denominator (best non-stage-0 drop) is <= 0: {len(nonpos)} {nonpos}")
        negnum = [(e["run"], e["event"]) for e in events if e[f"lead_{mode}"]["num"] < 0]
        print(f"{mode}: events whose realised-lead numerator (best stage-0 drop) is < 0: {len(negnum)}")
    print(f"score-lead denominators <= 0: {sum(e['score_lead']['den_nonpositive'] for e in events)}")

    # -----------------------------------------------------------------------
    # Per probe and event table
    # -----------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("PER PROBE AND EVENT")
    print("columns: arm | seed | event | chosen(free) | score lead | eval lead | train lead | "
          "best score / best eval / best train layer(s) | layer agree e/t | stage agree e/t | "
          "rank of score-best in drop order e/t | spearman e/t")
    order = sorted(events, key=lambda e: (e["stage"], e["arm"], e["seed"], e["event"]))
    for e in order:
        print(
            f"{e['arm']:<26} s{e['seed']} e{e['event']} | {e['chosen']}({e['free_choice']}) | "
            f"{e['score_lead']['text']:>7} | {e['lead_eval']['text']:>8} | {e['lead_train']['text']:>8} | "
            f"{fmt_set(e['score_best']):>3} / {fmt_set(e['best_eval']):>3} / {fmt_set(e['best_train']):>3} | "
            f"{'Y' if e['agree_layer_eval'] else 'N'}{'Y' if e['agree_layer_train'] else 'N'} | "
            f"{'Y' if e['agree_stage_eval'] else 'N'}{'Y' if e['agree_stage_train'] else 'N'} | "
            f"{e['rank_of_score_best_eval']:.1f}/{e['rank_of_score_best_train']:.1f} | "
            f"{e['spearman_eval']:+.2f}/{e['spearman_train']:+.2f}"
        )

    # -----------------------------------------------------------------------
    # Rule 1: lock-in is a selection artefact (A1 Adam V3, events 1-3)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("RULE: 'The lock-in is a selection artefact' -- A1 Adam V3 probes, events 1-3")
    print("holds if, in >= 2 of 3 seeds, the realised lead is below 1 at half or more of the events "
          "with score lead > 1.5")
    by_key = {(e["run"], e["event"]): e for e in events}
    for mode in ("eval", "train"):
        seeds_holding = 0
        for seed in range(3):
            run = f"resnet18_adam_V3_eval_seed{seed}_forced_lsall_stop8"
            qualifying, below = [], []
            for k in (1, 2, 3):
                e = by_key[(run, k)]
                sl = e["score_lead"]
                if sl["above"] and sl["ratio"] is not None and sl["ratio"] > 1.5:
                    qualifying.append(k)
                    if e[f"lead_{mode}"]["below"]:
                        below.append(k)
                print(
                    f"  {mode} seed {seed} event {k}: score lead {sl['text']}, realised {mode} lead "
                    f"{e[f'lead_{mode}']['text']} (stage0 drop {e[f'lead_{mode}']['num']:.5f}, best other "
                    f"{e[f'lead_{mode}']['den']:.5f} at layer {max(OTHERS, key=lambda i: e['drops'][mode][i])})"
                )
            holds = bool(qualifying) and 2 * len(below) >= len(qualifying)
            seeds_holding += holds
            print(f"  {mode} seed {seed}: qualifying events {qualifying}, realised lead < 1 at {below} -> "
                  f"{'holds' if holds else 'does not hold'}")
        print(f"  {mode}: seeds where it holds = {seeds_holding} of 3 -> rule "
              f"{'HOLDS' if seeds_holding >= 2 else 'DOES NOT HOLD'}")

    # -----------------------------------------------------------------------
    # Rule 2: Adam's first-growth lead is real (A0 Adam reference, event 0)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("RULE: 'Adam's first-growth lead is real' -- A0 Adam reference, event 0 "
          "(holds if realised lead > 1 in 3 of 3 seeds)")
    for mode in ("eval", "train"):
        count = 0
        for seed in range(3):
            run = f"resnet18_adam_baseline_eval_seed{seed}_lsall_stop2"
            e = by_key[(run, 0)]
            lm = e[f"lead_{mode}"]
            count += lm["above"]
            best_other = max(OTHERS, key=lambda i: e["drops"][mode][i])
            print(f"  {mode} seed {seed}: score lead {e['score_lead']['text']}, realised lead {lm['text']} "
                  f"(stage0 drop {lm['num']:.5f}, best other {lm['den']:.5f} at layer {best_other}); "
                  f"best-drop layer(s) {fmt_set(e[f'best_{mode}'])}")
        print(f"  {mode}: realised lead > 1 in {count} of 3 seeds -> rule {'HOLDS' if count == 3 else 'DOES NOT HOLD'}")
        count_v3 = 0
        for seed in range(3):
            e = by_key[(f"resnet18_adam_V3_eval_seed{seed}_forced_lsall_stop8", 0)]
            count_v3 += e[f"lead_{mode}"]["above"]
            print(f"    same event under V3's install (A1 adam V3 seed {seed} event 0): {mode} lead "
                  f"{e[f'lead_{mode}']['text']}, best-drop layer(s) {fmt_set(e[f'best_{mode}'])}")
        print(f"    under V3's install: realised lead > 1 in {count_v3} of 3 seeds")

    # event 0 identity across all Adam-reference probes of a seed
    print("\nEvent 0 across the Adam-reference probes of each seed (Adam lr 1e-3, no decay: A0 ref, "
          "A1 adam V3/gf1, A2 all, A3 adam keep control/prot)")
    fields = ["first_order_improvements"]
    search_fields = ["loss_before_eval", "loss_before_train", "curves", "best_amplitude", "added_neurons",
                     "loss_best_eval", "loss_best_train", "loss_best_train_installed"]
    for seed in range(3):
        members = [
            e for e in events
            if e["seed"] == seed and e["event"] == 0 and (
                e["arm"] in ("A0 adam lr1e-3 (ref)", "A1 adam V3", "A1 adam gf1", "A3 adam keep control",
                             "A3 adam keep prot0.05") or e["stage"] == "A2")
        ]
        reference = by_key[(f"resnet18_adam_baseline_eval_seed{seed}_lsall_stop2", 0)]
        v3_reference = by_key[(f"resnet18_adam_V3_eval_seed{seed}_forced_lsall_stop8", 0)]
        print(f" seed {seed}: {len(members)} probes")
        for e in members:
            diffs = []
            for ref_label, ref in (("A0", reference), ("A1-V3", v3_reference)):
                differing = [f for f in fields if e["growth"][f] != ref["growth"][f]]
                differing += [f"lsall.{f}" for f in search_fields
                              if e["growth"]["line_search_all"][f] != ref["growth"]["line_search_all"][f]]
                diffs.append(f"vs {ref_label}: {'identical' if not differing else 'differs in ' + ','.join(differing)}")
            print(f"   {e['run']:<62} {' | '.join(diffs)}")
        ref_search, v3_search = reference["growth"]["line_search_all"], v3_reference["growth"]["line_search_all"]
        curve_a, curve_b = np.array(ref_search["curves"]), np.array(v3_search["curves"])
        finite = np.isfinite(curve_a) & np.isfinite(curve_b)
        print(f"   A0 baseline vs A1 V3: eval curves max |diff| {np.abs(curve_a - curve_b)[finite].max():.3e} "
              f"(max relative {(np.abs(curve_a - curve_b) / np.abs(curve_a))[finite].max():.1e}); "
              f"loss_best_eval max |diff| "
              f"{np.abs(np.array(ref_search['loss_best_eval']) - np.array(v3_search['loss_best_eval'])).max():.3e}; "
              f"best amplitudes equal: {ref_search['best_amplitude'] == v3_search['best_amplitude']}; "
              f"loss_before equal: {ref_search['loss_before_eval'] == v3_search['loss_before_eval']}/"
              f"{ref_search['loss_before_train'] == v3_search['loss_before_train']}")
        print(f"   stage-0 installed train loss at its best amplitude: baseline (V1 forward) "
              f"{ref_search['loss_best_train_installed'][0]:.4f}, V3 {v3_search['loss_best_train_installed'][0]:.4f}, "
              f"before {ref_search['loss_before_train']:.4f}")
        # does the train-mode verdict depend on which probe?
        leads = sorted({e['lead_train']['text'] for e in members})
        print(f"   distinct event-0 train leads over these probes: {leads}; eval leads: "
              f"{sorted({e['lead_eval']['text'] for e in members})}; score leads: "
              f"{sorted({e['score_lead']['text'] for e in members})}")

    # event 0 of every setting (Adam's first growth in every arm)
    print("\nEvent 0 per A0 setting (stage-A baseline probes)")
    for e in sorted((e for e in events if e["stage"] == "A0"), key=lambda e: (e["arm"], e["seed"])):
        de, dt = e["drops"]["eval"], e["drops"]["train"]
        print(f"  {e['arm']:<30} s{e['seed']}: score {e['score_lead']['text']:>6} eval {e['lead_eval']['text']:>7} "
              f"train {e['lead_train']['text']:>7} | best score {fmt_set(e['score_best'])}, eval "
              f"{fmt_set(e['best_eval'])}, train {fmt_set(e['best_train'])} | stage0 drop e/t "
              f"{max(de[0], de[4]):.4f}/{max(dt[0], dt[4]):.4f}")

    # -----------------------------------------------------------------------
    # B6 trigger
    # -----------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("B6 TRIGGER: fraction of events where score and realised rankings disagree")

    def fractions(selection: list[dict[str, Any]]) -> dict[str, tuple[int, int]]:
        out = {}
        for mode in ("eval", "train"):
            out[f"layer_{mode}"] = (sum(not e[f"agree_layer_{mode}"] for e in selection), len(selection))
            out[f"stage_{mode}"] = (sum(not e[f"agree_stage_{mode}"] for e in selection), len(selection))
        return out

    def show(label: str, selection: list[dict[str, Any]]) -> None:
        f = fractions(selection)
        parts = [f"{key} {a}/{n} = {a / n:.0%}" for key, (a, n) in f.items()]
        sp_e = np.median([e["spearman_eval"] for e in selection])
        sp_t = np.median([e["spearman_train"] for e in selection])
        print(f"  {label:<34} " + "; ".join(parts) + f"; median spearman e/t {sp_e:+.2f}/{sp_t:+.2f}")

    show("ALL stage-A events (raw)", events)
    show("ALL, events 1-3 only", [e for e in events if e["event"] > 0])
    show("ALL, event 0 only", [e for e in events if e["event"] == 0])

    # unique decisions: identical (scores, drops) counted once per mode
    print("  unique decisions (an event whose scores and drops in that mode are bit-identical to another "
          "probe's is counted once):")
    for mode in ("eval", "train"):
        seen: dict[tuple, dict[str, Any]] = {}
        for e in events:
            key = (tuple(e["scores"]), tuple(e["drops"][mode]))
            seen.setdefault(key, e)
        unique = list(seen.values())
        layer = sum(not e[f"agree_layer_{mode}"] for e in unique)
        stage = sum(not e[f"agree_stage_{mode}"] for e in unique)
        print(f"    {mode}: {len(unique)} unique decisions; layer disagree {layer}/{len(unique)} = "
              f"{layer / len(unique):.0%}; stage disagree {stage}/{len(unique)} = {stage / len(unique):.0%}")
        u_late = [e for e in unique if e["event"] > 0]
        u0 = [e for e in unique if e["event"] == 0]
        print(f"      of which event 0: {len(u0)} (layer {sum(not e[f'agree_layer_{mode}'] for e in u0)}, stage "
              f"{sum(not e[f'agree_stage_{mode}'] for e in u0)}); events 1-3: {len(u_late)} (layer "
              f"{sum(not e[f'agree_layer_{mode}'] for e in u_late)}, stage {sum(not e[f'agree_stage_{mode}'] for e in u_late)})")

    print("\n  per arm (all events of the arm):")
    arms = sorted({e["arm"] for e in events})
    for arm in arms:
        show(arm, [e for e in events if e["arm"] == arm])
    print("\n  per stage:")
    for stage in ("A0", "A1", "A2", "A3"):
        show(stage, [e for e in events if e["stage"] == stage])
    print("\n  per arm, events 1-3 only (A1-A3):")
    for arm in arms:
        if arm.startswith("A0"):
            continue
        show(arm + " e1-3", [e for e in events if e["arm"] == arm and e["event"] > 0])
    print("\n  Adam-family subsets:")
    show("Adam lr1e-3 (A0 ref, A1 adam, A2, A3 adam)", [
        e for e in events if e["arm"] in ("A0 adam lr1e-3 (ref)", "A1 adam V3", "A1 adam gf1",
                                         "A3 adam keep control", "A3 adam keep prot0.05") or e["stage"] == "A2"])
    show("SGD lr0.05 wd5e-4 (A0 ref, A1 sgd, A3 sgd)", [
        e for e in events if e["arm"] in ("A0 sgd lr0.05 wd5e-4 (ref)", "A1 sgd V3", "A1 sgd gf1", "A3 sgd prot0.05")])

    # -----------------------------------------------------------------------
    # Margins of the disagreements
    # -----------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("MARGINS: drop the score-best layer gives up against the best-drop layer (relative to the best drop)")

    def margins(label: str, selection: list[dict[str, Any]]) -> None:
        parts = []
        for mode in ("eval", "train"):
            rel = [e[f"shortfall_rel_{mode}"] for e in selection if e[f"shortfall_rel_{mode}"] is not None]
            within5 = sum(r <= 0.05 for r in rel)
            within10 = sum(r <= 0.10 for r in rel)
            strict = sum(r > 0.05 for r in rel)
            parts.append(
                f"{mode}: median {np.median(rel):.0%}, <=5% {within5}/{len(rel)}, <=10% {within10}/{len(rel)}, "
                f"layer disagreement beyond 5% {strict}/{len(rel)} = {strict / len(rel):.0%}"
            )
        print(f"  {label:<34} " + " | ".join(parts))

    margins("ALL stage-A events (raw)", events)
    for arm in arms:
        margins(arm, [e for e in events if e["arm"] == arm])

    print("\n  stage-level: realised lead at events where the score puts stage 0 first and the drop does not "
          "(stage disagreements with score lead > 1):")
    for mode in ("eval", "train"):
        sel = [e for e in events if not e[f"agree_stage_{mode}"] and e["score_stage0"]]
        ratios = [e[f"lead_{mode}"]["ratio"] for e in sel if e[f"lead_{mode}"]["ratio"] is not None]
        print(f"    {mode}: {len(sel)} events; realised lead median {np.median(ratios):.3f}, range "
              f"{min(ratios):.3f}..{max(ratios):.3f}; above 0.9: {sum(r > 0.9 for r in ratios)}")
        sel2 = [e for e in events if not e[f"agree_stage_{mode}"] and not e["score_stage0"]]
        ratios2 = [e[f"lead_{mode}"]["ratio"] for e in sel2 if e[f"lead_{mode}"]["ratio"] is not None]
        if ratios2:
            print(f"    {mode}: {len(sel2)} events where the score puts stage 0 behind but the drop puts it first; "
                  f"realised lead median {np.median(ratios2):.3f}, range {min(ratios2):.3f}..{max(ratios2):.3f}")

    print("\n  A1 Adam V3 events 1-3: layer-0-only realised lead (d[0] / best non-stage-0 drop) next to the "
          "stage-level one (max(d[0], d[4]) / same):")
    for seed in range(3):
        for k in (1, 2, 3):
            e = by_key[(f"resnet18_adam_V3_eval_seed{seed}_forced_lsall_stop8", k)]
            cells = []
            for mode in ("eval", "train"):
                d = e["drops"][mode]
                den = max(d[i] for i in OTHERS)
                cells.append(f"{mode} layer0 {d[0] / den:.3f} stage {e[f'lead_{mode}']['text']} (d0 {d[0]:.4f}, d4 {d[4]:.4f})")
            print(f"    s{seed} e{k}: " + " | ".join(cells) + f" | scores F0 {e['scores'][0]:.5f} F4 {e['scores'][4]:.5f}")

    # -----------------------------------------------------------------------
    # Sanity
    # -----------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("SANITY")
    for mode in ("eval", "train"):
        key = f"chosen_installed_minus_search_{mode}"
        values = [(abs(e["growth"]["line_search_all"][key]), e["run"], e["event"], e["growth"]["line_search_all"][key])
                  for e in events if e["growth"]["line_search_all"].get(key) is not None]
        missing = sum(1 for e in events if e["growth"]["line_search_all"].get(key) is None)
        values.sort(reverse=True)
        print(f"  max |{key}| over all {len(values)} events (None: {missing}): {values[0][0]:.3e} "
              f"({values[0][1]} event {values[0][2]})")
        print("    top 8:", [(f"{v:.3e}", r, k) for v, r, k, _ in values[:8]])
        # excluding events where protection changed the installed network
        unprotected = [
            v for v in values
            if not (by_key[(v[1], v[2])]["growth"].get("protection") or {}).get("protected_channels")
        ]
        print(f"    excluding events with protected channels > 0 ({len(values) - len(unprotected)} events): "
              f"max {unprotected[0][0]:.3e} ({unprotected[0][1]} event {unprotected[0][2]})")
        no_floor = [v for v in unprotected if by_key[(v[1], v[2])]["growth"].get("gain_floor") is None
                    or by_key[(v[1], v[2])]["growth"]["gain_floor"].get("raised", 0) == 0]
        print(f"    also excluding events where a gain floor raised channels: max {no_floor[0][0]:.3e} "
              f"({no_floor[0][1]} event {no_floor[0][2]}); exact zeros {sum(v[0] == 0 for v in no_floor)}/{len(no_floor)}")
    print("  protected events: installed-minus-search (the protection's change, by design) against the chosen "
          "layer's search drop")
    for e in events:
        protection = e["growth"].get("protection") or {}
        if not protection.get("protected_channels"):
            continue
        search = e["growth"]["line_search_all"]
        chosen = e["chosen"]
        given_eval = search["chosen_installed_minus_search_eval"]
        given_train = search["chosen_installed_minus_search_train"]
        drop_eval, drop_train = e["drops"]["eval"][chosen], e["drops"]["train"][chosen]
        print(f"    {e['run']} event {e['event']}: {protection['protected_channels']} channels; "
              f"eval {given_eval:+.4f} of drop {drop_eval:.4f} ({given_eval / drop_eval:.2f}); "
              f"train {given_train:+.4f} of drop {drop_train:.4f} ({given_train / drop_train:.2f})")
    curve_equal, curve_maxdiff, amplitude_equal = 0, 0.0, 0
    worst = None
    for e in events:
        growth = e["growth"]
        search = growth["line_search_all"]
        chosen = growth["layer_index"]
        if search["amplitudes"] != growth["amplitudes"] or len(growth["amplitudes"]) != 20:
            print(f"  amplitude grid differs: {e['run']} event {e['event']}")
        a, b = growth["line_search"], search["curves"][chosen]
        if a == b:
            curve_equal += 1
        diff = max(abs(x - y) for x, y in zip(a, b))
        if diff > curve_maxdiff:
            curve_maxdiff, worst = diff, (e["run"], e["event"])
        amplitude_equal += growth["amplitude"] == search["best_amplitude"][chosen]
    print(f"  chosen layer's line_search == line_search_all.curves[chosen] (20 amplitudes, exact): "
          f"{curve_equal}/{len(events)}; max |diff| {curve_maxdiff:.3e} {worst or ''}")
    print(f"  s* == line_search_all.best_amplitude[chosen]: {amplitude_equal}/{len(events)}")
    # V3: installed train == search train by construction; baseline: compare search's two train losses
    for e in events:
        search = e["growth"]["line_search_all"]
        if search["variant"] == "V3" and search["loss_best_train"] != search["loss_best_train_installed"]:
            print(f"  V3 run with loss_best_train != installed: {e['run']} event {e['event']}")
    base = [e for e in events if e["growth"]["line_search_all"]["variant"] == "baseline"]
    ndiff = sum(e["growth"]["line_search_all"]["loss_best_train"] != e["growth"]["line_search_all"]["loss_best_train_installed"] for e in base)
    print(f"  baseline events where pass-around train loss != installed (V1) train loss: {ndiff}/{len(base)}")
    # what the train-mode verdicts would be with the pass-around loss, for the record
    for e in base:
        search = e["growth"]["line_search_all"]
        passaround = [search["loss_before_train"] - x for x in search["loss_best_train"]]
        if e["arm"] == "A0 adam lr1e-3 (ref)":
            print(f"    {e['run']}: train lead with pass-around (NOT installed) losses {lead(passaround)['text']}"
                  f" vs installed {e['lead_train']['text']}")

    # -----------------------------------------------------------------------
    # Comparison with the plan's "What changed" numbers
    # -----------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("PLAN 'WHAT CHANGED' NUMBERS: V3 lock-in decisions, S0B0 (0) against S2B1 (6)")
    print("round-2 pairs: resnet18_adam_V3_eval_seed{s} (free) vs ..._replay-baseline, first event where they "
          "split with bit-identical scores")
    split_events = {}
    for seed in range(3):
        with open(os.path.join(ROUND2, f"resnet18_adam_V3_eval_seed{seed}.json")) as handle:
            free = json.load(handle)
        with open(os.path.join(ROUND2, f"resnet18_adam_V3_eval_seed{seed}_replay-baseline.json")) as handle:
            replay = json.load(handle)
        for k, (ga, gb) in enumerate(zip(free["growth"], replay["growth"])):
            if ga["layer_index"] != gb["layer_index"]:
                same = ga["first_order_improvements"] == gb["first_order_improvements"]
                ia, ib = ga["layer_index"], gb["layer_index"]
                fa = ga["first_order_improvements"]
                sc = fa[ia] / fa[ib]
                re = (ga["loss_before_eval"] - ga["loss_installed_eval"]) / (gb["loss_before_eval"] - gb["loss_installed_eval"])
                rt = (ga["loss_before_train"] - ga["loss_installed_train"]) / (gb["loss_before_train"] - gb["loss_installed_train"])
                print(f"  seed {seed}: split at event {k} (scores identical: {same}); free grows {ia}, replay grows {ib}; "
                      f"round-2 pair: score {sc:.3f}, installed-drop ratio eval {re:.3f}, train {rt:.3f}")
                split_events[seed] = (k, ia, ib)
                break
    print("\n  the same decisions from the A1 Adam V3 probes' line_search_all:")
    for seed in range(3):
        k, ia, ib = split_events[seed]
        e = by_key[(f"resnet18_adam_V3_eval_seed{seed}_forced_lsall_stop8", k)]
        s, de, dt = e["scores"], e["drops"]["eval"], e["drops"]["train"]
        print(f"  seed {seed} event {k}: layer {ia} vs {ib}: score {s[ia] / s[ib]:.3f}, eval {de[ia] / de[ib]:.3f}, "
              f"train {dt[ia] / dt[ib]:.3f}")
        print(f"    all 8 layers: score lead {e['score_lead']['text']}, eval lead {e['lead_eval']['text']}, "
              f"train lead {e['lead_train']['text']}")
        for mode in ("eval", "train"):
            order_mode = sorted(range(8), key=lambda i: -e["drops"][mode][i])
            print(f"    {mode} drops, best first: " + ", ".join(f"{i}:{e['drops'][mode][i]:.4f}" for i in order_mode))
        order_score = sorted(range(8), key=lambda i: -s[i])
        print("    scores, best first: " + ", ".join(f"{i}:{s[i]:.5f}" for i in order_score))
    print("\n  A1 Adam V3, events 1-3, all 8 layers, and layer 0 vs 6 for reference:")
    for seed in range(3):
        for k in (1, 2, 3):
            e = by_key[(f"resnet18_adam_V3_eval_seed{seed}_forced_lsall_stop8", k)]
            s, de, dt = e["scores"], e["drops"]["eval"], e["drops"]["train"]
            best_other_score = max(OTHERS, key=lambda i: s[i])
            best_other_eval = max(OTHERS, key=lambda i: de[i])
            best_other_train = max(OTHERS, key=lambda i: dt[i])
            print(f"  s{seed} e{k}: all-8 score {e['score_lead']['text']} (vs {best_other_score}), eval "
                  f"{e['lead_eval']['text']} (vs {best_other_eval}), train {e['lead_train']['text']} (vs {best_other_train}) "
                  f"| 0 vs 6: score {s[0] / s[6]:.3f}, eval {de[0] / de[6]:.3f}, train {dt[0] / dt[6]:.3f} "
                  f"| stage-0 best: score {'0' if s[0] >= s[4] else '4'}, eval {'0' if de[0] >= de[4] else '4'}, "
                  f"train {'0' if dt[0] >= dt[4] else '4'}")

    # -----------------------------------------------------------------------
    # Compact summaries for the report
    # -----------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("LEAD SUMMARY per arm and event: min-max over seeds of score / eval / train leads "
          "(values from the printed texts; +inf and n/a listed as such)")
    for arm in arms:
        for k in range(4):
            sel = [e for e in events if e["arm"] == arm and e["event"] == k]
            if not sel:
                continue
            sel.sort(key=lambda e: e["seed"])
            print(f"  {arm:<30} e{k}: score {'/'.join(e['score_lead']['text'] for e in sel)} | eval "
                  f"{'/'.join(e['lead_eval']['text'] for e in sel)} | train {'/'.join(e['lead_train']['text'] for e in sel)}"
                  f" | best eval layer {'/'.join(fmt_set(e['best_eval']) for e in sel)} | best train layer "
                  f"{'/'.join(fmt_set(e['best_train']) for e in sel)}")


if __name__ == "__main__":
    main()
