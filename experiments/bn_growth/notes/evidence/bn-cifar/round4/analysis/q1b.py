"""Round 4, question 1 on the 9 full stage-B runs: TINY's score against the realised drop.

Reads the 9 stage-B JSONs (round4/stageB) and, to check the forced sequences, the round-2
Adam V3 runs (followup/results). Writes nothing but stdout; run as

    .venv/bin/python q1b.py > q1b.txt

Arms (all on Adam V3's layer sequence, seeds 0-2, 20 events each):
- first1: Adam, first install floored at 1 (gain_floor_scope "first"), regrowths not;
- rgf1: Adam, regrowths floored at 1 (scope "regrowth"), first install not;
- sgd_gf1: SGD, every install floored at 1 (scope "all").

Definitions (same as the stage-A script q1.py; layer order 0 S0B0, 1 S1B0, 2 S2B0, 3 S3B0,
4 S0B1, 5 S1B1, 6 S2B1, 7 S3B1):

- score F[i] = growth[k].first_order_improvements[i].
- eval drop  d_e[i] = line_search_all.loss_before_eval  - line_search_all.loss_best_eval[i].
- train drop d_t[i] = line_search_all.loss_before_train - line_search_all.loss_best_train_installed[i].
  Both at layer i's own best amplitude, which the search picks on the eval-mode curve (the
  runs' scoring mode); the train drop is therefore NOT train-optimised.
- lead of a vector v: num = max(v[0], v[4]) (stage 0), den = max over the six other layers;
  lead = num / den.
  Convention when den <= 0 (only possible for drops): the ratio is not formed. "lead above 1"
  is read as num > den and "lead below 1" as num < den, which for den > 0 is exactly ratio > 1 /
  ratio < 1. Printed as "+inf" when num > 0 >= den, "n/a(<=0)" when num <= 0 and den <= 0.
  With den > 0 and num < 0 the ratio is formed and negative (counts as below 1).
- best layer set: every layer whose value equals the maximum exactly (layers 0 and 4 tie when
  bit-equal, as at event 0). Layer-level agreement: the best-score set and the best-drop set
  intersect (so the 0/4 tie counts as agreement when either of them is the best-drop layer).
  Stage-level agreement: the best layer is in stage 0 under both or under neither.
- "chosen" layer in the miss sizes = the best-scored layer (TINY's free choice). With the 0/4 tie,
  its drop is the larger of the two. The grown (forced) layer is reported separately.
- network depth rank (order of the blocks in the forward pass):
  S0B0 0, S0B1 1, S1B0 2, S1B1 3, S2B0 4, S2B1 5, S3B0 6, S3B1 7.
"""

from __future__ import annotations

import glob
import json
import math
import os
from collections import Counter, defaultdict
from typing import Any

import numpy as np

STAGE_B = (
    "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/"
    "evidence/bn-cifar/round4/stageB"
)
ROUND2 = (
    "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/"
    "evidence/bn-cifar/followup/results"
)
STAGE0 = (0, 4)
OTHERS = (1, 2, 3, 5, 6, 7)
LAYER_SHORT = ["S0B0", "S1B0", "S2B0", "S3B0", "S0B1", "S1B1", "S2B1", "S3B1"]
STAGE_OF = [0, 1, 2, 3, 0, 1, 2, 3]
BLOCK_OF = [0, 0, 0, 0, 1, 1, 1, 1]
DEPTH_OF = [0, 2, 4, 6, 1, 3, 5, 7]
ARMS = ("first1", "rgf1", "sgd_gf1")
MODES = ("eval", "train")
EVENT_BINS = (("e0", range(0, 1)), ("e1-4", range(1, 5)), ("e5-9", range(5, 10)),
              ("e10-14", range(10, 15)), ("e15-19", range(15, 20)))


def run_name(arm: str, seed: int) -> str:
    """File stem of the stage-B run of an arm and seed."""
    if arm == "first1":
        return f"resnet18_adam_V3_eval_seed{seed}_fgf1_replay-V3_lsall"
    if arm == "rgf1":
        return f"resnet18_adam_V3_eval_seed{seed}_rgf1_replay-V3_lsall"
    return f"resnet18_sgd_V3_eval_seed{seed}_gf1_replay-adam-V3_lsall"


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
        num, den, ratio (float or None), text, above (num > den), below (num < den),
        den_nonpositive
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
        num=numerator, den=denominator, ratio=ratio, text=text,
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
        score_stage0=in_stage0(score_best), grown=growth["layer_index"],
        free_choice=growth["free_choice_index"], forced=growth["forced"],
    )
    for mode in MODES:
        drop_best = best_set(drops[mode])
        out[f"lead_{mode}"] = lead(drops[mode])
        out[f"best_{mode}"] = drop_best
        out[f"stage0_{mode}"] = in_stage0(drop_best)
        out[f"agree_layer_{mode}"] = bool(score_best & drop_best)
        out[f"agree_stage_{mode}"] = out["score_stage0"] == out[f"stage0_{mode}"]
        best_drop = max(drops[mode])
        chosen_drop = max(drops[mode][i] for i in score_best)
        out[f"best_drop_{mode}"] = best_drop
        out[f"chosen_drop_{mode}"] = chosen_drop
        out[f"shortfall_{mode}"] = best_drop - chosen_drop
        out[f"shortfall_rel_{mode}"] = (best_drop - chosen_drop) / best_drop if best_drop > 0 else None
        grown_drop = drops[mode][growth["layer_index"]]
        out[f"grown_shortfall_{mode}"] = best_drop - grown_drop
        out[f"grown_shortfall_rel_{mode}"] = (best_drop - grown_drop) / best_drop if best_drop > 0 else None
    return out


def fmt_set(layers: set[int]) -> str:
    """Layers of a set joined by '/'."""
    return "/".join(str(i) for i in sorted(layers))


def pct(count: int, total: int) -> str:
    """count/total = percentage."""
    return f"{count}/{total} = {count / total:.0%}" if total else f"{count}/0"


def mean_sd(values: list[float]) -> str:
    """Mean +- sample standard deviation (ddof 1)."""
    array = np.asarray(values, dtype=float)
    sd = array.std(ddof=1) if len(array) > 1 else float("nan")
    return f"{array.mean():.3f} +- {sd:.3f}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Run every part of question 1 on the full runs and print the results."""
    runs: dict[str, dict[str, Any]] = {}
    for path in sorted(glob.glob(os.path.join(STAGE_B, "*.json"))):
        with open(path) as handle:
            runs[os.path.basename(path)[:-5]] = json.load(handle)
    print(f"stage-B files: {len(runs)}")
    expected = {run_name(arm, seed) for arm in ARMS for seed in range(3)}
    print(f"expected runs present: {len(expected & set(runs))}/9; missing: {sorted(expected - set(runs)) or 'none'}; "
          f"unexpected: {sorted(set(runs) - expected) or 'none'}")

    # -----------------------------------------------------------------------
    # Structural checks
    # -----------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("STRUCTURAL CHECKS")
    problems: list[str] = []
    round2_sequences = {}
    for seed in range(3):
        with open(os.path.join(ROUND2, f"resnet18_adam_V3_eval_seed{seed}.json")) as handle:
            round2_sequences[seed] = [g["layer_index"] for g in json.load(handle)["growth"]]
    events: list[dict[str, Any]] = []
    for arm in ARMS:
        for seed in range(3):
            name = run_name(arm, seed)
            run = runs[name]
            config = run["config"]
            print(f"  {name}: status {run['status']}, events {len(run['growth'])}, optimizer {config['optimizer']}, "
                  f"variant {config['variant']}, scoring {config['scoring']}, floor {config['identity_gain_floor']} "
                  f"scope {config['gain_floor_scope']}, line_search_all {config['line_search_all']}")
            if run["status"] != "done" or len(run["growth"]) != 20:
                problems.append(f"{name}: status {run['status']}, {len(run['growth'])} events")
            grown = [g["layer_index"] for g in run["growth"]]
            if grown != round2_sequences[seed]:
                problems.append(f"{name}: grown sequence differs from round-2 V3 seed {seed}")
            for k, growth in enumerate(run["growth"]):
                if growth.get("rejected"):
                    problems.append(f"{name} event {k}: rejected")
                if not growth["forced"]:
                    problems.append(f"{name} event {k}: not forced")
                if growth["epoch"] != 2 * (k + 1):
                    problems.append(f"{name} event {k}: epoch {growth['epoch']}")
                search = growth["line_search_all"]
                if search["mode"] != "eval":
                    problems.append(f"{name} event {k}: search mode {search['mode']}")
                if search["variant"] != "V3":
                    problems.append(f"{name} event {k}: variant {search['variant']}")
                for mode in MODES:
                    if search[f"loss_before_{mode}"] != growth[f"loss_before_{mode}"]:
                        problems.append(f"{name} event {k}: loss_before_{mode} differs from the growth record")
                for i, curve in enumerate(search["curves"]):
                    if curve[0] != search["loss_before_eval"]:
                        problems.append(f"{name} event {k} layer {i}: curve at s=0 != loss_before_eval")
                if search["loss_best_train"] != search["loss_best_train_installed"]:
                    problems.append(f"{name} event {k}: V3 loss_best_train != installed")
                if growth["line_search"] != search["curves"][growth["layer_index"]]:
                    problems.append(f"{name} event {k}: grown layer's curve != line_search_all curve")
                if growth["amplitude"] != search["best_amplitude"][growth["layer_index"]]:
                    problems.append(f"{name} event {k}: s* != search best amplitude")
                if search["amplitudes"] != growth["amplitudes"] or len(growth["amplitudes"]) != 20:
                    problems.append(f"{name} event {k}: amplitude grid")
                record = analyse_event(growth)
                record.update(run=name, arm=arm, seed=seed, event=k, growth=growth)
                events.append(record)
    print(f"  events: {len(events)}")
    print("  problems:", problems if problems else "none (status done, 20 events, none rejected, all forced, "
          "grown sequence = round-2 V3 sequence, search mode eval, loss_before equal, curve(s=0) = loss_before_eval, "
          "grown layer's curve and s* equal the search's, V3 train = installed train)")
    straddle = [(e["run"], e["event"]) for e in events
                if e["score_stage0"] is None or e["stage0_eval"] is None or e["stage0_train"] is None]
    print(f"  best sets straddling stages: {straddle or 'none'}")
    other_ties = [(e["run"], e["event"], label, fmt_set(s)) for e in events
                  for label, s in (("score", e["score_best"]), ("eval", e["best_eval"]), ("train", e["best_train"]))
                  if len(s) > 1 and s != {0, 4}]
    print(f"  ties other than layers 0/4: {other_ties or 'none'}")
    ties04 = Counter((label, e["event"]) for e in events
                     for label, s in (("score", e["score_best"]), ("eval", e["best_eval"]), ("train", e["best_train"]))
                     if s == {0, 4})
    print(f"  0/4 ties in the best set, by (quantity, event): {dict(ties04)}")
    print(f"  events with a score <= 0 at any layer: {sum(min(e['scores']) <= 0 for e in events)} "
          f"(min score {min(min(e['scores']) for e in events):.3e}); score-lead denominators <= 0: "
          f"{sum(e['score_lead']['den_nonpositive'] for e in events)}")
    for mode in MODES:
        nonpos = [(e["arm"], e["seed"], e["event"], e[f"lead_{mode}"]["text"]) for e in events
                  if e[f"lead_{mode}"]["den_nonpositive"]]
        print(f"  {mode}: realised-lead denominators (best non-stage-0 drop) <= 0: {len(nonpos)} {nonpos}")
        negnum = [(e["arm"], e["seed"], e["event"]) for e in events if e[f"lead_{mode}"]["num"] < 0]
        print(f"  {mode}: realised-lead numerators (best stage-0 drop) < 0: {len(negnum)} {negnum}")
        bestnonpos = [(e["arm"], e["seed"], e["event"]) for e in events if e[f"best_drop_{mode}"] <= 0]
        print(f"  {mode}: events whose best drop over all 8 layers is <= 0: {len(bestnonpos)} {bestnonpos}")
        equal = [(e["arm"], e["seed"], e["event"]) for e in events
                 if not e[f"lead_{mode}"]["above"] and not e[f"lead_{mode}"]["below"]]
        print(f"  {mode}: realised leads exactly at parity (num == den): {equal or 'none'}")
    negative_layer_drops = Counter(
        (e["arm"], LAYER_SHORT[i]) for e in events for i in range(8) if e["drops"]["train"][i] < 0)
    print(f"  train drops < 0, count by (arm, layer) over all events: {dict(negative_layer_drops)}")

    # duplicate decisions
    print("\n  duplicate decisions (bit-identical scores and line_search_all between two events):")
    keyed: dict[tuple, list[tuple[str, int, int]]] = defaultdict(list)
    for e in events:
        search = e["growth"]["line_search_all"]
        key = (tuple(e["scores"]), json.dumps({k: search[k] for k in (
            "loss_before_eval", "loss_before_train", "curves", "best_amplitude", "added_neurons",
            "loss_best_eval", "loss_best_train", "loss_best_train_installed")}, sort_keys=True))
        keyed[key].append((e["arm"], e["seed"], e["event"]))
    duplicates = [members for members in keyed.values() if len(members) > 1]
    print(f"    {len(keyed)} unique decisions among {len(events)} events; groups with duplicates: {duplicates}")
    unique_ids = {members[0] for members in keyed.values()}

    by_key = {(e["arm"], e["seed"], e["event"]): e for e in events}

    # -----------------------------------------------------------------------
    # Per run and event
    # -----------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("PER RUN AND EVENT")
    print("columns: arm seed event | grown(free) | score lead | eval lead | train lead | "
          "best score / best eval / best train layer(s) | layer agree e/t | stage agree e/t | "
          "rel. drop lost by the score-best layer e/t")
    for arm in ARMS:
        for seed in range(3):
            for k in range(20):
                e = by_key[(arm, seed, k)]
                rel = [e[f"shortfall_rel_{m}"] for m in MODES]
                rel_text = "/".join("n/a" if r is None else f"{r:.0%}" for r in rel)
                print(
                    f"  {arm:<7} s{seed} e{k:<2} | {e['grown']}({e['free_choice']}) | {e['score_lead']['text']:>6} | "
                    f"{e['lead_eval']['text']:>7} | {e['lead_train']['text']:>8} | "
                    f"{fmt_set(e['score_best']):>3} / {fmt_set(e['best_eval']):>3} / {fmt_set(e['best_train']):>3} | "
                    f"{'Y' if e['agree_layer_eval'] else 'N'}{'Y' if e['agree_layer_train'] else 'N'} | "
                    f"{'Y' if e['agree_stage_eval'] else 'N'}{'Y' if e['agree_stage_train'] else 'N'} | {rel_text}"
                )
            print()

    # -----------------------------------------------------------------------
    # 1. Disagreement fractions and the B6 trigger
    # -----------------------------------------------------------------------
    print("=" * 100)
    print("1. DISAGREEMENT FRACTIONS (score-best layer vs best-drop layer); B6 trigger at >= 30%")

    readings = [(level, mode) for level in ("layer", "stage") for mode in MODES]

    def disagreement(selection: list[dict[str, Any]], level: str, mode: str) -> tuple[int, int]:
        return sum(not e[f"agree_{level}_{mode}"] for e in selection), len(selection)

    for window_label, window in (("events 0-19", range(20)), ("events 1-19", range(1, 20))):
        print(f"\n  {window_label}")
        print(f"    {'':<22}" + "".join(f"{level + ' ' + mode:>18}" for level, mode in readings))
        for arm in ARMS:
            for seed in range(3):
                sel = [by_key[(arm, seed, k)] for k in window]
                print(f"    {arm + ' s' + str(seed):<22}" + "".join(
                    f"{pct(*disagreement(sel, level, mode)):>18}" for level, mode in readings))
            sel = [by_key[(arm, seed, k)] for seed in range(3) for k in window]
            print(f"    {arm + ' (pooled)':<22}" + "".join(
                f"{pct(*disagreement(sel, level, mode)):>18}" for level, mode in readings))
            per_seed = {
                (level, mode): [disagreement([by_key[(arm, seed, k)] for k in window], level, mode)[0] / len(window)
                                for seed in range(3)]
                for level, mode in readings}
            print(f"    {arm + ' seed mean+-sd':<22}" + "".join(
                f"{mean_sd(per_seed[r]):>18}" for r in readings))
        sel = [e for e in events if e["event"] in window]
        print(f"    {'ALL 9 runs':<22}" + "".join(
            f"{pct(*disagreement(sel, level, mode)):>18}" for level, mode in readings))
        unique = [e for e in sel if (e["arm"], e["seed"], e["event"]) in unique_ids]
        print(f"    {'ALL, unique decisions':<22}" + "".join(
            f"{pct(*disagreement(unique, level, mode)):>18}" for level, mode in readings))
        print("    B6 trigger (>= 30%), pooled over the 9 runs: " + "; ".join(
            f"{level} {mode} {'TRIGGERS' if disagreement(sel, level, mode)[0] / len(sel) >= 0.30 else 'no'}"
            for level, mode in readings))
        print("    runs at >= 30% per reading: " + "; ".join(
            f"{level} {mode} {sum(disagreement([by_key[(a, s, k)] for k in window], level, mode)[0] / len(window) >= 0.30 for a in ARMS for s in range(3))}/9"
            for level, mode in readings))

    print("\n  robustness: layer-level disagreement where the score-best layer loses more than 5% / 10% / 25% "
          "of the best drop (events 0-19 | events 1-19)")
    for threshold in (0.05, 0.10, 0.25):
        cells = []
        for mode in MODES:
            for window in (range(20), range(1, 20)):
                sel = [e for e in events if e["event"] in window]
                count = sum((not e[f"agree_layer_{mode}"]) and e[f"shortfall_rel_{mode}"] is not None
                            and e[f"shortfall_rel_{mode}"] > threshold for e in sel)
                cells.append(f"{mode} {pct(count, len(sel))}")
        print(f"    > {threshold:.0%}: " + " | ".join(cells))
        for arm in ARMS:
            cells = []
            for mode in MODES:
                sel = [e for e in events if e["arm"] == arm and e["event"] >= 1]
                count = sum((not e[f"agree_layer_{mode}"]) and e[f"shortfall_rel_{mode}"] is not None
                            and e[f"shortfall_rel_{mode}"] > threshold for e in sel)
                cells.append(f"{mode} {pct(count, len(sel))}")
            print(f"      {arm} events 1-19: " + " | ".join(cells))

    print("\n  by event bin, pooled over the 9 runs (layer e / layer t / stage e / stage t disagreement):")
    for label, window in EVENT_BINS:
        sel = [e for e in events if e["event"] in window]
        print(f"    {label:<7} " + " | ".join(f"{level} {mode} {pct(*disagreement(sel, level, mode))}"
                                         for level, mode in readings))
    for arm in ARMS:
        print(f"    {arm}:")
        for label, window in EVENT_BINS:
            sel = [e for e in events if e["arm"] == arm and e["event"] in window]
            print(f"      {label:<7} " + " | ".join(f"{level} {mode} {pct(*disagreement(sel, level, mode))}"
                                               for level, mode in readings))

    # -----------------------------------------------------------------------
    # 2. Where they disagree
    # -----------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("2. WHERE THEY DISAGREE: the best-drop layer at layer-level disagreements")
    for mode in MODES:
        print(f"\n  mode {mode}")
        for arm in ARMS + ("ALL",):
            sel = [e for e in events if (arm == "ALL" or e["arm"] == arm) and not e[f"agree_layer_{mode}"]]
            score_layers = Counter(LAYER_SHORT[i] for e in sel for i in sorted(e["score_best"])[:1])
            drop_layers = Counter(LAYER_SHORT[i] for e in sel for i in sorted(e[f"best_{mode}"])[:1])
            drop_stage = Counter(STAGE_OF[min(e[f"best_{mode}"])] for e in sel)
            drop_block = Counter(BLOCK_OF[min(e[f"best_{mode}"])] for e in sel)
            print(f"    {arm:<8} {len(sel)} disagreements; score-best layer {dict(sorted(score_layers.items()))}; "
                  f"best-drop layer {dict(sorted(drop_layers.items()))}; best-drop stage {dict(sorted(drop_stage.items()))}; "
                  f"block {dict(sorted(drop_block.items()))}")
            # depth: rank of the best-drop layer minus that of the score-best layer (positive = drop deeper)
            depth_diff = [DEPTH_OF[min(e[f"best_{mode}"])] - min(DEPTH_OF[i] for i in e["score_best"]) for e in sel]
            stage_diff = [STAGE_OF[min(e[f"best_{mode}"])] - min(STAGE_OF[i] for i in e["score_best"]) for e in sel]
            if sel:
                print(f"             depth(best drop) - depth(score best): deeper {sum(d > 0 for d in depth_diff)}, "
                      f"shallower {sum(d < 0 for d in depth_diff)}, same {sum(d == 0 for d in depth_diff)}; "
                      f"median {np.median(depth_diff):+.1f}; stage difference: deeper stage {sum(d > 0 for d in stage_diff)}, "
                      f"shallower stage {sum(d < 0 for d in stage_diff)}, same stage {sum(d == 0 for d in stage_diff)}")
        print(f"\n    stage-level direction ({mode}): score puts stage 0 first and the drop does not / "
              f"the drop puts stage 0 first and the score does not")
        for arm in ARMS + ("ALL",):
            for window_label, window in (("e0-19", range(20)), ("e1-19", range(1, 20))):
                sel = [e for e in events if (arm == "ALL" or e["arm"] == arm) and e["event"] in window]
                score_s0 = sum(e["score_stage0"] and not e[f"stage0_{mode}"] for e in sel)
                drop_s0 = sum((not e["score_stage0"]) and e[f"stage0_{mode}"] for e in sel)
                print(f"      {arm:<8} {window_label}: score-only stage 0 {score_s0}, drop-only stage 0 {drop_s0} "
                      f"(of {len(sel)} events; score stage 0 at {sum(bool(e['score_stage0']) for e in sel)}, "
                      f"drop stage 0 at {sum(bool(e[f'stage0_{mode}']) for e in sel)})")
        print(f"\n    by event bin ({mode}): best-drop layer at layer disagreements, and the score-best layer")
        for arm in ARMS:
            for label, window in EVENT_BINS:
                sel = [e for e in events if e["arm"] == arm and e["event"] in window and not e[f"agree_layer_{mode}"]]
                n_all = sum(1 for e in events if e["arm"] == arm and e["event"] in window)
                depth_diff = [DEPTH_OF[min(e[f"best_{mode}"])] - min(DEPTH_OF[i] for i in e["score_best"]) for e in sel]
                print(f"      {arm:<7} {label:<7} {len(sel)}/{n_all} disagree; score-best "
                      f"{dict(sorted(Counter(LAYER_SHORT[min(e['score_best'])] for e in sel).items()))} -> best drop "
                      f"{dict(sorted(Counter(LAYER_SHORT[min(e[f'best_{mode}'])] for e in sel).items()))}; "
                      f"drop deeper {sum(d > 0 for d in depth_diff)}, shallower {sum(d < 0 for d in depth_diff)}")

    print("\n  where the best drop lies at ALL events (not only disagreements), by arm and event bin:")
    for mode in MODES:
        for arm in ARMS:
            for label, window in EVENT_BINS:
                sel = [e for e in events if e["arm"] == arm and e["event"] in window]
                print(f"    {mode:<5} {arm:<7} {label:<7} score-best "
                      f"{dict(sorted(Counter(LAYER_SHORT[min(e['score_best'])] for e in sel).items()))}; best drop "
                      f"{dict(sorted(Counter(LAYER_SHORT[min(e[f'best_{mode}'])] for e in sel).items()))}")

    print("\n  the grown (forced) layer against the best drop: rank of the grown layer in the drop order "
          "(1 = best), events where it is the best-drop layer")
    for mode in MODES:
        for arm in ARMS:
            ranks = []
            for e in (e for e in events if e["arm"] == arm):
                d = e["drops"][mode]
                ranks.append(1 + sum(d[i] > d[e["grown"]] for i in range(8)))
            print(f"    {mode:<5} {arm:<7} grown layer is best-drop at {sum(r == 1 for r in ranks)}/60; median rank "
                  f"{np.median(ranks):.1f}; ranks e0-19 seed-concatenated: {ranks}")

    # -----------------------------------------------------------------------
    # 3. Score lead > 1 against realised lead > 1, first1 and rgf1, events 1-19
    # -----------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("3. SCORE LEAD > 1 AGAINST REALISED LEAD > 1 (events 1-19); extension of the 'selection artefact' rule")
    for arm in ARMS:
        for mode in MODES:
            print(f"\n  {arm} {mode}")
            pooled = Counter()
            for seed in range(3):
                sel = [by_key[(arm, seed, k)] for k in range(1, 20)]
                table = Counter((e["score_lead"]["above"], e[f"lead_{mode}"]["above"]) for e in sel)
                pooled.update(table)
                s_above = table[(True, True)] + table[(True, False)]
                r_above = table[(True, True)] + table[(False, True)]
                print(f"    seed {seed}: S>1 {s_above}/19, R>1 {r_above}/19; S>1&R>1 {table[(True, True)]}, "
                      f"S>1&R<=1 {table[(True, False)]}, S<=1&R>1 {table[(False, True)]}, S<=1&R<=1 {table[(False, False)]}; "
                      f"P(R>1|S>1) {pct(table[(True, True)], s_above)}; P(S>1|R>1) {pct(table[(True, True)], r_above)}")
            s_above = pooled[(True, True)] + pooled[(True, False)]
            r_above = pooled[(True, True)] + pooled[(False, True)]
            print(f"    pooled: S>1 {s_above}/57, R>1 {r_above}/57; S>1&R>1 {pooled[(True, True)]}, "
                  f"S>1&R<=1 {pooled[(True, False)]}, S<=1&R>1 {pooled[(False, True)]}, S<=1&R<=1 {pooled[(False, False)]}; "
                  f"P(R>1|S>1) {pct(pooled[(True, True)], s_above)}; P(S>1|R>1) {pct(pooled[(True, True)], r_above)}; "
                  f"agreement on the side of 1: {pct(pooled[(True, True)] + pooled[(False, False)], 57)}")
            # rule extension: >= half of the events with score lead > 1.5 have realised lead < 1, in >= 2 of 3 seeds
            holding = 0
            for seed in range(3):
                sel = [by_key[(arm, seed, k)] for k in range(1, 20)]
                qualifying = [e["event"] for e in sel if e["score_lead"]["ratio"] is not None and e["score_lead"]["ratio"] > 1.5]
                below = [e["event"] for e in sel if e["event"] in qualifying and e[f"lead_{mode}"]["below"]]
                holds = bool(qualifying) and 2 * len(below) >= len(qualifying)
                holding += holds
                print(f"    rule extension seed {seed}: score lead > 1.5 at {qualifying}; realised lead < 1 at {below} -> "
                      f"{'holds' if holds else ('no qualifying event' if not qualifying else 'does not hold')}")
            print(f"    rule extension: holds in {holding}/3 seeds")
        for seed in range(3):
            sel = [by_key[(arm, seed, k)] for k in range(1, 20)]
            print(f"  {arm} s{seed} e1-19 leads (score | eval | train): "
                  + " ".join(f"e{e['event']}:{e['score_lead']['text']}|{e['lead_eval']['text']}|{e['lead_train']['text']}"
                             for e in sel))

    print("\n  realised-lead summaries, events 1-19 (median over the 57 events of each arm; ratios only where den > 0)")
    for arm in ARMS:
        sel = [e for e in events if e["arm"] == arm and e["event"] >= 1]
        cells = [f"score {np.median([e['score_lead']['ratio'] for e in sel]):.3f}"]
        for mode in MODES:
            ratios = [e[f"lead_{mode}"]["ratio"] for e in sel if e[f"lead_{mode}"]["ratio"] is not None]
            cells.append(f"{mode} {np.median(ratios):.3f} (n={len(ratios)})")
        print(f"    {arm:<7} " + ", ".join(cells))

    print("\n  event 0 of every run (Adam first growth; first1 and rgf1 share it within a seed)")
    for arm in ARMS:
        for seed in range(3):
            e = by_key[(arm, seed, 0)]
            print(f"    {arm:<7} s{seed}: score lead {e['score_lead']['text']}, eval lead {e['lead_eval']['text']} "
                  f"(stage-0 drop {e['lead_eval']['num']:.5f}, best other {e['lead_eval']['den']:.5f}), train lead "
                  f"{e['lead_train']['text']} (stage-0 drop {e['lead_train']['num']:.5f}, best other "
                  f"{e['lead_train']['den']:.5f}); best score {fmt_set(e['score_best'])}, eval {fmt_set(e['best_eval'])}, "
                  f"train {fmt_set(e['best_train'])}")

    # -----------------------------------------------------------------------
    # 4. Size of the misses
    # -----------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("4. SIZE OF THE MISSES: (best drop - score-best layer's drop) / best drop, at layer-level disagreements")
    for mode in MODES:
        print(f"\n  mode {mode}")
        for arm in ARMS + ("ALL",):
            for window_label, window in (("e0-19", range(20)), ("e1-19", range(1, 20))):
                sel = [e for e in events if (arm == "ALL" or e["arm"] == arm) and e["event"] in window
                       and not e[f"agree_layer_{mode}"]]
                rel = [e[f"shortfall_rel_{mode}"] for e in sel if e[f"shortfall_rel_{mode}"] is not None]
                absolute = [e[f"shortfall_{mode}"] for e in sel]
                undefined = len(sel) - len(rel)
                if not rel:
                    print(f"    {arm:<8} {window_label}: no disagreements with a positive best drop")
                    continue
                worst = max(sel, key=lambda e: -1 if e[f"shortfall_rel_{mode}"] is None else e[f"shortfall_rel_{mode}"])
                print(f"    {arm:<8} {window_label}: n {len(rel)} (undefined, best drop <= 0: {undefined}); relative "
                      f"median {np.median(rel):.1%}, quartiles {np.percentile(rel, 25):.1%}-{np.percentile(rel, 75):.1%}, "
                      f"max {max(rel):.1%} ({worst['arm']} s{worst['seed']} e{worst['event']}: best "
                      f"{LAYER_SHORT[min(worst[f'best_{mode}'])]} {worst[f'best_drop_{mode}']:.5f}, score-best "
                      f"{LAYER_SHORT[min(worst['score_best'])]} {worst[f'chosen_drop_{mode}']:.5f}); absolute median "
                      f"{np.median(absolute):.5f} nats, max {max(absolute):.5f}")
        print(f"    per run ({mode}, events 0-19): n disagreements, median / max relative loss")
        for arm in ARMS:
            for seed in range(3):
                sel = [by_key[(arm, seed, k)] for k in range(20) if not by_key[(arm, seed, k)][f"agree_layer_{mode}"]]
                rel = [e[f"shortfall_rel_{mode}"] for e in sel if e[f"shortfall_rel_{mode}"] is not None]
                print(f"      {arm:<7} s{seed}: n {len(sel)}, median {np.median(rel):.1%}, max {max(rel):.1%}"
                      if rel else f"      {arm:<7} s{seed}: n {len(sel)}")
        sel = [e for e in events if not e[f"agree_stage_{mode}"]]
        rel = [e[f"shortfall_rel_{mode}"] for e in sel if e[f"shortfall_rel_{mode}"] is not None]
        if rel:
            print(f"    at stage-level disagreements ({len(sel)} events): median {np.median(rel):.1%}, max {max(rel):.1%}")
        # chosen layer's drop negative?
        negative_chosen = [(e["arm"], e["seed"], e["event"], round(e[f"chosen_drop_{mode}"], 5)) for e in events
                           if e[f"chosen_drop_{mode}"] < 0]
        print(f"    events where the score-best layer's {mode} drop is negative (relative loss > 100%): "
              f"{len(negative_chosen)} {negative_chosen}")

    print("\n  for reference: the grown (forced, V3's) layer's relative loss against the best drop, all events")
    for mode in MODES:
        for arm in ARMS:
            rel = [e[f"grown_shortfall_rel_{mode}"] for e in events if e["arm"] == arm
                   and e[f"grown_shortfall_rel_{mode}"] is not None]
            print(f"    {mode:<5} {arm:<7} n {len(rel)}, median {np.median(rel):.1%}, max {max(rel):.1%}")

    print("\n  max relative loss restricted to events where the score-best layer's drop is >= 0")
    for mode in MODES:
        for arm in ARMS + ("ALL",):
            sel = [e for e in events if (arm == "ALL" or e["arm"] == arm) and not e[f"agree_layer_{mode}"]
                   and e[f"shortfall_rel_{mode}"] is not None and e[f"chosen_drop_{mode}"] >= 0]
            rel = [e[f"shortfall_rel_{mode}"] for e in sel]
            worst = max(sel, key=lambda e: e[f"shortfall_rel_{mode}"])
            print(f"    {mode:<5} {arm:<8} n {len(rel)}, median {np.median(rel):.1%}, max {max(rel):.1%} "
                  f"({worst['arm']} s{worst['seed']} e{worst['event']})")

    # -----------------------------------------------------------------------
    # Context for the B6 reading
    # -----------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("CONTEXT FOR B6")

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

    print("  eval-best layer against train-best layer (do the two realised modes agree with each other?)")
    for arm in ARMS + ("ALL",):
        for window_label, window in (("e0-19", range(20)), ("e1-19", range(1, 20))):
            sel = [e for e in events if (arm == "ALL" or e["arm"] == arm) and e["event"] in window]
            layer = sum(bool(e["best_eval"] & e["best_train"]) for e in sel)
            stage = sum(e["stage0_eval"] == e["stage0_train"] for e in sel)
            print(f"    {arm:<8} {window_label}: same best layer {pct(layer, len(sel))}; same stage-0 verdict "
                  f"{pct(stage, len(sel))}")
    print("\n  Spearman (8 layers) of score against drop, and rank of the score-best layer in the drop order "
          "(1 = best, ties averaged), events 0-19")
    for arm in ARMS + ("ALL",):
        sel = [e for e in events if arm == "ALL" or e["arm"] == arm]
        cells = []
        for mode in MODES:
            rho = [spearman(e["scores"], e["drops"][mode]) for e in sel]
            rank = [min(ranks_average(e["drops"][mode])[i] for i in e["score_best"]) for e in sel]
            cells.append(f"{mode}: median rho {np.median(rho):+.2f}, rho <= 0 at {pct(sum(r <= 0 for r in rho), len(rho))}, "
                         f"median rank of score-best {np.median(rank):.1f}")
        print(f"    {arm:<8} " + " | ".join(cells))
    print("\n  how flat the drops are: (best - second-best drop) / best drop, median over events; and the modal "
          "best layer's share of a run's 20 events (score / eval / train)")
    for arm in ARMS:
        for seed in range(3):
            sel = [by_key[(arm, seed, k)] for k in range(20)]
            gaps = {}
            for mode in MODES:
                values = []
                for e in sel:
                    ordered = sorted(e["drops"][mode], reverse=True)
                    if ordered[0] > 0:
                        values.append((ordered[0] - ordered[1]) / ordered[0])
                gaps[mode] = np.median(values)
            shares = []
            for label in ("score", "eval", "train"):
                key = "score_best" if label == "score" else f"best_{label}"
                modal_layer, count = Counter(min(e[key]) for e in sel).most_common(1)[0]
                shares.append(f"{label} {LAYER_SHORT[modal_layer]} {count}/20")
            print(f"    {arm:<7} s{seed}: top-2 gap eval {gaps['eval']:.1%}, train {gaps['train']:.1%}; modal best: "
                  + ", ".join(shares))

    print("\n  shared decisions with the stage-A probes (bit-identical scores and line_search_all), events 0-3:")
    stage_a_dir = os.path.join(os.path.dirname(STAGE_B), "stageA")
    probes = {
        "first1": "resnet18_adam_V3_eval_seed{s}_gf1_forced_lsall_stop8",
        "rgf1": "resnet18_adam_V3_eval_seed{s}_forced_lsall_stop8",
        "sgd_gf1": "resnet18_sgd_V3_eval_seed{s}_gf1_forced_lsall_stop8",
    }
    for arm, pattern in probes.items():
        for seed in range(3):
            path = os.path.join(stage_a_dir, pattern.format(s=seed) + ".json")
            if not os.path.exists(path):
                print(f"    {arm} s{seed}: probe {os.path.basename(path)} missing")
                continue
            with open(path) as handle:
                probe = json.load(handle)
            same = []
            for k in range(min(4, len(probe["growth"]))):
                a, b = by_key[(arm, seed, k)]["growth"], probe["growth"][k]
                identical = (a["first_order_improvements"] == b["first_order_improvements"]
                             and all(a["line_search_all"][f] == b["line_search_all"][f] for f in (
                                 "curves", "loss_best_eval", "loss_best_train_installed", "loss_before_eval",
                                 "loss_before_train")))
                same.append(f"e{k} {'=' if identical else 'differs'}")
            print(f"    {arm:<7} s{seed} vs {os.path.basename(path)[:-5]}: " + ", ".join(same))

    # -----------------------------------------------------------------------
    # 5. Sanity
    # -----------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("5. SANITY: chosen (grown) layer's installed loss minus the search's loss at that layer")
    for mode in MODES:
        key = f"chosen_installed_minus_search_{mode}"
        values = sorted(((abs(e["growth"]["line_search_all"][key]), e["arm"], e["seed"], e["event"],
                          e["growth"]["line_search_all"][key]) for e in events
                         if e["growth"]["line_search_all"].get(key) is not None), reverse=True)
        missing = sum(1 for e in events if e["growth"]["line_search_all"].get(key) is None)
        print(f"  max |{key}| over {len(values)} events (None: {missing}): {values[0][0]:.3e} "
              f"({values[0][1]} s{values[0][2]} e{values[0][3]}, signed {values[0][4]:+.3e})")
        print("    top 5:", [(f"{v:.2e}", a, s, k) for v, a, s, k, _ in values[:5]])
        raised = [v for v in values if (by_key[(v[1], v[2], v[3])]["growth"].get("gain_floor") or {}).get("raised", 0) > 0]
        not_raised = [v for v in values if v not in raised]
        print(f"    events where the floor raised channels: {len(raised)}, max {raised[0][0]:.3e}; "
              f"other events: {len(not_raised)}, max {not_raised[0][0] if not_raised else float('nan'):.3e}, "
              f"exact zeros {sum(v[0] == 0 for v in not_raised)}")
    for mode in MODES:
        relative = max(
            abs(e["growth"]["line_search_all"][f"chosen_installed_minus_search_{mode}"])
            / max(abs(e["drops"][mode][e["grown"]]), 1e-30) for e in events)
        print(f"  largest |installed - search| / |grown layer's {mode} drop|: {relative:.2e}")


if __name__ == "__main__":
    main()
