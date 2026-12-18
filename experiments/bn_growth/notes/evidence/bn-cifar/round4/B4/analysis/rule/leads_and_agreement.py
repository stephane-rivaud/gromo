"""B4 (SGD lr 0.005, decay 5e-4, free choice): score lead, realised lead, score against realised drop.

Reads only the six B4 JSON files (and, for context, the SGD lr 0.05 references' score leads).

Definitions (as round 4's q1.py / q4.py):
- layer order 0 S0B0, 1 S1B0, 2 S2B0, 3 S3B0, 4 S0B1, 5 S1B1, 6 S2B1, 7 S3B1; stage 0 = {0, 4};
- score F[i] = growth[k].first_order_improvements[i];
- eval drop  d_e[i] = line_search_all.loss_before_eval  - line_search_all.loss_best_eval[i];
- train drop d_t[i] = line_search_all.loss_before_train - line_search_all.loss_best_train_installed[i]
  (each layer at its own best amplitude, picked in eval mode by the search);
- lead of a vector v = max(v[0], v[4]) / max over the six other layers. If that maximum is <= 0
  the ratio is not formed (printed +inf when the numerator is > 0);
- realised lead = lead of the drops; "chosen-layer realised lead" = d[layer grown] / max over the six others;
- best set = every layer whose value equals the maximum exactly (layers 0 and 4 tie at event 0);
  agreement = the best-score set and the best-drop set intersect (q1.py). Also reported: whether the
  layer TINY actually picked (layer_index = free_choice_index, lowest index among ties) is in the best-drop set;
- chance: a uniformly random layer is in the best-drop set with probability |best set| / 8 (12.5% for a
  single best layer); expected count = sum over events of |best set| / 8 (verify_q1b.py).

Run: python3 leads_and_agreement.py > leads_and_agreement.txt
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

EVIDENCE = Path(
    "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar"
)
B4 = EVIDENCE / "round4" / "B4"
ROUND2 = EVIDENCE / "followup" / "results"
ROUND3 = EVIDENCE / "round3" / "results"
SEEDS = (0, 1, 2)
VARIANTS = ("V3", "baseline")
STAGE0 = (0, 4)
OTHERS = (1, 2, 3, 5, 6, 7)
LAYER_NAMES = ("S0B0", "S1B0", "S2B0", "S3B0", "S0B1", "S1B1", "S2B1", "S3B1")
EXPECTED_MODULE = (
    "Stage 0 Block 0", "Stage 1 Block 0", "Stage 2 Block 0", "Stage 3 Block 0",
    "Stage 0 Block 1", "Stage 1 Block 1", "Stage 2 Block 1", "Stage 3 Block 1",
)


def load(path: Path) -> dict[str, Any]:
    """Load one JSON file."""
    with path.open() as handle:
        return json.load(handle)


def b4_run(variant: str, seed: int) -> dict[str, Any]:
    """Load one B4 run."""
    return load(B4 / f"resnet18_sgd_{variant}_eval_seed{seed}_lr0.005_lsall.json")


def lead(values: list[float]) -> dict[str, Any]:
    """Stage-0 lead of a per-layer vector (larger is better)."""
    numerator = max(values[i] for i in STAGE0)
    other_index = max(OTHERS, key=lambda i: values[i])
    denominator = values[other_index]
    if denominator > 0:
        ratio: float | None = numerator / denominator
        text = f"{ratio:.3f}"
    else:
        ratio = None
        text = "+inf" if numerator > 0 else "n/a(<=0)"
    return dict(num=numerator, den=denominator, other=LAYER_NAMES[other_index], ratio=ratio, text=text,
                above=numerator > denominator)


def best_set(values: list[float]) -> set[int]:
    """Layers whose value equals the maximum exactly."""
    top = max(values)
    return {i for i, v in enumerate(values) if v == top}


def drops(growth: dict[str, Any]) -> dict[str, list[float]]:
    """Eval-mode and installed train-mode drops of every layer at its best amplitude."""
    search = growth["line_search_all"]
    return {
        "eval": [search["loss_before_eval"] - x for x in search["loss_best_eval"]],
        "train": [search["loss_before_train"] - x for x in search["loss_best_train_installed"]],
    }


def fmt_set(layers: set[int]) -> str:
    """Compact text of a layer set."""
    return "/".join(str(i) for i in sorted(layers))


def binomial_tail(successes: int, trials: int, p: float) -> float:
    """P(X >= successes) for X ~ Binomial(trials, p)."""
    return sum(math.comb(trials, k) * p ** k * (1 - p) ** (trials - k) for k in range(successes, trials + 1))


def checks(run: dict[str, Any]) -> list[str]:
    """Consistency checks of one run's all-candidate search records."""
    problems = []
    for k, g in enumerate(run["growth"]):
        search = g["line_search_all"]
        if search.get("mode") != "eval":
            problems.append(f"event {k}: search mode {search.get('mode')}")
        for i, name in enumerate(search["layer_names"]):
            if EXPECTED_MODULE[i] not in name:
                problems.append(f"event {k}: layer {i} name {name}")
        if search["loss_before_eval"] != g["loss_before_eval"]:
            problems.append(f"event {k}: loss_before_eval {search['loss_before_eval']} != {g['loss_before_eval']}")
        if search["loss_before_train"] != g["loss_before_train"]:
            problems.append(f"event {k}: loss_before_train differs")
        chosen = g["layer_index"]
        if search["curves"][chosen] != g["line_search"]:
            problems.append(f"event {k}: chosen layer's all-candidate curve != its line search")
        if search["best_amplitude"][chosen] != g["amplitude"]:
            problems.append(f"event {k}: best amplitude {search['best_amplitude'][chosen]} != {g['amplitude']}")
        if g["layer_index"] != g["free_choice_index"] or g["forced"]:
            problems.append(f"event {k}: forced or not free")
        if g["layer_index"] != min(best_set(g["first_order_improvements"])):
            problems.append(f"event {k}: chosen {g['layer_index']} is not the lowest argmax of the score")
    return problems


def main() -> None:
    """Print parts 3 and 4."""
    runs = {(v, s): b4_run(v, s) for v in VARIANTS for s in SEEDS}

    print("=" * 110)
    print("CHECKS (search mode eval, layer order, loss_before, chosen curve = line search, free argmax)")
    print("=" * 110)
    for (v, s), run in runs.items():
        problems = checks(run)
        print(f"{v} seed {s}: {'OK' if not problems else problems}")

    print()
    print("=" * 110)
    print("3. SCORE LEAD PER EVENT (max F over stage 0 / max F over the six others) and realised leads")
    print("=" * 110)
    for v in VARIANTS:
        for s in SEEDS:
            run = runs[(v, s)]
            print(f"\n--- {v} seed {s} ({run['run']})")
            print("ev ep chosen | score lead (best other) | realised eval lead | realised train lead | "
                  "chosen-layer eval / train lead | stage-0 drops e (0,4) | best other e | stage-0 drops t (0,4) | best other t")
            leads = []
            for k, g in enumerate(run["growth"]):
                score = lead([float(x) for x in g["first_order_improvements"]])
                d = drops(g)
                realised = {m: lead(d[m]) for m in ("eval", "train")}
                chosen = g["layer_index"]
                chosen_lead = {}
                for m in ("eval", "train"):
                    den = realised[m]["den"]
                    chosen_lead[m] = f"{d[m][chosen] / den:.3f}" if den > 0 else ("+inf" if d[m][chosen] > 0 else "n/a")
                leads.append(score["ratio"] if score["ratio"] is not None else math.inf)
                print(
                    f"{k:2d} {g['epoch']:2d} {chosen} {LAYER_NAMES[chosen]} | {score['text']:>7s} ({score['other']}) | "
                    f"{realised['eval']['text']:>7s} ({realised['eval']['other']}) | "
                    f"{realised['train']['text']:>7s} ({realised['train']['other']}) | "
                    f"{chosen_lead['eval'] if chosen in STAGE0 else '-':>6s} / {chosen_lead['train'] if chosen in STAGE0 else '-':>6s} | "
                    f"{d['eval'][0]:.5f},{d['eval'][4]:.5f} | {realised['eval']['den']:.5f} | "
                    f"{d['train'][0]:+.5f},{d['train'][4]:+.5f} | {realised['train']['den']:+.5f}"
                )
            above = [k for k, x in enumerate(leads) if x > 1]
            stage0 = [k for k, g in enumerate(run["growth"]) if g["layer_index"] in STAGE0]
            last_above = max(above) if above else None
            stays_below_from = next((k for k in range(20) if all(x <= 1 for x in leads[k:])), None)
            max_lead = max(leads)
            print(f"  events with score lead > 1: {above} ({len(above)}; {len(above) - (0 in above)} in events 1-19); "
                  f"stage-0 growths {stage0}; identical sets: {above == stage0}")
            print(f"  max score lead {max_lead:.3f} at event {leads.index(max_lead)}; last event with lead > 1: {last_above}; "
                  f"lead <= 1 at every event from {stays_below_from}; largest lead after the last lead > 1 event: "
                  f"{max(leads[last_above + 1:]) if last_above is not None and last_above < 19 else 'n/a'}")
            print(f"  score leads ev0-6: {[round(x, 3) for x in leads[:7]]}")

    print()
    print("Score lead > 1 summary (seeds 0/1/2):")
    for v in VARIANTS:
        counts, counts_late, maxima, last = [], [], [], []
        for s in SEEDS:
            leads = [lead([float(x) for x in g["first_order_improvements"]])["ratio"] for g in runs[(v, s)]["growth"]]
            above = [k for k, x in enumerate(leads) if x > 1]
            counts.append(len(above))
            counts_late.append(sum(k >= 1 for k in above))
            maxima.append(max(leads))
            last.append(max(above) if above else None)
        print(f"  {v}: events with lead > 1 {counts} (events 1-19: {counts_late}); max lead {[round(m, 3) for m in maxima]}; "
              f"last event with lead > 1 {last}")

    print()
    print("Realised leads at the events where V3 grows stage 0 (stage-level max(d0,d4)/max others; chosen-layer d[chosen]/max others):")
    rows = []
    for s in SEEDS:
        run = runs[("V3", s)]
        base = runs[("baseline", s)]
        for k, g in enumerate(run["growth"]):
            if g["layer_index"] not in STAGE0:
                continue
            d = drops(g)
            score = lead([float(x) for x in g["first_order_improvements"]])
            r_e, r_t = lead(d["eval"]), lead(d["train"])
            chosen = g["layer_index"]
            ce = d["eval"][chosen] / r_e["den"] if r_e["den"] > 0 else math.inf
            ct = d["train"][chosen] / r_t["den"] if r_t["den"] > 0 else math.inf
            rows.append(dict(seed=s, k=k, score=score["ratio"], eval=r_e["ratio"], train=r_t["ratio"], ce=ce, ct=ct))
            print(f"  V3 seed {s} event {k} ({LAYER_NAMES[chosen]}): score lead {score['text']}, realised eval {r_e['text']} "
                  f"(best other {r_e['other']}), train {r_t['text']} (best other {r_t['other']}); chosen-layer eval {ce:.3f}, train {ct:.3f}; "
                  f"train drop of chosen {d['train'][chosen]:+.5f}")
        # baseline at the same events, for comparison
    late = [r for r in rows if r["k"] >= 1]
    for label, sel in (("all V3 stage-0 events", rows), ("V3 stage-0 events 1+ (regrowths)", late)):
        for key in ("score", "eval", "train", "ce", "ct"):
            vals = [r[key] for r in sel]
            print(f"  {label}: {key} range {min(vals):.3f} .. {max(vals):.3f}, below 1 at {sum(x < 1 for x in vals)}/{len(vals)}")
    print("  per seed, events 1+ with realised lead below 1 (eval / train):",
          {s: (sum(r['eval'] < 1 for r in late if r['seed'] == s), sum(r['train'] < 1 for r in late if r['seed'] == s),
               sum(1 for r in late if r['seed'] == s)) for s in SEEDS})

    print()
    print("Baseline event 0 (its only stage-0 growth) realised leads:")
    for s in SEEDS:
        g = runs[("baseline", s)]["growth"][0]
        d = drops(g)
        print(f"  baseline seed {s}: score {lead([float(x) for x in g['first_order_improvements']])['text']}, "
              f"eval {lead(d['eval'])['text']}, train {lead(d['train'])['text']}")

    print()
    print("=" * 110)
    print("4. SCORE AGAINST REALISED DROP over all 120 events of the six B4 runs")
    print("=" * 110)
    per_event = []
    for (v, s), run in runs.items():
        for k, g in enumerate(run["growth"]):
            scores = [float(x) for x in g["first_order_improvements"]]
            d = drops(g)
            sb = best_set(scores)
            be, bt = best_set(d["eval"]), best_set(d["train"])
            chosen = g["layer_index"]
            amps = g["line_search_all"]["best_amplitude"]
            per_event.append(dict(
                v=v, s=s, k=k, sb=sb, be=be, bt=bt, chosen=chosen,
                agree_e=bool(sb & be), agree_t=bool(sb & bt),
                chosen_e=chosen in be, chosen_t=chosen in bt,
                et=bool(be & bt), et_exact=be == bt,
                stage_e=all(i in STAGE0 for i in be), stage_t=all(i in STAGE0 for i in bt),
                score_stage0=all(i in STAGE0 for i in sb),
                zero_amp=[i for i, a in enumerate(amps) if a == 0],
                neg_train=[i for i in range(8) if d["train"][i] < 0],
                shortfall_e=(max(d["eval"]) - d["eval"][chosen]) / max(d["eval"]) if max(d["eval"]) > 0 else None,
                shortfall_t=(max(d["train"]) - d["train"][chosen]) / max(d["train"]) if max(d["train"]) > 0 else None,
            ))

    def summarise(label: str, sel: list[dict[str, Any]]) -> None:
        n = len(sel)
        exp_e = sum(len(e["be"]) / 8 for e in sel)
        exp_t = sum(len(e["bt"]) / 8 for e in sel)
        ae, at = sum(e["agree_e"] for e in sel), sum(e["agree_t"] for e in sel)
        ce, ct = sum(e["chosen_e"] for e in sel), sum(e["chosen_t"] for e in sel)
        et = sum(e["et"] for e in sel)
        print(f"  {label} (n={n}):")
        print(f"    best-score set meets best eval-drop set: {ae}/{n} = {100 * ae / n:.1f}% (random layer expected "
              f"{exp_e:.1f} = {100 * exp_e / n:.1f}%; P(X>={ae}) under Bin(n, 1/8) = {binomial_tail(ae, n, 0.125):.3g})")
        print(f"    best-score set meets best train-drop set: {at}/{n} = {100 * at / n:.1f}% (random expected "
              f"{exp_t:.1f} = {100 * exp_t / n:.1f}%; P(X>={at}) = {binomial_tail(at, n, 0.125):.3g})")
        print(f"    chosen layer (lowest-index argmax) is eval-best: {ce}/{n} = {100 * ce / n:.1f}%; train-best: {ct}/{n} = {100 * ct / n:.1f}%")
        print(f"    eval-best and train-best sets intersect: {et}/{n} = {100 * et / n:.1f}% "
              f"(identical sets {sum(e['et_exact'] for e in sel)}/{n})")
        se = [e["shortfall_e"] for e in sel if not e["chosen_e"] and e["shortfall_e"] is not None]
        st = [e["shortfall_t"] for e in sel if not e["chosen_t"] and e["shortfall_t"] is not None]
        if se:
            print(f"    when the chosen layer is not eval-best, it gives up a median {100 * statistics.median(se):.1f}% of the best eval drop (n={len(se)})")
        if st:
            print(f"    when not train-best, median {100 * statistics.median(st):.1f}% of the best train drop (n={len(st)})")

    summarise("all six runs, events 0-19", per_event)
    summarise("events 1-19 only", [e for e in per_event if e["k"] >= 1])
    for v in VARIANTS:
        summarise(f"{v} (3 runs)", [e for e in per_event if e["v"] == v])
        summarise(f"{v} events 1-19", [e for e in per_event if e["v"] == v and e["k"] >= 1])
    for v in VARIANTS:
        for s in SEEDS:
            sel = [e for e in per_event if e["v"] == v and e["s"] == s]
            print(f"  {v} seed {s}: agree eval {sum(e['agree_e'] for e in sel)}/20, train {sum(e['agree_t'] for e in sel)}/20, "
                  f"eval-best meets train-best {sum(e['et'] for e in sel)}/20")

    print()
    print("Which layers are best (counts of events where the layer is in the best set):")
    for v in VARIANTS:
        sel = [e for e in per_event if e["v"] == v]
        for key, name in (("sb", "score"), ("be", "eval drop"), ("bt", "train drop")):
            counts = [sum(i in e[key] for e in sel) for i in range(8)]
            print(f"  {v} {name:10s}: " + ", ".join(f"{LAYER_NAMES[i]} {c}" for i, c in enumerate(counts) if c))
    print()
    print("Event 0 sets (score / eval / train):")
    for e in per_event:
        if e["k"] == 0:
            print(f"  {e['v']} seed {e['s']}: {fmt_set(e['sb'])} / {fmt_set(e['be'])} / {fmt_set(e['bt'])}")
    print()
    print("Stage-level: best eval drop in stage 0 at",
          {v: sum(e["stage_e"] for e in per_event if e["v"] == v) for v in VARIANTS},
          "events; best train drop in stage 0 at",
          {v: sum(e["stage_t"] for e in per_event if e["v"] == v) for v in VARIANTS},
          "; score best in stage 0 at",
          {v: sum(e["score_stage0"] for e in per_event if e["v"] == v) for v in VARIANTS})
    print("Events with a layer at best amplitude 0:", sum(bool(e["zero_amp"]) for e in per_event),
          "; events with a negative train drop:", sum(bool(e["neg_train"]) for e in per_event),
          [(e["v"], e["s"], e["k"], e["neg_train"]) for e in per_event if e["neg_train"]][:12])
    print("Ties in best sets of size > 1: score", sum(len(e["sb"]) > 1 for e in per_event),
          "eval", sum(len(e["be"]) > 1 for e in per_event), "train", sum(len(e["bt"]) > 1 for e in per_event))


if __name__ == "__main__":
    main()
