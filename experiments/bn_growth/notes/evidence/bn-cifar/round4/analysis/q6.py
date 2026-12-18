#!/usr/bin/env python
"""Round 4, question 6 (dead capacity), from the final ablations of the 9 stage-B runs.

Reads the round-4 stage-B full runs (B2 first1 and rgf1, B3 SGD gf1, seeds 0-2,
all on Adam V3's layer sequence) and, for context only, their comparators from
rounds 2 and 3. Prints:

0. what final_ablation() records, and data checks (status, reference = final_test,
   the end-of-ablation check, layer sequences, group membership recomputed from
   the growth records, same_as resolution, channel counts, determinism of the
   recalibration on null ablations);
1. the plan's question-6 rule, raw and recalibrated, per seed;
2. per-event costs in every run, with the event's end-of-training channel state,
   and summaries by kind (first install / regrowth) and stage, per channel too;
3. the cost of zeroing the first installs in first1, rgf1 and SGD gf1;
4. SGD gf1's gain-1 regrowths against Adam rgf1's;
5. the reference: raw = final_test, and the recalibration's own effect;
6. context: final accuracies on Adam V3's sequence.

Cost of an ablation (pt) = 100 x (reference accuracy - ablated accuracy), raw
against the raw reference, recalibrated against the recalibrated reference.
Positive = zeroing the channels lowers test accuracy. Loss cost (nats) = ablated
loss - reference loss. Mean +- SD over seeds uses the sample SD (ddof = 1).
Only the JSON files are used for numbers.

Run with /Users/strivaud/Projects/research/gromo/.venv/bin/python; output to q6.txt.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

EVIDENCE = Path("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar")
STAGE_B = EVIDENCE / "round4" / "stageB"
ROUND2 = EVIDENCE / "followup" / "results"
ROUND3 = EVIDENCE / "round3" / "results"

SEEDS: tuple[int, ...] = (0, 1, 2)
LAYER_NAMES: tuple[str, ...] = (
    "S0B0", "S1B0", "S2B0", "S3B0", "S0B1", "S1B1", "S2B1", "S3B1",
)

# arm label -> run-name template (stage B)
ARMS: dict[str, str] = {
    "first1": "resnet18_adam_V3_eval_seed{seed}_fgf1_replay-V3_lsall",
    "rgf1": "resnet18_adam_V3_eval_seed{seed}_rgf1_replay-V3_lsall",
    "SGD gf1": "resnet18_sgd_V3_eval_seed{seed}_gf1_replay-adam-V3_lsall",
}

# context comparators on Adam V3's sequence: label -> (directory, template)
CONTEXT: dict[str, tuple[Path, str]] = {
    "V3 (Adam, r2, source)": (ROUND2, "resnet18_adam_V3_eval_seed{seed}"),
    "gf1 (Adam, r3)": (ROUND3, "resnet18_adam_V3_eval_seed{seed}_gf1_replay-V3"),
    "baseline (Adam, r2)": (ROUND2, "resnet18_adam_baseline_eval_seed{seed}_replay-V3"),
    "SGD V3 (r3)": (ROUND3, "resnet18_sgd_V3_eval_seed{seed}_replay-adam-V3"),
    "SGD baseline (r3)": (ROUND3, "resnet18_sgd_baseline_eval_seed{seed}_replay-adam-V3"),
}

GROUP_ORDER: tuple[str, ...] = (
    "first_installs", "regrowths", "regrowths_tiny", "regrowths_floored", "regrowths_baseline",
)


def load_json(path: Path) -> dict[str, Any] | None:
    """The run's JSON, or None if the file is missing."""
    if not path.exists():
        return None
    with path.open() as handle:
        return json.load(handle)


def stage_of(layer_index: int) -> int:
    """Stage of a layer index (0 S0B0, 1 S1B0, ..., 4 S0B1, ...)."""
    return layer_index % 4


def kind_of(growth: dict[str, Any], start: int) -> str:
    """Event kind, recomputed exactly as final_ablation()'s kind() does."""
    if start == 0:
        return "first"
    if not growth.get("identity_init"):
        return "baseline"
    floor = growth.get("gain_floor")
    return "floored" if floor is not None and floor.get("raised", 0) > 0 else "tiny"


def resolve_group(ablation: dict[str, Any], name: str) -> tuple[dict[str, Any] | None, str | None]:
    """A group's numbers, following same_as; (None, None) if the group is absent (empty)."""
    group = ablation["groups"].get(name)
    if group is None:
        return None, None
    if group.get("same_as"):
        target = ablation["groups"][group["same_as"]]
        return {**target, "events": group["events"]}, group["same_as"]
    return group, None


def cost_pt(reference: dict[str, Any], ablated: dict[str, Any], recalibrated: bool) -> float:
    """Accuracy cost in points (positive = ablation lowers accuracy)."""
    key = "recalibrated_accuracy" if recalibrated else "accuracy"
    return 100.0 * (reference[key] - ablated[key])


def cost_loss(reference: dict[str, Any], ablated: dict[str, Any], recalibrated: bool) -> float:
    """Loss cost in nats (positive = ablation raises the test loss)."""
    key = "recalibrated_loss" if recalibrated else "loss"
    return ablated[key] - reference[key]


def mean_sd(values: list[float]) -> str:
    """'mean +- SD' (sample SD), or the single value."""
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return "n/a"
    if array.size == 1:
        return f"{array[0]:+.2f}"
    return f"{array.mean():+.2f} +- {array.std(ddof=1):.2f}"


def fmt(value: float | None, digits: int = 2, sign: bool = True) -> str:
    """Format a float, '-' for None."""
    if value is None:
        return "-"
    return f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"


def table(header: list[str], rows: list[list[str]]) -> str:
    """A markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def last_channels(run: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Channel state per tracked event at the last epoch record (epoch 50)."""
    return {entry["event"]: entry for entry in run["epochs"][-1]["channels"]}


def event_rows(run: dict[str, Any]) -> list[dict[str, Any]]:
    """One dict per tracked event: metadata, end-of-training state and ablation costs."""
    ablation = run["final_ablation"]
    reference = ablation["reference"]
    final_state = last_channels(run)
    rows = []
    for record in ablation["events"]:
        (event,) = record["events"]
        growth = run["growth"][event]
        start, end = growth["channel_range"]
        state = final_state.get(event, {})
        floor = growth.get("gain_floor") or {}
        rows.append({
            "event": event,
            "layer": growth["layer_index"],
            "stage": stage_of(growth["layer_index"]),
            "kind": kind_of(growth, start),
            "channels": record["channels"],
            "range": (start, end),
            "added": growth["added_neurons"],
            "raised": floor.get("raised"),
            "amplitude": growth["amplitude"],
            "gain_installed": (growth.get("channels_installed") or {}).get("gain_new"),
            "gain_final": state.get("gain_new"),
            "fan_out_final": state.get("fan_out_new"),
            "dead_final": state.get("dead_fraction_new"),
            "raw": cost_pt(reference, record, False),
            "recal": cost_pt(reference, record, True),
            "raw_loss": cost_loss(reference, record, False),
            "recal_loss": cost_loss(reference, record, True),
            "null": record["loss"] == reference["loss"] and record["accuracy"] == reference["accuracy"],
            "record": record,
        })
    return rows


def main() -> None:
    """Print every section."""
    runs: dict[tuple[str, int], dict[str, Any]] = {}
    missing = []
    for arm, template in ARMS.items():
        for seed in SEEDS:
            name = template.format(seed=seed)
            run = load_json(STAGE_B / f"{name}.json")
            if run is None:
                missing.append(name)
            else:
                runs[(arm, seed)] = run
    context: dict[tuple[str, int], dict[str, Any]] = {}
    for label, (directory, template) in CONTEXT.items():
        for seed in SEEDS:
            run = load_json(directory / f"{template.format(seed=seed)}.json")
            if run is None:
                missing.append(template.format(seed=seed))
            else:
                context[(label, seed)] = run

    print("=" * 100)
    print("Q6 dead capacity: final ablations of the 9 stage-B runs")
    print("=" * 100)
    print("missing runs:", missing if missing else "none")

    # ------------------------------------------------------------------ 0
    print("\n## 0. What final_ablation() records, and data checks\n")
    print(
        "final_ablation (cifar_growth.py 1676-1775), run after final_test on the trained network:\n"
        " - evaluate(): full 10,000-image test set, eval mode (running statistics), mean CE loss and accuracy.\n"
        " - evaluate_both(): (1) raw: evaluate with the running statistics as trained ('loss', 'accuracy');\n"
        "   (2) recalibrated: reset every BatchNorm's running stats, momentum None (plain average), forward\n"
        "   50 augmented training batches of 128 in train mode from a generator seeded 20000 + seed (the same\n"
        "   batches at every call, and across runs of one seed), evaluate ('recalibrated_loss',\n"
        "   'recalibrated_accuracy'); then all buffers are restored to the trained values.\n"
        " - 'reference': evaluate_both() on the intact network. Raw reference = final_test; recalibrated\n"
        "   reference = intact network after recalibration (the baseline for every recalibrated number).\n"
        " - 'events': one entry per tracked event (events with a channel_range, i.e. not rejected): conv2's\n"
        "   input columns [start, end) of that event's channels set to 0 (conv2 has no bias), evaluate_both(),\n"
        "   then the columns restored. 'channels' = end - start.\n"
        " - 'groups': kind per event: first (start == 0, block-opening install), baseline (no identity init),\n"
        "   floored (gain_floor.raised > 0), tiny (identity init, nothing raised). Groups first_installs,\n"
        "   regrowths (all non-first), regrowths_tiny, regrowths_floored, regrowths_baseline; empty groups are\n"
        "   omitted. A group whose event list equals an earlier group's (in that order) is stored as\n"
        "   {'same_as': earlier, 'events': ...} and not re-evaluated: its numbers are the earlier group's.\n"
        " - 'check': raw evaluate() after all ablations; the run raises if it differs from final_test.\n"
        "Costs below: pt = 100 x (reference - ablated) accuracy, raw vs raw reference, recal vs recal reference."
    )

    checks_ok = True

    def check(condition: bool, message: str) -> None:
        nonlocal checks_ok
        if not condition:
            checks_ok = False
        print(f"  [{'ok' if condition else 'FAIL'}] {message}")

    all_rows: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for (arm, seed), run in runs.items():
        name = run["run"]
        print(f"\n{arm} seed {seed}: {name}")
        ablation = run.get("final_ablation")
        check(run["status"] == "done", f"status {run['status']}")
        check(ablation is not None and "error" not in ablation, "final_ablation present without error")
        if ablation is None or "error" in ablation:
            continue
        check(ablation["recalibration_batches"] == 50, f"recalibration batches {ablation['recalibration_batches']}")
        reference, final_test, final_check = ablation["reference"], run["final_test"], ablation["check"]
        check(reference["loss"] == final_test["loss"] and reference["accuracy"] == final_test["accuracy"],
              f"raw reference == final_test exactly ({reference['accuracy']:.4f}, {reference['loss']!r})")
        check(final_check["loss"] == final_test["loss"] and final_check["accuracy"] == final_test["accuracy"],
              "end-of-ablation check == final_test exactly")
        source = context.get(("V3 (Adam, r2, source)", seed))
        layers = [growth["layer_index"] for growth in run["growth"]]
        if source is not None:
            source_layers = [growth["layer_index"] for growth in source["growth"]]
            check(layers == source_layers, f"layer sequence == Adam V3 seed {seed} (stage 0 at "
                  f"{sum(stage_of(layer) == 0 for layer in layers)} of {len(layers)} events)")
        check(all(growth["forced"] for growth in run["growth"]), "every event forced")
        rejected = [k for k, growth in enumerate(run["growth"]) if growth["rejected"]]
        tracked = [k for k, growth in enumerate(run["growth"]) if "channel_range" in growth]
        check(len(run["growth"]) == 20, f"{len(run['growth'])} growth events; rejected {rejected}; tracked {len(tracked)}")
        events_listed = [record["events"][0] for record in ablation["events"]]
        check(events_listed == tracked and all(len(r["events"]) == 1 for r in ablation["events"]),
              "one ablation entry per tracked event, in order")
        rows = event_rows(run)
        all_rows[(arm, seed)] = rows
        check({row["stage"] for row in rows} <= {0, 2},
              f"stages grown: {sorted({row['stage'] for row in rows})} (layers "
              f"{sorted({LAYER_NAMES[row['layer']] for row in rows})})")
        check(all(row["channels"] == row["range"][1] - row["range"][0] == row["added"] for row in rows),
              "event channels == channel_range width == added_neurons")
        kinds = {row["event"]: row["kind"] for row in rows}
        expected = {
            "first_installs": [e for e, k in kinds.items() if k == "first"],
            "regrowths": [e for e, k in kinds.items() if k != "first"],
            "regrowths_tiny": [e for e, k in kinds.items() if k == "tiny"],
            "regrowths_floored": [e for e, k in kinds.items() if k == "floored"],
            "regrowths_baseline": [e for e, k in kinds.items() if k == "baseline"],
        }
        recorded = {group: value["events"] for group, value in ablation["groups"].items()}
        check(recorded == {g: e for g, e in expected.items() if e},
              "group membership == recomputed from growth records; groups present: "
              + ", ".join(f"{g}({len(e)}){' same_as ' + ablation['groups'][g]['same_as'] if ablation['groups'][g].get('same_as') else ''}"
                          for g, e in recorded.items()))
        channels_by_event = {row["event"]: row["channels"] for row in rows}
        for group in recorded:
            resolved, _ = resolve_group(ablation, group)
            check(resolved["channels"] == sum(channels_by_event[e] for e in resolved["events"]),
                  f"{group}: channels {resolved['channels']} == sum of its events'")
        # floor application by kind
        firsts = [row for row in rows if row["kind"] == "first"]
        regrowths = [row for row in rows if row["kind"] != "first"]
        print(f"  first installs: events {[r['event'] for r in firsts]}, layers "
              f"{[LAYER_NAMES[r['layer']] for r in firsts]}, raised/added "
              f"{[(r['raised'], r['added']) for r in firsts]}")
        raised_regrowths = [(r["raised"], r["added"]) for r in regrowths]
        partial = [(r["event"], r["raised"], r["added"]) for r in regrowths
                   if r["raised"] is not None and 0 < r["raised"] < r["added"]]
        print(f"  regrowths: {len(regrowths)}; raised>0 in {sum(1 for r, _ in raised_regrowths if r)}; "
              f"partially raised (event, raised, added): {partial if partial else 'none'}")
        # determinism: null ablations (raw loss and accuracy bitwise equal to the reference)
        nulls = [row for row in rows if row["null"]]
        same_recal = [row for row in nulls
                      if row["record"]["recalibrated_loss"] == reference["recalibrated_loss"]
                      and row["record"]["recalibrated_accuracy"] == reference["recalibrated_accuracy"]]
        check(len(same_recal) == len(nulls),
              f"null ablations (raw bitwise = reference): {len(nulls)} events {[r['event'] for r in nulls]}; "
              f"their recalibrated values == recalibrated reference in {len(same_recal)} of {len(nulls)}")
    print(f"\nall checks passed: {checks_ok}")

    # ------------------------------------------------------------------ 1
    print("\n## 1. Rule: 'dead capacity' (plan, question 6)\n")
    print("Holds if zeroing all tiny-gain regrowths of first1 (group regrowths_tiny) costs < 0.5 pt AND\n"
          "< 20% of the cost of zeroing rgf1's gain-1 regrowths (group regrowths_floored), same seed and\n"
          "sequence. Evaluated separately for raw and recalibrated costs.\n")
    rule_rows = []
    rule_pass: dict[str, list[bool]] = {"raw": [], "recal": []}
    first1_costs: dict[str, list[float]] = {"raw": [], "recal": []}
    rgf1_costs: dict[str, list[float]] = {"raw": [], "recal": []}
    for seed in SEEDS:
        first1, rgf1 = runs.get(("first1", seed)), runs.get(("rgf1", seed))
        if first1 is None or rgf1 is None:
            print(f"seed {seed}: missing run, rule not evaluated")
            continue
        tiny, tiny_alias = resolve_group(first1["final_ablation"], "regrowths_tiny")
        floored, floored_alias = resolve_group(rgf1["final_ablation"], "regrowths_floored")
        if tiny is None or floored is None:
            print(f"seed {seed}: group missing (first1 regrowths_tiny {tiny is not None}, "
                  f"rgf1 regrowths_floored {floored is not None})")
            continue
        for mode, recalibrated in (("raw", False), ("recal", True)):
            tiny_cost = cost_pt(first1["final_ablation"]["reference"], tiny, recalibrated)
            floored_cost = cost_pt(rgf1["final_ablation"]["reference"], floored, recalibrated)
            tiny_loss = cost_loss(first1["final_ablation"]["reference"], tiny, recalibrated)
            floored_loss = cost_loss(rgf1["final_ablation"]["reference"], floored, recalibrated)
            ratio = tiny_cost / floored_cost if floored_cost != 0 else float("nan")
            passes = tiny_cost < 0.5 and tiny_cost < 0.2 * floored_cost
            rule_pass[mode].append(passes)
            first1_costs[mode].append(tiny_cost)
            rgf1_costs[mode].append(floored_cost)
            ref1 = first1["final_ablation"]["reference"]["recalibrated_accuracy" if recalibrated else "accuracy"]
            refr = rgf1["final_ablation"]["reference"]["recalibrated_accuracy" if recalibrated else "accuracy"]
            rule_rows.append([
                str(seed), mode,
                f"{100 * ref1:.2f} -> {100 * tiny['recalibrated_accuracy' if recalibrated else 'accuracy']:.2f}",
                f"{tiny_cost:+.2f} ({len(tiny['events'])} ev, {tiny['channels']} ch)",
                f"{tiny_loss:+.2e}",
                f"{100 * refr:.2f} -> {100 * floored['recalibrated_accuracy' if recalibrated else 'accuracy']:.2f}",
                f"{floored_cost:+.2f} ({len(floored['events'])} ev, {floored['channels']} ch)",
                f"{floored_loss:+.3f}",
                f"{0.2 * floored_cost:.2f}", f"{ratio:.4f}", "yes" if passes else "no",
            ])
        print(f"seed {seed}: first1 regrowths_tiny stored as {('same_as ' + tiny_alias) if tiny_alias else 'own entry'}; "
              f"rgf1 regrowths_floored stored as {('same_as ' + floored_alias) if floored_alias else 'own entry'}")
    print()
    print(table(["seed", "mode", "first1 acc ref -> ablated", "first1 tiny-regrowth cost pt", "first1 loss cost",
                 "rgf1 acc ref -> ablated", "rgf1 gain-1 regrowth cost pt", "rgf1 loss cost",
                 "20% of rgf1", "ratio", "rule holds"], rule_rows))
    for mode in ("raw", "recal"):
        print(f"\n{mode}: first1 tiny-regrowth cost {first1_costs[mode]} pt, mean {mean_sd(first1_costs[mode])};"
              f" rgf1 gain-1 regrowth cost mean {mean_sd(rgf1_costs[mode])};"
              f" rule holds in {sum(rule_pass[mode])} of {len(rule_pass[mode])} seeds")

    # ------------------------------------------------------------------ 2
    print("\n## 2. Per-event costs\n")
    print("Columns: event, layer, kind, channels, s*, gain at install (median |gamma|), at epoch 50: median |gamma|,\n"
          "median fan-out norm, dead fraction (beta/|gamma| < -3); cost raw / recal (pt), raw loss cost, recal pt per\n"
          "channel. 'null' = raw loss and accuracy bitwise equal to the reference.\n")
    for (arm, seed), rows in all_rows.items():
        print(f"\n### {arm} seed {seed} (final_test {100 * runs[(arm, seed)]['final_test']['accuracy']:.2f}%)")
        body = []
        for row in rows:
            body.append([
                str(row["event"]), LAYER_NAMES[row["layer"]], row["kind"], str(row["channels"]),
                f"{row['amplitude']:.4g}", fmt(row["gain_installed"], 3, False), fmt(row["gain_final"], 4, False),
                fmt(row["fan_out_final"], 4, False), fmt(row["dead_final"], 2, False),
                fmt(row["raw"]), fmt(row["recal"]), f"{row['raw_loss']:+.2e}",
                f"{row['recal'] / row['channels']:+.4f}", "null" if row["null"] else "",
            ])
        print(table(["ev", "layer", "kind", "ch", "s*", "gain inst", "gain 50", "fan-out 50", "dead 50",
                     "raw pt", "recal pt", "raw dloss", "recal pt/ch", ""], body))

    print("\n### Summary by kind and stage (sums of single-event costs; group cost where a group exists)\n")
    summary_rows = []
    for (arm, seed), rows in all_rows.items():
        ablation = runs[(arm, seed)]["final_ablation"]
        reference = ablation["reference"]
        for label, selector, group in (
            ("first installs", lambda r: r["kind"] == "first", "first_installs"),
            ("regrowths, stage 0", lambda r: r["kind"] != "first" and r["stage"] == 0, None),
            ("regrowths, stage 2 (only other stage grown)", lambda r: r["kind"] != "first" and r["stage"] != 0, None),
            ("all regrowths", lambda r: r["kind"] != "first", "regrowths"),
        ):
            members = [row for row in rows if selector(row)]
            if not members:
                summary_rows.append([arm, str(seed), label, "0", "0", "-", "-", "-", "-", "-", "-", "-"])
                continue
            channels = sum(row["channels"] for row in members)
            sum_raw = sum(row["raw"] for row in members)
            sum_recal = sum(row["recal"] for row in members)
            nulls = sum(row["null"] for row in members)
            above = sum(row["recal"] >= 0.1 for row in members)
            dead = sum((row["dead_final"] or 0) >= 0.5 for row in members)
            group_raw = group_recal = "-"
            if group is not None:
                resolved, _ = resolve_group(ablation, group)
                if resolved is not None:
                    group_raw = f"{cost_pt(reference, resolved, False):+.2f}"
                    group_recal = (f"{cost_pt(reference, resolved, True):+.2f} "
                                   f"({cost_pt(reference, resolved, True) / resolved['channels']:+.4f}/ch)")
            summary_rows.append([
                arm, str(seed), label, str(len(members)), str(channels), f"{sum_raw:+.2f}", f"{sum_recal:+.2f}",
                f"{sum_recal / channels:+.4f}", f"{nulls}/{above}/{dead}", group_raw, group_recal,
                ", ".join(f"{row['event']}:{row['recal']:+.2f}" for row in
                          sorted(members, key=lambda r: -r["recal"])[:3]),
            ])
    print(table(["arm", "seed", "events", "n", "ch", "sum raw pt", "sum recal pt", "sum recal pt/ch",
                 "null / recal>=0.1 / dead>=0.5 at ep50", "group raw pt", "group recal pt", "top 3 recal (event:pt)"],
                summary_rows))

    print("\n### Across seeds: group cost (pt), mean +- SD\n")
    across_rows = []
    for arm in ARMS:
        for group in GROUP_ORDER:
            raw_values, recal_values, per_channel, present = [], [], [], []
            for seed in SEEDS:
                run = runs.get((arm, seed))
                if run is None:
                    continue
                resolved, _ = resolve_group(run["final_ablation"], group)
                if resolved is None:
                    continue
                reference = run["final_ablation"]["reference"]
                raw_values.append(cost_pt(reference, resolved, False))
                recal_values.append(cost_pt(reference, resolved, True))
                per_channel.append(cost_pt(reference, resolved, True) / resolved["channels"])
                present.append(f"{len(resolved['events'])}ev/{resolved['channels']}ch")
            if not raw_values:
                continue
            across_rows.append([
                arm, group, " ; ".join(present),
                " / ".join(f"{v:+.2f}" for v in raw_values), mean_sd(raw_values),
                " / ".join(f"{v:+.2f}" for v in recal_values), mean_sd(recal_values),
                " / ".join(f"{v:+.4f}" for v in per_channel),
            ])
    print(table(["arm", "group", "size per seed", "raw pt s0/s1/s2", "raw mean +- SD", "recal pt s0/s1/s2",
                 "recal mean +- SD", "recal pt/ch s0/s1/s2"], across_rows))

    print("\n### Regrowths by order within their block (1 = the block's first regrowth), pooled over seeds\n")
    order_rows = []
    for arm in ARMS:
        buckets: dict[str, list[dict[str, Any]]] = {"1st": [], "2nd": [], "3rd": [], "4th+": []}
        for seed in SEEDS:
            seen: dict[int, int] = {}
            for row in all_rows.get((arm, seed), []):
                if row["kind"] == "first":
                    seen[row["layer"]] = 0
                    continue
                seen[row["layer"]] = seen.get(row["layer"], 0) + 1
                order = seen[row["layer"]]
                buckets[("1st", "2nd", "3rd")[order - 1] if order <= 3 else "4th+"].append(row)
        for label, members in buckets.items():
            if not members:
                continue
            recal = [row["recal"] for row in members]
            raw = [row["raw"] for row in members]
            order_rows.append([
                arm, label, str(len(members)),
                f"{np.median(raw):+.2f}", f"{np.median(recal):+.2f}",
                f"{min(recal):+.2f} to {max(recal):+.2f}",
                f"{np.median([row['recal'] / row['channels'] for row in members]):+.4f}",
                f"{np.median([row['fan_out_final'] for row in members]):.3f}",
                f"{np.median([row['gain_final'] for row in members]):.4f}",
            ])
    print(table(["arm", "order", "n", "median raw pt", "median recal pt", "recal range", "median recal pt/ch",
                 "median fan-out 50", "median gain 50"], order_rows))

    print("\n### Share of grown hidden channels per group (channels in group / all tracked channels)\n")
    share_rows = []
    for (arm, seed), rows in all_rows.items():
        total = sum(row["channels"] for row in rows)
        first = sum(row["channels"] for row in rows if row["kind"] == "first")
        share_rows.append([arm, str(seed), str(total), f"{first} ({100 * first / total:.1f}%)",
                           f"{total - first} ({100 * (total - first) / total:.1f}%)"])
    print(table(["arm", "seed", "grown channels", "first installs", "regrowths"], share_rows))

    print("\n### Non-additivity: group cost against the sum of its single-event costs (pt)\n")
    additivity_rows = []
    for (arm, seed), rows in all_rows.items():
        ablation = runs[(arm, seed)]["final_ablation"]
        reference = ablation["reference"]
        by_event = {row["event"]: row for row in rows}
        for group in ("first_installs", "regrowths"):
            resolved, _ = resolve_group(ablation, group)
            if resolved is None:
                continue
            additivity_rows.append([
                arm, str(seed), group,
                f"{sum(by_event[e]['raw'] for e in resolved['events']):+.2f}",
                f"{cost_pt(reference, resolved, False):+.2f}",
                f"{sum(by_event[e]['recal'] for e in resolved['events']):+.2f}",
                f"{cost_pt(reference, resolved, True):+.2f}",
            ])
    print(table(["arm", "seed", "group", "sum single raw", "group raw", "sum single recal", "group recal"],
                additivity_rows))

    print("\n### Liveness against cost, regrowths only (pooled per arm)\n")
    live_rows = []
    for arm in ARMS:
        pooled = [row for seed in SEEDS for row in all_rows.get((arm, seed), []) if row["kind"] != "first"]
        dead = [row for row in pooled if (row["dead_final"] or 0) >= 0.5]
        alive = [row for row in pooled if (row["dead_final"] or 0) < 0.5]
        live_rows.append([
            arm, str(len(pooled)), str(len(dead)),
            f"{max(abs(r['raw']) for r in dead):.2f} / {max(abs(r['recal']) for r in dead):.2f}" if dead else "-",
            str(sum(r["null"] for r in dead)),
            str(len(alive)),
            f"{np.median([r['recal'] for r in alive]):+.2f}" if alive else "-",
            f"{max((r['recal'] for r in alive), default=float('nan')):+.2f}" if alive else "-",
            f"{np.median([r['gain_final'] for r in alive]):.3f}" if alive else "-",
        ])
    print(table(["arm", "regrowths", "dead>=0.5 at ep50", "max |raw| / |recal| pt (dead)", "null (dead)",
                 "alive", "median recal pt (alive)", "max recal pt (alive)", "median gain 50 (alive)"], live_rows))

    # ------------------------------------------------------------------ 3
    print("\n## 3. Zeroing the first installs (group first_installs)\n")
    first_rows = []
    for arm in ARMS:
        raw_values, recal_values = [], []
        for seed in SEEDS:
            run = runs.get((arm, seed))
            if run is None:
                continue
            ablation = run["final_ablation"]
            reference = ablation["reference"]
            resolved, _ = resolve_group(ablation, "first_installs")
            rows = [row for row in all_rows[(arm, seed)] if row["kind"] == "first"]
            raw_values.append(cost_pt(reference, resolved, False))
            recal_values.append(cost_pt(reference, resolved, True))
            first_rows.append([
                arm, str(seed),
                ", ".join(f"{r['event']}:{LAYER_NAMES[r['layer']]}" for r in rows), str(resolved["channels"]),
                f"{100 * reference['accuracy']:.2f} -> {100 * resolved['accuracy']:.2f}",
                f"{raw_values[-1]:+.2f}",
                f"{100 * reference['recalibrated_accuracy']:.2f} -> {100 * resolved['recalibrated_accuracy']:.2f}",
                f"{recal_values[-1]:+.2f}", f"{recal_values[-1] / resolved['channels']:+.3f}",
                " ; ".join(f"{r['event']}: {r['raw']:+.2f}/{r['recal']:+.2f}" for r in rows),
                " ; ".join(f"{r['gain_installed']:.3g}->{r['gain_final']:.3g}" for r in rows),
            ])
        first_rows.append([arm, "mean", "", "", "", mean_sd(raw_values), "", mean_sd(recal_values), "", "", ""])
    print(table(["arm", "seed", "first installs (event:layer)", "ch", "raw acc ref -> abl", "raw pt",
                 "recal acc ref -> abl", "recal pt", "recal pt/ch", "single events raw/recal pt",
                 "gain install -> ep50"], first_rows))

    # ------------------------------------------------------------------ 4
    print("\n## 4. SGD gf1's gain-1 regrowths against Adam rgf1's (group regrowths_floored)\n")
    sgd_rows = []
    differences: dict[str, list[float]] = {"raw": [], "recal": []}
    for seed in SEEDS:
        sgd, rgf1 = runs.get(("SGD gf1", seed)), runs.get(("rgf1", seed))
        if sgd is None or rgf1 is None:
            print(f"seed {seed}: missing run")
            continue
        sgd_group, sgd_alias = resolve_group(sgd["final_ablation"], "regrowths_floored")
        rgf_group, _ = resolve_group(rgf1["final_ablation"], "regrowths_floored")
        row = [str(seed), f"{len(sgd_group['events'])}ev/{sgd_group['channels']}ch",
               f"{len(rgf_group['events'])}ev/{rgf_group['channels']}ch"]
        for mode, recalibrated in (("raw", False), ("recal", True)):
            sgd_cost = cost_pt(sgd["final_ablation"]["reference"], sgd_group, recalibrated)
            rgf_cost = cost_pt(rgf1["final_ablation"]["reference"], rgf_group, recalibrated)
            differences[mode].append(sgd_cost - rgf_cost)
            row += [f"{sgd_cost:+.2f}", f"{rgf_cost:+.2f}", f"{sgd_cost - rgf_cost:+.2f}",
                    f"{sgd_cost / rgf_cost:.2f}",
                    f"{sgd_cost / sgd_group['channels']:+.4f} / {rgf_cost / rgf_group['channels']:+.4f}"]
        sgd_rows.append(row)
        print(f"seed {seed}: SGD gf1 regrowths_floored stored as {('same_as ' + sgd_alias) if sgd_alias else 'own entry'}")
    print()
    print(table(["seed", "SGD gf1 size", "rgf1 size",
                 "raw SGD", "raw rgf1", "raw SGD-rgf1", "raw ratio", "raw pt/ch SGD / rgf1",
                 "recal SGD", "recal rgf1", "recal SGD-rgf1", "recal ratio", "recal pt/ch SGD / rgf1"], sgd_rows))
    for mode in ("raw", "recal"):
        print(f"{mode}: SGD gf1 - rgf1 = {mean_sd(differences[mode])} pt")
    print("\nFirst installs, SGD gf1 vs first1 (both floored at 1 at install) and rgf1 (tiny at install):")
    for seed in SEEDS:
        parts = []
        for arm in ARMS:
            run = runs.get((arm, seed))
            if run is None:
                continue
            resolved, _ = resolve_group(run["final_ablation"], "first_installs")
            reference = run["final_ablation"]["reference"]
            parts.append(f"{arm} {cost_pt(reference, resolved, False):+.2f}/{cost_pt(reference, resolved, True):+.2f}")
        print(f"  seed {seed} (raw/recal pt): " + " ; ".join(parts))

    # ------------------------------------------------------------------ 5
    print("\n## 5. The reference: raw = final_test, and the recalibration's own effect\n")
    reference_rows = []
    effects: dict[str, list[float]] = {arm: [] for arm in ARMS}
    for (arm, seed), run in runs.items():
        ablation = run["final_ablation"]
        reference = ablation["reference"]
        effect = 100 * (reference["recalibrated_accuracy"] - reference["accuracy"])
        effects[arm].append(effect)
        reference_rows.append([
            arm, str(seed), f"{100 * run['final_test']['accuracy']:.2f}", f"{run['final_test']['loss']:.5f}",
            "yes" if (reference["accuracy"] == run["final_test"]["accuracy"]
                      and reference["loss"] == run["final_test"]["loss"]) else "NO",
            "yes" if (ablation["check"]["accuracy"] == run["final_test"]["accuracy"]
                      and ablation["check"]["loss"] == run["final_test"]["loss"]) else "NO",
            f"{100 * reference['recalibrated_accuracy']:.2f}", f"{reference['recalibrated_loss']:.5f}",
            f"{effect:+.2f}", f"{reference['recalibrated_loss'] - reference['loss']:+.5f}",
            f"{ablation['seconds']:.0f}",
        ])
    print(table(["arm", "seed", "final_test %", "final_test loss", "raw ref == final_test", "check == final_test",
                 "recal ref %", "recal ref loss", "recal - raw pt", "recal - raw loss", "ablation s"],
                reference_rows))
    for arm in ARMS:
        print(f"{arm}: recalibration effect on the intact network {mean_sd(effects[arm])} pt")
    pooled = [value for arm in ARMS for value in effects[arm]]
    print(f"all 9: {mean_sd(pooled)} pt, range {min(pooled):+.2f} to {max(pooled):+.2f}")

    # ------------------------------------------------------------------ 6
    print("\n## 6. Context: final test accuracy on Adam V3's sequence (%)\n")
    context_rows = []
    for label, values in [(arm, [runs.get((arm, s)) for s in SEEDS]) for arm in ARMS] + \
                         [(label, [context.get((label, s)) for s in SEEDS]) for label in CONTEXT]:
        accuracies = [None if run is None else 100 * run["final_test"]["accuracy"] for run in values]
        context_rows.append([label] + [fmt(a, 2, False) for a in accuracies])
    print(table(["run", "seed 0", "seed 1", "seed 2"], context_rows))
    for left, right in (("first1", "gf1 (Adam, r3)"), ("rgf1", "gf1 (Adam, r3)"),
                        ("first1", "V3 (Adam, r2, source)"), ("rgf1", "V3 (Adam, r2, source)"),
                        ("SGD gf1", "SGD V3 (r3)"), ("SGD gf1", "SGD baseline (r3)")):
        differences_pt = []
        for seed in SEEDS:
            a = runs.get((left, seed))
            b = runs.get((right, seed)) or context.get((right, seed))
            if a is None or b is None:
                continue
            differences_pt.append(100 * (a["final_test"]["accuracy"] - b["final_test"]["accuracy"]))
        print(f"{left} - {right}: " + " / ".join(f"{d:+.2f}" for d in differences_pt)
              + f" (mean {mean_sd(differences_pt)}) pt")


if __name__ == "__main__":
    main()
