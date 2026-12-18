"""Independent verification of question 6 (dead capacity) of round 4.

Reads only the JSON files. Recomputes the plan's rule (raw and recalibrated),
per-event costs, first-install costs, SGD gf1 against rgf1, and the reference
checks of the final ablation.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar")
STAGE_B = ROOT / "round4" / "stageB"
ROUND2 = ROOT / "followup" / "results"
ROUND3 = ROOT / "round3" / "results"
SEEDS = (0, 1, 2)
LAYER_NAMES = ["S0B0", "S1B0", "S2B0", "S3B0", "S0B1", "S1B1", "S2B1", "S3B1"]
LAYER_STAGE = {0: 0, 1: 1, 2: 2, 3: 3, 4: 0, 5: 1, 6: 2, 7: 3}

ARMS = {
    "first1": "resnet18_adam_V3_eval_seed{s}_fgf1_replay-V3_lsall",
    "rgf1": "resnet18_adam_V3_eval_seed{s}_rgf1_replay-V3_lsall",
    "sgd_gf1": "resnet18_sgd_V3_eval_seed{s}_gf1_replay-adam-V3_lsall",
}
COMPARATORS = {
    "V3": (ROUND2, "resnet18_adam_V3_eval_seed{s}"),
    "gf1": (ROUND3, "resnet18_adam_V3_eval_seed{s}_gf1_replay-V3"),
    "baseline": (ROUND2, "resnet18_adam_baseline_eval_seed{s}_replay-V3"),
    "sgd_V3": (ROUND3, "resnet18_sgd_V3_eval_seed{s}_replay-adam-V3"),
    "sgd_baseline": (ROUND3, "resnet18_sgd_baseline_eval_seed{s}_replay-adam-V3"),
}


def load(directory: Path, name: str) -> dict[str, Any] | None:
    """Load one run's JSON, or None when it is missing."""
    path = directory / f"{name}.json"
    if not path.exists():
        return None
    with path.open() as handle:
        return json.load(handle)


def mean_sd(values: list[float]) -> str:
    """Mean +- sample SD (ddof 1) formatted in pt."""
    array = np.asarray(values, dtype=float)
    return f"{array.mean():+.2f} +- {array.std(ddof=1):.2f}"


def resolve_group(ablation: dict[str, Any], group: str) -> dict[str, Any] | None:
    """Group result, following a same_as entry."""
    groups = ablation["groups"]
    if group not in groups:
        return None
    entry = groups[group]
    if "same_as" in entry and entry["same_as"]:
        resolved = dict(groups[entry["same_as"]])
        resolved["resolved_from"] = entry["same_as"]
        if resolved["events"] != entry["events"]:
            raise RuntimeError(f"same_as events differ for {group}")
        return resolved
    return entry


def costs(reference: dict[str, Any], result: dict[str, Any]) -> tuple[float, float]:
    """Raw and recalibrated cost in pt (reference minus ablated accuracy)."""
    raw = 100.0 * (reference["accuracy"] - result["accuracy"])
    recal = 100.0 * (reference["recalibrated_accuracy"] - result["recalibrated_accuracy"])
    return raw, recal


def kind_of(growth: dict[str, Any], start: int) -> str:
    """Recompute the harness's kind label from the growth record."""
    if start == 0:
        return "first"
    if not growth.get("identity_init"):
        return "baseline"
    floor = growth.get("gain_floor")
    return "floored" if floor is not None and floor.get("raised", 0) > 0 else "tiny"


def main() -> None:
    """Print every recomputed number."""
    runs: dict[str, dict[int, dict[str, Any]]] = {arm: {} for arm in ARMS}
    for arm, pattern in ARMS.items():
        for seed in SEEDS:
            data = load(STAGE_B, pattern.format(s=seed))
            if data is None:
                print(f"MISSING {arm} seed {seed}")
                continue
            if data["run"] != pattern.format(s=seed):
                print(f"NAME MISMATCH {data['run']}")
            if data["config"]["seed"] != seed:
                print(f"SEED MISMATCH {arm} {seed} {data['config']['seed']}")
            runs[arm][seed] = data
    comparators = {}
    for key, (directory, pattern) in COMPARATORS.items():
        comparators[key] = {seed: load(directory, pattern.format(s=seed)) for seed in SEEDS}

    print("=== Config and status ===")
    for arm in ARMS:
        for seed in SEEDS:
            data = runs[arm][seed]
            config = data["config"]
            print(
                f"{arm} s{seed}: status={data['status']} opt={config['optimizer']} floor={config['identity_gain_floor']} "
                f"scope={config['gain_floor_scope']} force_from={config['force_from_run']} "
                f"rejected={data['rejected_events']} n_growth={len(data['growth'])} "
                f"keep={config['keep_optimizer_state']} recal_batches={data['final_ablation'].get('recalibration_batches')}"
            )

    print("\n=== Layer sequences vs Adam V3 (round 2) ===")
    for seed in SEEDS:
        source = [g["layer_index"] for g in comparators["V3"][seed]["growth"]]
        stage0 = sum(1 for layer in source if LAYER_STAGE[layer] == 0)
        print(f"seed {seed}: V3 sequence {source} stage0={stage0}")
        for arm in ARMS:
            sequence = [g["layer_index"] for g in runs[arm][seed]["growth"]]
            forced = [g.get("forced") for g in runs[arm][seed]["growth"]]
            print(f"   {arm}: equal={sequence == source} all_forced={all(forced)}")

    print("\n=== Reference and check ===")
    shifts = []
    for arm in ARMS:
        for seed in SEEDS:
            data = runs[arm][seed]
            ablation = data["final_ablation"]
            reference = ablation["reference"]
            final = data["final_test"]
            check = ablation["check"]
            ref_eq = reference["loss"] == final["loss"] and reference["accuracy"] == final["accuracy"]
            check_eq = check["loss"] == final["loss"] and check["accuracy"] == final["accuracy"]
            shift = 100.0 * (reference["recalibrated_accuracy"] - reference["accuracy"])
            loss_shift = reference["recalibrated_loss"] - reference["loss"]
            shifts.append(shift)
            print(
                f"{arm} s{seed}: final_test acc={100*final['accuracy']:.2f} ref==final {ref_eq} check==final {check_eq} "
                f"recal_ref={100*reference['recalibrated_accuracy']:.2f} recal-raw={shift:+.2f} pt loss {loss_shift:+.5f}"
            )
    print(f"all 9 recal-raw: {mean_sd(shifts)} range {min(shifts):+.2f}..{max(shifts):+.2f}")

    print("\n=== Group membership recomputed ===")
    group_data: dict[str, dict[int, dict[str, Any]]] = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for seed in SEEDS:
            data = runs[arm][seed]
            ablation = data["final_ablation"]
            kinds = {}
            for entry in ablation["events"]:
                event = entry["events"][0]
                growth = data["growth"][event]
                start = growth["channel_range"][0]
                kinds[event] = kind_of(growth, start)
            recomputed = {
                "first_installs": sorted(e for e, k in kinds.items() if k == "first"),
                "regrowths": sorted(e for e, k in kinds.items() if k != "first"),
                "regrowths_tiny": sorted(e for e, k in kinds.items() if k == "tiny"),
                "regrowths_floored": sorted(e for e, k in kinds.items() if k == "floored"),
                "regrowths_baseline": sorted(e for e, k in kinds.items() if k == "baseline"),
            }
            recorded = {g: sorted(v["events"]) for g, v in ablation["groups"].items()}
            match = all(recorded.get(g, []) == v for g, v in recomputed.items() if v) and all(
                recomputed[g] == v for g, v in recorded.items()
            )
            tracked = sorted(entry["events"][0] for entry in ablation["events"])
            print(
                f"{arm} s{seed}: tracked={len(tracked)} (all 20: {tracked == list(range(20))}) groups recorded "
                f"{ {g: (len(v['events']), v.get('same_as')) for g, v in ablation['groups'].items()} } match={match}"
            )
            # partial raising check
            partial = []
            for event, k in kinds.items():
                growth = data["growth"][event]
                floor = growth.get("gain_floor") or {}
                added = growth["channel_range"][1] - growth["channel_range"][0]
                if k == "floored" and floor.get("raised") != added:
                    partial.append((event, floor.get("raised"), added))
            if partial:
                print(f"   partially raised floored events: {partial}")
            group_data[arm][seed] = {"kinds": kinds}

    print("\n=== Q6.1 rule ===")
    rule_rows = []
    for seed in SEEDS:
        first1 = runs["first1"][seed]["final_ablation"]
        rgf1 = runs["rgf1"][seed]["final_ablation"]
        tiny = resolve_group(first1, "regrowths_tiny")
        floored = resolve_group(rgf1, "regrowths_floored")
        if tiny is None or floored is None:
            print(f"seed {seed}: group missing tiny={tiny is None} floored={floored is None}")
            continue
        tiny_raw, tiny_recal = costs(first1["reference"], tiny)
        floored_raw, floored_recal = costs(rgf1["reference"], floored)
        rule_rows.append((tiny_raw, tiny_recal, floored_raw, floored_recal))
        for mode, numerator, denominator in (("raw", tiny_raw, floored_raw), ("recal", tiny_recal, floored_recal)):
            holds = numerator < 0.5 and (denominator > 0 and numerator < 0.2 * denominator)
            print(
                f"seed {seed} {mode}: first1 tiny ({len(tiny['events'])} ev, {tiny['channels']} ch, same_as {tiny.get('resolved_from')}) "
                f"cost {numerator:+.2f}; rgf1 floored ({len(floored['events'])} ev, {floored['channels']} ch, same_as {floored.get('resolved_from')}) "
                f"cost {denominator:+.2f}; 20% = {0.2*denominator:.2f}; ratio {numerator/denominator:.4f}; holds={holds}"
            )
        print(
            f"   acc first1 raw {100*first1['reference']['accuracy']:.2f}->{100*tiny['accuracy']:.2f} "
            f"recal {100*first1['reference']['recalibrated_accuracy']:.2f}->{100*tiny['recalibrated_accuracy']:.2f}; "
            f"loss change raw {tiny['loss']-first1['reference']['loss']:+.2e}"
        )
        print(
            f"   acc rgf1 raw {100*rgf1['reference']['accuracy']:.2f}->{100*floored['accuracy']:.2f} "
            f"recal {100*rgf1['reference']['recalibrated_accuracy']:.2f}->{100*floored['recalibrated_accuracy']:.2f}"
        )
    columns = list(zip(*rule_rows))
    for label, column in zip(("first1 tiny raw", "first1 tiny recal", "rgf1 floored raw", "rgf1 floored recal"), columns):
        print(f"{label}: {mean_sd(list(column))}")

    print("\n=== Q6.2 per-event costs ===")
    order_costs: dict[str, dict[str, list[tuple[float, float]]]] = {arm: {} for arm in ARMS}
    group_vs_sum = {}
    for arm in ARMS:
        for seed in SEEDS:
            data = runs[arm][seed]
            ablation = data["final_ablation"]
            reference = ablation["reference"]
            final_channels = {c["event"]: c for c in data["epochs"][-1]["channels"]}
            block_count: dict[int, int] = {}
            stage_sum: dict[int, list[float]] = {}
            rows = []
            for entry in sorted(ablation["events"], key=lambda e: e["events"][0]):
                event = entry["events"][0]
                growth = data["growth"][event]
                layer = growth["layer_index"]
                start, end = growth["channel_range"]
                raw, recal = costs(reference, entry)
                kind = group_data[arm][seed]["kinds"][event]
                if kind != "first":
                    block_count[layer] = block_count.get(layer, 0) + 1
                    order = block_count[layer]
                    order_label = str(order) if order <= 3 else "4+"
                    order_costs[arm].setdefault(order_label, []).append((recal, recal / entry["channels"]))
                    stage_sum.setdefault(LAYER_STAGE[layer], [0.0, 0])
                    stage_sum[LAYER_STAGE[layer]][0] += recal
                    stage_sum[LAYER_STAGE[layer]][1] += entry["channels"]
                exact_raw = entry["loss"] == reference["loss"] and entry["accuracy"] == reference["accuracy"]
                exact_recal = (
                    entry["recalibrated_loss"] == reference["recalibrated_loss"]
                    and entry["recalibrated_accuracy"] == reference["recalibrated_accuracy"]
                )
                install = growth["channels_installed"]
                final_state = final_channels.get(event, {})
                rows.append(
                    (event, LAYER_NAMES[layer], kind, entry["channels"], end - start, raw, recal,
                     recal / entry["channels"], exact_raw, exact_recal, install.get("gain_new"),
                     final_state.get("gain_new"), final_state.get("dead_fraction_new"))
                )
            print(f"-- {arm} seed {seed} (ref raw {100*reference['accuracy']:.2f}, recal {100*reference['recalibrated_accuracy']:.2f})")
            for row in rows:
                print(
                    f"   e{row[0]:2d} {row[1]} {row[2]:8s} ch={row[3]} ({row[4]}) raw {row[5]:+6.2f} recal {row[6]:+6.2f} "
                    f"pt/ch {row[7]:+.4f} null_raw={row[8]} null_recal={row[9]} gain@install {row[10]:.4f} "
                    f"gain@50 {row[11]:.4f} dead@50 {row[12]:.3f}"
                )
            regrowth_rows = [row for row in rows if row[2] != "first"]
            first_rows = [row for row in rows if row[2] == "first"]
            print(
                f"   regrowths: n={len(regrowth_rows)} dead(>=0.5)={sum(1 for r in regrowth_rows if r[12] >= 0.5)} "
                f"null_raw={sum(1 for r in regrowth_rows if r[8])} null_both={sum(1 for r in regrowth_rows if r[8] and r[9])} "
                f"max|raw|={max(abs(r[5]) for r in regrowth_rows):.2f} max|recal|={max(abs(r[6]) for r in regrowth_rows):.2f} "
                f"sum recal={sum(r[6] for r in regrowth_rows):.2f} sum raw={sum(r[5] for r in regrowth_rows):.2f}"
            )
            print(f"   first installs: {[(r[0], r[1], round(r[5], 2), round(r[6], 2), round(r[7], 3)) for r in first_rows]}")
            print(
                "   stage sums (recal, pt/ch): "
                + ", ".join(f"stage {k}: {v[0]:.2f} ({v[0]/v[1]:.3f}, {v[1]} ch)" for k, v in sorted(stage_sum.items()))
            )
            for group in ("regrowths_floored", "regrowths_tiny", "first_installs"):
                resolved = resolve_group(ablation, group)
                if resolved is None:
                    continue
                g_raw, g_recal = costs(reference, resolved)
                members = [row for row in rows if row[0] in resolved["events"]]
                print(
                    f"   group {group}: raw {g_raw:+.2f} recal {g_recal:+.2f} | sum singles raw {sum(r[5] for r in members):+.2f} "
                    f"recal {sum(r[6] for r in members):+.2f}"
                )
    print("-- pooled median by regrowth order (recal pt; pt/ch)")
    for arm in ARMS:
        for order in ("1", "2", "3", "4+"):
            values = order_costs[arm].get(order, [])
            if values:
                print(
                    f"   {arm} order {order}: n={len(values)} median {statistics.median(v[0] for v in values):+.2f} "
                    f"pt/ch {statistics.median(v[1] for v in values):.4f}"
                )

    print("\n=== Q6.3 first installs ===")
    for arm in ARMS:
        raws, recals = [], []
        for seed in SEEDS:
            ablation = runs[arm][seed]["final_ablation"]
            group = resolve_group(ablation, "first_installs")
            raw, recal = costs(ablation["reference"], group)
            raws.append(raw)
            recals.append(recal)
            print(
                f"{arm} s{seed}: events {group['events']} ch {group['channels']} raw {raw:+.2f} (ablated acc {100*group['accuracy']:.2f}) "
                f"recal {recal:+.2f} pt/ch {recal/group['channels']:.2f}"
            )
        print(f"   {arm}: raw {mean_sd(raws)} recal {mean_sd(recals)}")
    for seed in SEEDS:
        data = runs["rgf1"][seed]
        install = data["growth"][0]["channels_installed"]["gain_new"]
        final = [c for c in data["epochs"][-1]["channels"] if c["event"] == 0][0]["gain_new"]
        print(f"rgf1 s{seed} S0B0 first install gain {install:.3f} -> {final:.3f} at epoch 50")

    print("\n=== Q6.4 SGD gf1 vs rgf1 (floored regrowths) ===")
    raw_diff, recal_diff = [], []
    for seed in SEEDS:
        sgd = runs["sgd_gf1"][seed]["final_ablation"]
        adam = runs["rgf1"][seed]["final_ablation"]
        sgd_group = resolve_group(sgd, "regrowths_floored")
        adam_group = resolve_group(adam, "regrowths_floored")
        s_raw, s_recal = costs(sgd["reference"], sgd_group)
        a_raw, a_recal = costs(adam["reference"], adam_group)
        raw_diff.append(s_raw - a_raw)
        recal_diff.append(s_recal - a_recal)
        print(
            f"s{seed}: SGD ({sgd_group['channels']} ch, same_as {sgd_group.get('resolved_from')}) raw {s_raw:+.2f} recal {s_recal:+.2f} "
            f"pt/ch {s_recal/sgd_group['channels']:.3f} | rgf1 ({adam_group['channels']} ch) raw {a_raw:+.2f} recal {a_recal:+.2f} "
            f"pt/ch {a_recal/adam_group['channels']:.3f} | diff raw {s_raw-a_raw:+.2f} recal {s_recal-a_recal:+.2f} ratio {s_recal/a_recal:.2f}"
        )
    print(f"diff raw {mean_sd(raw_diff)} recal {mean_sd(recal_diff)}")
    sgd_raws = [costs(runs['sgd_gf1'][s]['final_ablation']['reference'], resolve_group(runs['sgd_gf1'][s]['final_ablation'], 'regrowths_floored')) for s in SEEDS]
    print(f"SGD floored raw {mean_sd([c[0] for c in sgd_raws])} recal {mean_sd([c[1] for c in sgd_raws])}")

    print("\n=== Context: final test ===")
    for key in ("first1", "rgf1", "sgd_gf1"):
        print(f"{key}: {[round(100*runs[key][s]['final_test']['accuracy'], 2) for s in SEEDS]}")
    for key in COMPARATORS:
        values = []
        for seed in SEEDS:
            data = comparators[key][seed]
            values.append(None if data is None else round(100 * data["final_test"]["accuracy"], 2))
        abl = [None if comparators[key][s] is None else ("final_ablation" in comparators[key][s]) for s in SEEDS]
        print(f"{key}: {values} has_final_ablation={abl}")
    for arm in ("first1", "rgf1"):
        diffs = [100 * (runs[arm][s]["final_test"]["accuracy"] - comparators["gf1"][s]["final_test"]["accuracy"]) for s in SEEDS]
        print(f"{arm} - gf1: {[round(d, 2) for d in diffs]} {mean_sd(diffs)}")

    print("\n=== Install gains of first1 regrowths (how tiny are they?) ===")
    for seed in SEEDS:
        data = runs["first1"][seed]
        gains = [data["growth"][e]["channels_installed"]["gain_new"] for e, k in group_data["first1"][seed]["kinds"].items() if k == "tiny"]
        print(f"first1 s{seed}: regrowth install gain median {np.median(gains):.4f} max {max(gains):.4f} min {min(gains):.4f}")
        data = runs["rgf1"][seed]
        dead = [c for c in data["epochs"][-1]["channels"] if group_data["rgf1"][seed]["kinds"][c["event"]] == "floored" and c["dead_fraction_new"] >= 0.5]
        print(f"rgf1 s{seed}: floored regrowths dead at 50: {len(dead)}")
        data = runs["sgd_gf1"][seed]
        dead = [c for c in data["epochs"][-1]["channels"] if group_data["sgd_gf1"][seed]["kinds"][c["event"]] == "floored" and c["dead_fraction_new"] >= 0.5]
        print(f"sgd_gf1 s{seed}: floored regrowths dead at 50: {len(dead)}")


if __name__ == "__main__":
    main()


def extra_checks() -> None:
    """Additivity, per-channel ratio and monotonicity checks on the analyst's derived claims."""
    print("\n=== Extra: additivity and ratios ===")
    for arm in ARMS:
        for seed in SEEDS:
            data = load(STAGE_B, ARMS[arm].format(s=seed))
            ablation = data["final_ablation"]
            reference = ablation["reference"]
            singles = {entry["events"][0]: costs(reference, entry) for entry in ablation["events"]}
            for group in ("first_installs", "regrowths"):
                resolved = resolve_group(ablation, group)
                g_raw, g_recal = costs(reference, resolved)
                s_raw = sum(singles[e][0] for e in resolved["events"])
                s_recal = sum(singles[e][1] for e in resolved["events"])
                print(
                    f"{arm} s{seed} {group}: raw group {g_raw:+.2f} sum {s_raw:+.2f} (sum>group {s_raw > g_raw}); "
                    f"recal group {g_recal:+.2f} sum {s_recal:+.2f} group/sum {g_recal / s_recal if s_recal else float('nan'):.2f}"
                )
            first = resolve_group(ablation, "first_installs")
            print(f"   event 0 alone recal {singles[0][1]:+.2f} vs first_installs group recal {costs(reference, first)[1]:+.2f}")
    for seed in SEEDS:
        sgd = load(STAGE_B, ARMS["sgd_gf1"].format(s=seed))["final_ablation"]
        adam = load(STAGE_B, ARMS["rgf1"].format(s=seed))["final_ablation"]
        sg = resolve_group(sgd, "regrowths_floored")
        ag = resolve_group(adam, "regrowths_floored")
        s_pc = costs(sgd["reference"], sg)[1] / sg["channels"]
        a_pc = costs(adam["reference"], ag)[1] / ag["channels"]
        print(f"s{seed}: recal pt/ch SGD {s_pc:.5f} rgf1 {a_pc:.5f} ratio {s_pc / a_pc:.3f}")


extra_checks()
