#!/usr/bin/env python
"""Round 4, question 3 (first install against regrowths): early look from the A2 probes.

Reads the round-4 stage-A probes (Adam, layer 0 forced at events 0-3, stopped
after epoch 8) for the arms V3, fgf0.2, fgf0.3, fgf0.5, fgf0.7, fgf1, rgf1 and
gf1, and, for context only, the full runs on V3's sequence from rounds 2 and 3
(V3, gf1_replay-V3, rgf0.2_replay-V3, baseline_replay-V3). Prints:

0. data checks (status, forced layers, floors applied as specified, the
   equalities that must hold between arms);
1. the event-0 install per arm and seed (floor raised or not, by how much);
2. the score lead at events 0-3 and the count of events 1-3 with lead > 1;
3. the first-install channels' gain at install and at epochs 4, 6, 8;
4. each regrowth's gain at install, at the next records and after the next growth;
5. train loss and test accuracy at epoch 8;
6. lead against the first-install floor F and against the measured first-install gain;
7. the 2x2 (first install tiny/1 x regrowths tiny/1) factor decomposition at events 1-3;
8. context: score-lead counts over events 1-19 of the full runs on V3's sequence;
9. the plan's question-3 rule, as far as events 1-3 can say;
S. supplementary: realised leads (eval and train mode) at events 1-3.

Score lead = max first-order improvement over stage 0 (layers 0, 4) / max over
layers {1, 2, 3, 5, 6, 7}. Realised lead = the same ratio with line-search drops
(loss_before - loss_best; train mode uses loss_best_train_installed).
Only the JSON files are used for numbers.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

EVIDENCE = Path("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar")
STAGE_A = EVIDENCE / "round4" / "stageA"
ROUND2 = EVIDENCE / "followup" / "results"
ROUND3 = EVIDENCE / "round3" / "results"

SEEDS: tuple[int, ...] = (0, 1, 2)
STAGE0: tuple[int, ...] = (0, 4)
OTHERS: tuple[int, ...] = (1, 2, 3, 5, 6, 7)

# label, run-name template, first-install floor, regrowth floor
ARMS: list[tuple[str, str, float | None, float | None]] = [
    ("V3", "resnet18_adam_V3_eval_seed{seed}_forced_lsall_stop8", None, None),
    ("fgf0.2", "resnet18_adam_V3_eval_seed{seed}_fgf0.2_forced_lsall_stop8", 0.2, None),
    ("fgf0.3", "resnet18_adam_V3_eval_seed{seed}_fgf0.3_forced_lsall_stop8", 0.3, None),
    ("fgf0.5", "resnet18_adam_V3_eval_seed{seed}_fgf0.5_forced_lsall_stop8", 0.5, None),
    ("fgf0.7", "resnet18_adam_V3_eval_seed{seed}_fgf0.7_forced_lsall_stop8", 0.7, None),
    ("fgf1", "resnet18_adam_V3_eval_seed{seed}_fgf1_forced_lsall_stop8", 1.0, None),
    ("rgf1", "resnet18_adam_V3_eval_seed{seed}_rgf1_forced_lsall_stop8", None, 1.0),
    ("gf1", "resnet18_adam_V3_eval_seed{seed}_gf1_forced_lsall_stop8", 1.0, 1.0),
]
FIRST_INSTALL_SERIES = ["V3", "fgf0.2", "fgf0.3", "fgf0.5", "fgf0.7", "fgf1"]

CONTEXT_RUNS: list[tuple[str, Path, str]] = [
    ("V3 (round 2)", ROUND2, "resnet18_adam_V3_eval_seed{seed}"),
    ("gf1_replay-V3 (round 3)", ROUND3, "resnet18_adam_V3_eval_seed{seed}_gf1_replay-V3"),
    ("rgf0.2_replay-V3 (round 3)", ROUND3, "resnet18_adam_V3_eval_seed{seed}_rgf0.2_replay-V3"),
    ("baseline_replay-V3 (round 2)", ROUND2, "resnet18_adam_baseline_eval_seed{seed}_replay-V3"),
]


def load_json(path: Path) -> dict[str, Any] | None:
    """The parsed JSON file, or None if it does not exist."""
    if not path.exists():
        return None
    with path.open() as handle:
        return json.load(handle)


def score_lead(growth: dict[str, Any]) -> float:
    """Best stage-0 first-order improvement over the best one outside stage 0."""
    improvements = growth["first_order_improvements"]
    return max(improvements[i] for i in STAGE0) / max(improvements[i] for i in OTHERS)


def realised_lead(growth: dict[str, Any], mode: str) -> float | None:
    """Best stage-0 line-search drop over the best drop outside stage 0 (None if undefined)."""
    search = growth.get("line_search_all")
    if search is None:
        return None
    before = search[f"loss_before_{mode}"]
    best = search["loss_best_eval"] if mode == "eval" else search["loss_best_train_installed"]
    if any(value is None for value in best):
        return None
    drops = [before - value for value in best]
    stage0 = max(drops[i] for i in STAGE0)
    others = max(drops[i] for i in OTHERS)
    if others <= 0:
        return None
    return stage0 / others


def epoch_record(run: dict[str, Any], epoch: int) -> dict[str, Any] | None:
    """The end-of-epoch record of ``epoch`` (before that epoch's growth), or None."""
    for record in run["epochs"]:
        if record["epoch"] == epoch:
            return record
    return None


def channel_entry(entries: list[dict[str, Any]] | None, event: int) -> dict[str, Any] | None:
    """The channel-state entry of growth event ``event`` in a list of entries."""
    for entry in entries or []:
        if entry.get("event") == event:
            return entry
    return None


def fmt(value: float | None, digits: int = 3) -> str:
    """A number with ``digits`` decimals, or '-' when missing."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "-"
    return f"{value:.{digits}f}"


def fmt_gain(value: float | None) -> str:
    """A gain, with enough significant digits for tiny values."""
    if value is None:
        return "-"
    return f"{value:.4f}" if value >= 0.01 else f"{value:.2e}"


def table(header: list[str], rows: list[list[str]]) -> str:
    """A fixed-width text table."""
    widths = [max(len(str(cell)) for cell in column) for column in zip(header, *rows)]
    lines = ["  ".join(str(cell).rjust(width) for cell, width in zip(header, widths))]
    lines.append("  ".join("-" * width for width in widths))
    for row in rows:
        lines.append("  ".join(str(cell).rjust(width) for cell, width in zip(row, widths)))
    return "\n".join(lines)


def main() -> None:
    """Run every section and print it."""
    runs: dict[tuple[str, int], dict[str, Any]] = {}
    missing: list[str] = []
    for label, template, _first, _regrowth in ARMS:
        for seed in SEEDS:
            name = template.format(seed=seed)
            run = load_json(STAGE_A / f"{name}.json")
            if run is None:
                missing.append(name)
            else:
                runs[(label, seed)] = run

    print("Round 4, question 3: first install against regrowths, early look from A2 (events 0-3)")
    print("=" * 88)
    print(f"stage-A directory: {STAGE_A}")
    print(f"runs found: {len(runs)} of {len(ARMS) * len(SEEDS)}; missing: {missing or 'none'}")

    # ------------------------------------------------------------------ 0. checks
    print("\n0. Data checks")
    problems: list[str] = []
    for (label, seed), run in sorted(runs.items(), key=lambda item: (item[0][1], item[0][0])):
        first_floor = next(arm[2] for arm in ARMS if arm[0] == label)
        regrowth_floor = next(arm[3] for arm in ARMS if arm[0] == label)
        tag = f"{label} seed {seed}"
        if run.get("status") != "stopped" or run.get("stopped_after_epoch") != 8:
            problems.append(f"{tag}: status {run.get('status')} stopped_after_epoch {run.get('stopped_after_epoch')}")
        growth = run["growth"]
        if [g["epoch"] for g in growth] != [2, 4, 6, 8]:
            problems.append(f"{tag}: growth epochs {[g['epoch'] for g in growth]}")
        if [g["layer_index"] for g in growth] != [0, 0, 0, 0] or not all(g["forced"] for g in growth):
            problems.append(f"{tag}: layers {[g['layer_index'] for g in growth]}")
        if any(g["rejected"] for g in growth):
            problems.append(f"{tag}: a rejected event")
        if [e["epoch"] for e in run["epochs"]] != list(range(1, 9)):
            problems.append(f"{tag}: epoch records {[e['epoch'] for e in run['epochs']]}")
        if "line_search_all" not in growth[0]:
            problems.append(f"{tag}: no line_search_all")
        for event, g in enumerate(growth):
            floor = g.get("gain_floor")
            expected = first_floor if event == 0 else regrowth_floor
            raised = 0 if floor is None else floor["raised"]
            if expected is None and raised != 0:
                problems.append(f"{tag} event {event}: floor raised {raised} channels, none expected")
            if expected is not None and (floor is None or floor["floor"] != expected or raised == 0):
                problems.append(f"{tag} event {event}: floor {floor}, expected {expected}")
            installed = g["channels_installed"]["gain_new"]
            if expected is not None and installed < expected * (1 - 1e-6):
                problems.append(f"{tag} event {event}: installed median gain {installed} below the floor {expected}")
    print("  status stopped after epoch 8, growth at epochs 2/4/6/8 into layer 0 (forced), none rejected,")
    print("  epoch records 1-8, floors applied exactly where the arm specifies (raised > 0) and nowhere else:")
    print("  " + ("all pass" if not problems else "PROBLEMS:\n    " + "\n    ".join(problems)))

    # Equalities that must hold: event 0 scores equal across arms; event 1 scores
    # equal for (V3, rgf1) and (fgf1, gf1).
    equal_lines = []
    for seed in SEEDS:
        reference = runs.get(("V3", seed))
        if reference is None:
            continue
        same0 = [label for label, *_ in ARMS if (label, seed) in runs
                 and runs[(label, seed)]["growth"][0]["first_order_improvements"]
                 == reference["growth"][0]["first_order_improvements"]]
        pair_a = (("rgf1", seed) in runs and runs[("rgf1", seed)]["growth"][1]["first_order_improvements"]
                  == reference["growth"][1]["first_order_improvements"])
        pair_b = (("fgf1", seed) in runs and ("gf1", seed) in runs
                  and runs[("fgf1", seed)]["growth"][1]["first_order_improvements"]
                  == runs[("gf1", seed)]["growth"][1]["first_order_improvements"])
        equal_lines.append(
            f"  seed {seed}: event-0 improvements bit-equal to V3 in {len(same0)} of {len(ARMS)} arms; "
            f"event 1 rgf1 == V3: {pair_a}; event 1 fgf1 == gf1: {pair_b}"
        )
    print("\n".join(equal_lines))

    # The probes' first four events against their full-run twins (same scores).
    twin_lines = []
    for label, directory, template in [("V3", ROUND2, "resnet18_adam_V3_eval_seed{seed}"),
                                       ("gf1", ROUND3, "resnet18_adam_V3_eval_seed{seed}_gf1_replay-V3")]:
        for seed in SEEDS:
            twin = load_json(directory / f"{template.format(seed=seed)}.json")
            probe = runs.get((label, seed))
            if twin is None or probe is None:
                twin_lines.append(f"  {label} seed {seed}: twin or probe missing")
                continue
            equal = all(probe["growth"][k]["first_order_improvements"] == twin["growth"][k]["first_order_improvements"]
                        for k in range(4))
            twin_lines.append(f"  {label} probe seed {seed} vs {template.format(seed=seed)}: "
                              f"events 0-3 improvements bit-equal: {equal}")
    print("\n".join(twin_lines))

    # ------------------------------------------------------------------ 1. event 0
    print("\n1. Event-0 install (first install of Stage 0 Block 0, 32 channels, epoch 2)")
    print("   pre-floor median gain = V3's channels_installed.gain_new of the same seed (all arms are")
    print("   identical up to the floor); factor = F/|gamma| per channel, clamped at 1 (median, min-max).")
    rows = []
    for label, _template, first_floor, _regrowth in ARMS:
        for seed in SEEDS:
            run = runs.get((label, seed))
            if run is None:
                rows.append([label, str(seed)] + ["missing"] * 6)
                continue
            g0 = run["growth"][0]
            pre = runs[("V3", seed)]["growth"][0]["channels_installed"]["gain_new"] if ("V3", seed) in runs else None
            floor = g0.get("gain_floor")
            raised = "-" if floor is None else f"{floor['raised']}/32"
            factor = "-" if floor is None or floor["raised"] == 0 else (
                f"{floor['factor_median']:.2f} ({floor['factor_min']:.2f}-{floor['factor_max']:.2f})")
            installed = g0["channels_installed"]
            rows.append([label, str(seed), fmt(g0["amplitude"], 2), fmt_gain(pre), raised, factor,
                         fmt_gain(installed["gain_new"]), fmt_gain(installed["fan_out_new"])])
    print(table(["arm", "seed", "s*", "pre-floor gain", "raised", "factor med (min-max)",
                 "installed gain", "installed fan-out"], rows))

    # ------------------------------------------------------------------ 2. leads
    print("\n2. Score lead (stage 0 / best outside) at events 0-3, and events 1-3 with lead > 1")
    leads: dict[tuple[str, int], list[float]] = {}
    rows = []
    for label, *_ in ARMS:
        for seed in SEEDS:
            run = runs.get((label, seed))
            if run is None:
                rows.append([label, str(seed)] + ["missing"] * 6)
                continue
            values = [score_lead(g) for g in run["growth"]]
            leads[(label, seed)] = values
            best_outside = []
            for g in run["growth"][1:]:
                improvements = g["first_order_improvements"]
                best_outside.append(str(max(OTHERS, key=lambda i: improvements[i])))
            rows.append([label, str(seed)] + [fmt(v) for v in values]
                        + [f"{sum(v > 1 for v in values[1:4])}/3", ",".join(best_outside)])
    print(table(["arm", "seed", "L0", "L1", "L2", "L3", "#L>1 (1-3)", "best-outside layer (1-3)"], rows))

    # ------------------------------------------------------------------ 3. first-install gain
    print("\n3. First-install (event 0) channels: median |gamma| at install and in the epoch records")
    print("   (epoch e's record is taken before that epoch's growth; epoch 4/6/8 = just before events 1/2/3)")
    first_gain: dict[tuple[str, int], dict[int, float]] = {}
    rows = []
    for label, *_ in ARMS:
        for seed in SEEDS:
            run = runs.get((label, seed))
            if run is None:
                continue
            values = {0: run["growth"][0]["channels_installed"]["gain_new"]}
            for epoch in (3, 4, 5, 6, 7, 8):
                entry = channel_entry(epoch_record(run, epoch)["channels"], 0)
                values[epoch] = None if entry is None else entry["gain_new"]
            after3 = channel_entry(run["growth"][3]["channels_after_growth"], 0)
            first_gain[(label, seed)] = values
            dead8 = channel_entry(epoch_record(run, 8)["channels"], 0)["dead_fraction_new"]
            rows.append([label, str(seed), fmt_gain(values[0])] + [fmt_gain(values[e]) for e in (3, 4, 5, 6, 7, 8)]
                        + [fmt_gain(after3["gain_new"]), fmt(dead8, 2)])
    print(table(["arm", "seed", "install", "ep3", "ep4", "ep5", "ep6", "ep7", "ep8", "after ev3", "dead@8"], rows))

    # ------------------------------------------------------------------ 4. regrowths
    print("\n4. Regrowths (events 1-3, 32 channels each into Stage 0 Block 0): median |gamma|")
    print("   install = growth[k].channels_installed (after any floor); +1 = next epoch record;")
    print("   +2 = record before the next growth; after next = growth[k+1].channels_after_growth;")
    print("   dead = fraction of the regrowth's channels with beta/|gamma| < -3")
    rows = []
    for label, *_ in ARMS:
        for seed in SEEDS:
            run = runs.get((label, seed))
            if run is None:
                continue
            for event in (1, 2, 3):
                g = run["growth"][event]
                install_epoch = g["epoch"]
                installed = g["channels_installed"]
                floor = g.get("gain_floor")
                factor = "-" if floor is None or floor["raised"] == 0 else f"{floor['factor_median']:.1f}"
                cells = [label, str(seed), str(event), fmt(g["amplitude"], 3), factor,
                         fmt_gain(installed["gain_new"]), fmt_gain(installed["fan_out_new"])]
                for offset in (1, 2):
                    record = epoch_record(run, install_epoch + offset)
                    entry = None if record is None else channel_entry(record["channels"], event)
                    cells += [fmt_gain(None if entry is None else entry["gain_new"]),
                              fmt(None if entry is None else entry["dead_fraction_new"], 2)]
                if event + 1 < len(run["growth"]):
                    entry = channel_entry(run["growth"][event + 1]["channels_after_growth"], event)
                    cells += [fmt_gain(entry["gain_new"]), fmt_gain(entry["fan_out_new"]),
                              fmt(entry["dead_fraction_new"], 2)]
                else:
                    cells += ["-", "-", "-"]
                rows.append(cells)
    print(table(["arm", "seed", "ev", "s*", "floor factor", "gain@install", "fan-out@install",
                 "gain+1", "dead+1", "gain+2", "dead+2", "gain after next", "fan-out after next",
                 "dead after next"], rows))
    print("\n   Summary per arm: ranges over the 9 regrowths (gain at install) and over the 6 regrowths")
    print("   of events 1-2 (gain and dead fraction at the next epoch record); dead = half or more of the")
    print("   regrowth's channels with beta/|gamma| < -3")
    for label, *_ in ARMS:
        installs, next_gains, next_dead = [], [], []
        for seed in SEEDS:
            run = runs.get((label, seed))
            if run is None:
                continue
            for event in (1, 2, 3):
                g = run["growth"][event]
                installs.append(g["channels_installed"]["gain_new"])
                if event < 3:
                    entry = channel_entry(epoch_record(run, g["epoch"] + 1)["channels"], event)
                    next_gains.append(entry["gain_new"])
                    next_dead.append(entry["dead_fraction_new"])
        dead_count = sum(d >= 0.5 for d in next_dead)
        print(f"     {label:7s} install {fmt_gain(min(installs))}-{fmt_gain(max(installs))}; "
              f"next record {fmt_gain(min(next_gains))}-{fmt_gain(max(next_gains))}, "
              f"dead fraction {min(next_dead):.2f}-{max(next_dead):.2f}, dead regrowths {dead_count}/{len(next_dead)}")

    # ------------------------------------------------------------------ 5. epoch 8
    print("\n5. Epoch 8 (record before event 3's growth) and the test after event 3 (final_test)")
    rows = []
    for label, *_ in ARMS:
        for seed in SEEDS:
            run = runs.get((label, seed))
            if run is None:
                continue
            record = epoch_record(run, 8)
            rows.append([label, str(seed), fmt(record["train_loss"], 4), fmt(100 * record["train_accuracy"], 2),
                         fmt(100 * record["test_accuracy"], 2), fmt(record["test_loss"], 4),
                         fmt(100 * run["final_test"]["accuracy"], 2)])
    print(table(["arm", "seed", "train loss ep8", "train acc ep8 %", "test acc ep8 %", "test loss ep8",
                 "test acc after ev3 %"], rows))
    print("   arm means over seeds (train loss ep8, test acc ep8 %):")
    v3_means = None
    for label, *_ in ARMS:
        if not all((label, seed) in runs for seed in SEEDS):
            continue
        train = np.mean([epoch_record(runs[(label, s)], 8)["train_loss"] for s in SEEDS])
        test = np.mean([100 * epoch_record(runs[(label, s)], 8)["test_accuracy"] for s in SEEDS])
        if label == "V3":
            v3_means = (train, test)
        delta = "" if v3_means is None else f"   vs V3: {train - v3_means[0]:+.4f}, {test - v3_means[1]:+.2f} pt"
        print(f"     {label:7s} {train:.4f}  {test:.2f}{delta}")

    # ------------------------------------------------------------------ 6. lead vs F and vs gain
    print("\n6. Lead against the first-install floor F (regrowths tiny in all these arms)")
    print("   V3 = no floor (its first install's median gain is given in section 1).")
    for event in (1, 2, 3):
        rows = []
        for seed in SEEDS:
            row = [str(seed)]
            for label in FIRST_INSTALL_SERIES:
                row.append(fmt(leads[(label, seed)][event]) if (label, seed) in leads else "missing")
            rows.append(row)
        means = ["mean"] + [fmt(float(np.mean([leads[(label, s)][event] for s in SEEDS])))
                            if all((label, s) in leads for s in SEEDS) else "-" for label in FIRST_INSTALL_SERIES]
        rows.append(means)
        print(f"\n   event {event} (epoch {2 * (event + 1)}): score lead")
        print(table(["seed"] + FIRST_INSTALL_SERIES, rows))

    print("\n   Monotonicity in F (V3 < 0.2 < 0.3 < 0.5 < 0.7 < 1): count of adjacent pairs where the lead falls")
    for event in (1, 2, 3):
        parts = []
        for seed in SEEDS:
            values = [leads[(label, seed)][event] for label in FIRST_INSTALL_SERIES]
            falls = sum(b < a for a, b in zip(values, values[1:]))
            parts.append(f"seed {seed}: {falls}/5")
        print(f"   event {event}: " + "; ".join(parts))

    print("\n   Smallest tested F with lead <= 1, and F where lead crosses 1 by linear interpolation in F")
    floors = [0.2, 0.3, 0.5, 0.7, 1.0]
    for event in (1, 2, 3):
        parts = []
        for seed in SEEDS:
            values = [leads[(f"fgf{f:g}", seed)][event] for f in floors]
            below = [f for f, v in zip(floors, values) if v <= 1]
            crossing = None
            for (f_a, v_a), (f_b, v_b) in zip(zip(floors, values), zip(floors[1:], values[1:])):
                if v_a > 1 >= v_b:
                    crossing = f_a + (v_a - 1) / (v_a - v_b) * (f_b - f_a)
                    break
            parts.append(f"seed {seed}: smallest F {below[0] if below else 'none (all > 1)'}"
                         f", crossing F* {fmt(crossing, 2) if crossing is not None else '-'}")
        print(f"   event {event}: " + "; ".join(parts))

    print("\n   Lead against the measured first-install median gain just before the event")
    print("   (epoch 4 / 6 / 8 record), pooled over seeds; local slope d log(lead) / d log(gain)")
    print("   between adjacent arms of the series, per seed")
    for event, epoch in ((1, 4), (2, 6), (3, 8)):
        print(f"\n   event {event} (first-install gain at epoch {epoch}):")
        rows = []
        xs, ys = [], []
        for seed in SEEDS:
            gains = [first_gain[(label, seed)][epoch] for label in FIRST_INSTALL_SERIES]
            values = [leads[(label, seed)][event] for label in FIRST_INSTALL_SERIES]
            xs += gains
            ys += values
            slopes = [math.log(v_b / v_a) / math.log(g_b / g_a)
                      for g_a, g_b, v_a, v_b in zip(gains, gains[1:], values, values[1:])]
            rows.append([str(seed), " ".join(f"{g:.3f}" for g in gains), " ".join(f"{v:.2f}" for v in values),
                         " ".join(f"{s:+.2f}" for s in slopes)])
        print(table(["seed", "gain (V3 .. fgf1)", "lead (V3 .. fgf1)", "local log-log slopes"], rows))
        x = np.array(xs)
        y = np.array(ys)
        slope_log, intercept_log = np.polyfit(np.log(x), np.log(y), 1)
        residual_log = np.log(y) - (slope_log * np.log(x) + intercept_log)
        slope_lin, intercept_lin = np.polyfit(x, y, 1)
        residual_lin = y - (slope_lin * x + intercept_lin)
        low = x <= 0.35
        high = x > 0.35
        slope_low = np.polyfit(x[low], y[low], 1)[0] if low.sum() >= 2 else float("nan")
        slope_high, intercept_high = np.polyfit(x[high], y[high], 1) if high.sum() >= 2 else (float("nan"),) * 2
        crossing_gain = (1 - intercept_high) / slope_high
        print(f"   pooled log-log fit: log(lead) = {intercept_log:.3f} {slope_log:+.3f} log(gain), "
              f"rms residual {np.sqrt(np.mean(residual_log ** 2)):.3f} (log units)")
        print(f"   pooled linear fit:  lead = {intercept_lin:.3f} {slope_lin:+.3f} gain, "
              f"rms residual {np.sqrt(np.mean(residual_lin ** 2)):.3f}")
        print(f"   piecewise linear slope, gain <= 0.35: {slope_low:+.3f} ({int(low.sum())} points); "
              f"gain > 0.35: {slope_high:+.3f} ({int(high.sum())} points), crossing lead = 1 at gain {crossing_gain:.3f}")

    # ------------------------------------------------------------------ 7. 2x2
    print("\n7. 2x2 at floor 1 on events 1-3: first install tiny/1 x regrowths tiny/1 (score lead)")
    print("   cells: V3 (tiny, tiny), rgf1 (tiny first, regrowths 1), fgf1 (first 1, regrowths tiny), gf1 (1, 1)")
    rows = []
    for seed in SEEDS:
        for event in (1, 2, 3):
            if not all((label, seed) in leads for label in ("V3", "rgf1", "fgf1", "gf1")):
                continue
            v3, rgf1, fgf1, gf1 = (leads[(label, seed)][event] for label in ("V3", "rgf1", "fgf1", "gf1"))
            rows.append([str(seed), str(event), fmt(v3), fmt(rgf1), fmt(fgf1), fmt(gf1),
                         fmt(v3 / fgf1, 2), fmt(rgf1 / gf1, 2), fmt(v3 / rgf1, 2), fmt(fgf1 / gf1, 2)])
    print(table(["seed", "ev", "V3", "rgf1", "fgf1", "gf1",
                 "FI: V3/fgf1", "FI: rgf1/gf1", "RG: V3/rgf1", "RG: fgf1/gf1"], rows))
    print("   FI = fold change of the lead from a tiny to a gain-1 first install (regrowths held);")
    print("   RG = fold change from tiny to gain-1 regrowths (first install held). Event 1 RG = 1 by construction.")
    print("\n   Mean over seeds of log2 fold changes (main effects and interaction, log2 units):")
    for event in (1, 2, 3):
        fi, rg, inter = [], [], []
        for seed in SEEDS:
            v3, rgf1, fgf1, gf1 = (math.log2(leads[(label, seed)][event]) for label in ("V3", "rgf1", "fgf1", "gf1"))
            fi.append(((v3 - fgf1) + (rgf1 - gf1)) / 2)
            rg.append(((v3 - rgf1) + (fgf1 - gf1)) / 2)
            inter.append((v3 - fgf1) - (rgf1 - gf1))
        print(f"   event {event}: first-install effect {np.mean(fi):.2f} (per seed {', '.join(f'{v:.2f}' for v in fi)}); "
              f"regrowth effect {np.mean(rg):.2f} (per seed {', '.join(f'{v:.2f}' for v in rg)}); "
              f"interaction {np.mean(inter):+.2f}")
    print("\n   Leads above 1 at events 1-3 per cell (seeds 0/1/2):")
    for label in ("V3", "rgf1", "fgf1", "gf1"):
        counts = [sum(v > 1 for v in leads[(label, s)][1:4]) for s in SEEDS]
        print(f"     {label:5s} {' / '.join(str(c) for c in counts)}")

    print("\n   Where the fold change sits: log2 change of the stage-0 maximum (numerator) and of the")
    print("   outside maximum (denominator); lead change = numerator change - denominator change")
    for event in (2, 3):
        parts = []
        for name, high, low in (("FI V3->fgf1", "V3", "fgf1"), ("FI rgf1->gf1", "rgf1", "gf1"),
                                ("RG V3->rgf1", "V3", "rgf1"), ("RG fgf1->gf1", "fgf1", "gf1")):
            numerator, denominator = [], []
            for seed in SEEDS:
                g_high = runs[(high, seed)]["growth"][event]["first_order_improvements"]
                g_low = runs[(low, seed)]["growth"][event]["first_order_improvements"]
                numerator.append(math.log2(max(g_low[i] for i in STAGE0) / max(g_high[i] for i in STAGE0)))
                denominator.append(math.log2(max(g_low[i] for i in OTHERS) / max(g_high[i] for i in OTHERS)))
            parts.append(f"{name}: num {', '.join(f'{v:+.2f}' for v in numerator)} / "
                         f"den {', '.join(f'{v:+.2f}' for v in denominator)}")
        print(f"   event {event}: " + "; ".join(parts))

    print("\n   Does rgf1 lower the lead through the first install's gain? rgf1's first-install channels")
    print("   gain faster than V3's after event 1. Lead change that gain difference alone would give,")
    print("   from the pooled log-log slope of section 6 (V3/fgf series), against the observed rgf1/V3:")
    for event, epoch in ((2, 6), (3, 8)):
        x = np.log([first_gain[(label, s)][epoch] for s in SEEDS for label in FIRST_INSTALL_SERIES])
        y = np.log([leads[(label, s)][event] for s in SEEDS for label in FIRST_INSTALL_SERIES])
        slope = np.polyfit(x, y, 1)[0]
        parts = []
        for seed in SEEDS:
            gain_v3 = first_gain[("V3", seed)][epoch]
            gain_rgf1 = first_gain[("rgf1", seed)][epoch]
            implied = (gain_rgf1 / gain_v3) ** slope
            observed = leads[("rgf1", seed)][event] / leads[("V3", seed)][event]
            parts.append(f"seed {seed}: gain {gain_v3:.3f} -> {gain_rgf1:.3f}, implied x{implied:.2f}, observed x{observed:.2f}")
        print(f"   event {event} (slope {slope:+.2f}): " + "; ".join(parts))

    print("\n   Epoch-8 train loss in the 2x2 (per seed; effects as differences, positive = the floor lowers it)")
    rows = []
    for seed in SEEDS:
        v3, rgf1, fgf1, gf1 = (epoch_record(runs[(label, seed)], 8)["train_loss"] for label in ("V3", "rgf1", "fgf1", "gf1"))
        rows.append([str(seed), fmt(v3, 4), fmt(rgf1, 4), fmt(fgf1, 4), fmt(gf1, 4),
                     fmt(((v3 - fgf1) + (rgf1 - gf1)) / 2, 4), fmt(((v3 - rgf1) + (fgf1 - gf1)) / 2, 4)])
    print(table(["seed", "V3", "rgf1", "fgf1", "gf1", "first-install effect", "regrowth effect"], rows))

    # ------------------------------------------------------------------ 8. context
    print("\n8. Context: score leads over the full runs on V3's sequence (rounds 2 and 3)")
    print("   These are the existing B2 cells (V3, gf1) and two neighbours; count = events with lead > 1.")
    rows = []
    for label, directory, template in CONTEXT_RUNS:
        for seed in SEEDS:
            run = load_json(directory / f"{template.format(seed=seed)}.json")
            if run is None:
                rows.append([label, str(seed), "missing", "", "", ""])
                continue
            values = [score_lead(g) for g in run["growth"]]
            stage0_events = sum(g["layer_index"] in STAGE0 for g in run["growth"][1:20])
            first_below = next((k for k in range(1, 20) if values[k] <= 1), None)
            rows.append([label, str(seed), str(sum(v > 1 for v in values[1:4])), str(sum(v > 1 for v in values[1:20])),
                         str(first_below if first_below is not None else "none"), str(stage0_events),
                         " ".join(f"{v:.2f}" for v in values[1:12])])
    print(table(["run", "seed", "#>1 ev1-3", "#>1 ev1-19", "first ev <= 1", "stage-0 events 1-19",
                 "leads ev1..11"], rows))

    # ------------------------------------------------------------------ 9. rule
    print("\n9. The plan's question-3 rule (B2, events 1-19) as far as events 1-3 can say")
    print("   'The first install decides': first1 (fgf1) <= 2 in every seed and rgf1 >= 9 in every seed.")
    print("   'Regrowths decide': rgf1 <= 2.  'Tiny regrowths re-create the lead': both >= 5.")
    for seed in SEEDS:
        f_count = sum(v > 1 for v in leads[("fgf1", seed)][1:4])
        r_count = sum(v > 1 for v in leads[("rgf1", seed)][1:4])
        print(f"   seed {seed}: fgf1 {f_count}/3 (events 1-3: {', '.join(fmt(v) for v in leads[('fgf1', seed)][1:4])}); "
              f"rgf1 {r_count}/3 (events 1-3: {', '.join(fmt(v) for v in leads[('rgf1', seed)][1:4])})")
        print(f"     fgf1 <= 2 still possible: {f_count <= 2} (needs at most {2 - f_count} more of 16); "
              f"fgf1 >= 5 needs {max(0, 5 - f_count)} of events 4-19")
        print(f"     rgf1 >= 9 needs {max(0, 9 - r_count)} of events 4-19; rgf1 <= 2 already excluded: {r_count > 2}")

    # ------------------------------------------------------------------ S. realised leads
    print("\nS. Supplementary: realised leads at events 1-3 (eval mode / train mode, installed network)")
    print("   '-' = no positive drop outside stage 0, ratio undefined")
    rows = []
    for label, *_ in ARMS:
        for seed in SEEDS:
            run = runs.get((label, seed))
            if run is None:
                continue
            cells = [label, str(seed)]
            for event in (1, 2, 3):
                g = run["growth"][event]
                cells.append(f"{fmt(leads[(label, seed)][event], 2)} | {fmt(realised_lead(g, 'eval'), 2)} | "
                             f"{fmt(realised_lead(g, 'train'), 2)}")
            rows.append(cells)
    print(table(["arm", "seed", "ev1 score|eval|train", "ev2 score|eval|train", "ev3 score|eval|train"], rows))
    print("\n   Per arm over the 9 (seed, event 1-3) values: mean score lead, mean realised lead (eval, train),")
    print("   and how many of the 9 have a realised lead above 1")
    for label, *_ in ARMS:
        score = [leads[(label, s)][k] for s in SEEDS for k in (1, 2, 3)]
        realised = {mode: [realised_lead(runs[(label, s)]["growth"][k], mode) for s in SEEDS for k in (1, 2, 3)]
                    for mode in ("eval", "train")}
        cells = []
        for mode in ("eval", "train"):
            values = [v for v in realised[mode] if v is not None]
            cells.append(f"{mode} {np.mean(values):.2f} ({sum(v > 1 for v in values)}/{len(values)} > 1)")
        print(f"     {label:7s} score {np.mean(score):.2f} ({sum(v > 1 for v in score)}/9 > 1); " + "; ".join(cells))

    print("\n   Indication for B6 only (question 1 owns the trigger): at events 1-3 of these 24 probes,")
    print("   how often the top layer by score differs from the top layer by realised drop, and how often")
    print("   the stage-level call (lead > 1) differs")
    layer_disagree = {"eval": 0, "train": 0}
    stage_disagree = {"eval": 0, "train": 0}
    total = 0
    for (label, seed), run in runs.items():
        for event in (1, 2, 3):
            g = run["growth"][event]
            search = g["line_search_all"]
            improvements = g["first_order_improvements"]
            top_score = max(range(8), key=lambda i: improvements[i])
            total += 1
            for mode in ("eval", "train"):
                best = search["loss_best_eval"] if mode == "eval" else search["loss_best_train_installed"]
                drops = [search[f"loss_before_{mode}"] - value for value in best]
                top_drop = max(range(8), key=lambda i: drops[i])
                layer_disagree[mode] += top_drop != top_score
                realised = realised_lead(g, mode)
                stage_disagree[mode] += (score_lead(g) > 1) != (realised is not None and realised > 1)
    print(f"   top layer differs: eval {layer_disagree['eval']}/{total}, train {layer_disagree['train']}/{total}; "
          f"stage call differs: eval {stage_disagree['eval']}/{total}, train {stage_disagree['train']}/{total}")


def markdown_summary() -> None:
    """Compact markdown tables of the key numbers (the same quantities as the sections above)."""
    runs = {(label, seed): load_json(STAGE_A / f"{template.format(seed=seed)}.json")
            for label, template, *_ in ARMS for seed in SEEDS}
    if any(run is None for run in runs.values()):
        print("\nM. markdown summary skipped: a run is missing")
        return

    def per_seed(values: list[float], digits: int = 2) -> str:
        return "/".join(f"{v:.{digits}f}" for v in values)

    print("\nM. Markdown summary")
    print("\nEvent-0 install (pre-floor median gain, from V3 growth[0].channels_installed: "
          + per_seed([runs[("V3", s)]["growth"][0]["channels_installed"]["gain_new"] for s in SEEDS], 4) + ")")
    print("\n| arm | raised | factor median s0/s1/s2 | installed median gain |")
    print("|---|---|---|---|")
    for label, *_ in ARMS:
        floors = [runs[(label, s)]["growth"][0].get("gain_floor") for s in SEEDS]
        raised = "/".join("0" if f is None else str(f["raised"]) for f in floors)
        factor = "-" if any(f is None or f["raised"] == 0 for f in floors) else per_seed([f["factor_median"] for f in floors])
        gain = per_seed([runs[(label, s)]["growth"][0]["channels_installed"]["gain_new"] for s in SEEDS], 3)
        print(f"| {label} | {raised} | {factor} | {gain} |")

    print("\n| arm | lead ev1 | lead ev2 | lead ev3 | #>1 ev1-3 |")
    print("|---|---|---|---|---|")
    for label, *_ in ARMS:
        values = {s: [score_lead(g) for g in runs[(label, s)]["growth"]] for s in SEEDS}
        cells = [per_seed([values[s][k] for s in SEEDS]) for k in (1, 2, 3)]
        counts = "/".join(str(sum(v > 1 for v in values[s][1:4])) for s in SEEDS)
        print(f"| {label} | " + " | ".join(cells) + f" | {counts} |")

    print("\n| arm | first-install gain ep4 | ep6 | ep8 |")
    print("|---|---|---|---|")
    for label, *_ in ARMS:
        cells = []
        for epoch in (4, 6, 8):
            cells.append(per_seed([channel_entry(epoch_record(runs[(label, s)], epoch)["channels"], 0)["gain_new"]
                                   for s in SEEDS], 3))
        print(f"| {label} | " + " | ".join(cells) + " |")

    print("\n| arm | train loss ep8 | test acc ep8 % |")
    print("|---|---|---|")
    for label, *_ in ARMS:
        records = [epoch_record(runs[(label, s)], 8) for s in SEEDS]
        print(f"| {label} | {per_seed([r['train_loss'] for r in records], 4)} | "
              f"{per_seed([100 * r['test_accuracy'] for r in records], 2)} |")


if __name__ == "__main__":
    main()
    markdown_summary()
