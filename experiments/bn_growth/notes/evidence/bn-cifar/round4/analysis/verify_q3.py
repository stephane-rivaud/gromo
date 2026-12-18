"""Independent verification of the question-3 analysis (round 4, stage A2).

Reads only the stage-A JSONs and, for context, the round-2/3 full runs.
Prints every number the verdicts rest on, by run and event.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar")
STAGE_A = ROOT / "round4" / "stageA"
ROUND2 = ROOT / "followup" / "results"
ROUND3 = ROOT / "round3" / "results"

SEEDS = (0, 1, 2)
STAGE0 = (0, 4)
OTHERS = (1, 2, 3, 5, 6, 7)
ARMS = {
    "V3": "resnet18_adam_V3_eval_seed{s}_forced_lsall_stop8",
    "fgf0.2": "resnet18_adam_V3_eval_seed{s}_fgf0.2_forced_lsall_stop8",
    "fgf0.3": "resnet18_adam_V3_eval_seed{s}_fgf0.3_forced_lsall_stop8",
    "fgf0.5": "resnet18_adam_V3_eval_seed{s}_fgf0.5_forced_lsall_stop8",
    "fgf0.7": "resnet18_adam_V3_eval_seed{s}_fgf0.7_forced_lsall_stop8",
    "fgf1": "resnet18_adam_V3_eval_seed{s}_fgf1_forced_lsall_stop8",
    "rgf1": "resnet18_adam_V3_eval_seed{s}_rgf1_forced_lsall_stop8",
    "gf1": "resnet18_adam_V3_eval_seed{s}_gf1_forced_lsall_stop8",
}
FLOOR_ARMS = ("V3", "fgf0.2", "fgf0.3", "fgf0.5", "fgf0.7", "fgf1")
FLOOR_VALUE = {"fgf0.2": 0.2, "fgf0.3": 0.3, "fgf0.5": 0.5, "fgf0.7": 0.7, "fgf1": 1.0}


def load(directory: Path, name: str) -> dict:
    """Load one run's JSON, checking the file name matches the run name."""
    path = directory / f"{name}.json"
    payload = json.loads(path.read_text())
    assert payload["run"] == name, (payload["run"], name)
    return payload


def score_lead(growth: dict) -> tuple[float, int, int, float, float]:
    """Stage-0 score lead, the argmax outside stage 0, the overall argmax, numerator, denominator."""
    improvements = growth["first_order_improvements"]
    numerator = max(improvements[i] for i in STAGE0)
    outside = max(OTHERS, key=lambda i: improvements[i])
    denominator = improvements[outside]
    overall = max(range(8), key=lambda i: improvements[i])
    return numerator / denominator, outside, overall, numerator, denominator


def drops(growth: dict, mode: str) -> list[float]:
    """Realised drop per layer (positive = loss goes down)."""
    search = growth["line_search_all"]
    if mode == "eval":
        return [search["loss_before_eval"] - value for value in search["loss_best_eval"]]
    return [search["loss_before_train"] - value for value in search["loss_best_train_installed"]]


def realised_lead(growth: dict, mode: str) -> tuple[float, float, float]:
    """Best stage-0 drop over best drop outside stage 0."""
    values = drops(growth, mode)
    numerator = max(values[i] for i in STAGE0)
    denominator = max(values[i] for i in OTHERS)
    return (numerator / denominator if denominator > 0 else math.nan), numerator, denominator


def channel(entries: list[dict], event: int) -> dict:
    """The tracked entry of one event."""
    matches = [entry for entry in entries if entry["event"] == event]
    assert len(matches) == 1, (event, entries)
    return matches[0]


def fmt(values, digits=3):
    return "/".join(f"{value:.{digits}f}" for value in values)


def main() -> None:
    runs = {arm: {s: load(STAGE_A, pattern.format(s=s)) for s in SEEDS} for arm, pattern in ARMS.items()}

    print("== Sanity: status, forced layers, layer_index, events, epochs, config ==")
    for arm, by_seed in runs.items():
        for s, run in by_seed.items():
            config = run["config"]
            layers = [g["layer_index"] for g in run["growth"]]
            print(f"{ARMS[arm].format(s=s)}: status={run['status']} forced={run['forced_layers']} layers={layers} "
                  f"n_growth={len(run['growth'])} n_epochs={len(run['epochs'])} seed={config['seed']} "
                  f"floor={config['identity_gain_floor']} scope={config['gain_floor_scope']} "
                  f"opt={config['optimizer']} keep={config['keep_optimizer_state']} rejected={run['rejected_events']}")
            assert config["seed"] == s and run["status"] == "stopped" and layers == [0, 0, 0, 0]
            assert [g["epoch"] for g in run["growth"]] == [2, 4, 6, 8]
            assert [e["epoch"] for e in run["epochs"]] == list(range(1, 9))

    print("\n== Event 0: floor and installed gain ==")
    for arm, by_seed in runs.items():
        cells = []
        for s in SEEDS:
            g0 = by_seed[s]["growth"][0]
            floor = g0["gain_floor"]
            installed = g0["channels_installed"]
            cells.append(
                f"s{s}: floor={None if floor is None else (floor['raised'], round(floor['factor_median'], 2), round(floor['factor_min'], 2), round(floor['factor_max'], 2), floor['scope'], floor['regrowth'])} "
                f"gain_new={installed['gain_new']:.4f} s*={g0['amplitude']} added={g0['added_neurons']}"
            )
        print(arm, " | ".join(cells))

    print("\n== Score lead per event (numerator/denominator, argmax outside, overall argmax) ==")
    lead = {arm: {s: [score_lead(g)[0] for g in runs[arm][s]["growth"]] for s in SEEDS} for arm in ARMS}
    denominators_min = math.inf
    outside_argmax = set()
    for arm in ARMS:
        for s in SEEDS:
            parts = [score_lead(g) for g in runs[arm][s]["growth"]]
            denominators_min = min(denominators_min, min(p[4] for p in parts))
            for k, p in enumerate(parts):
                if k >= 1:
                    outside_argmax.add(p[1])
            print(f"{arm} s{s}: leads={fmt([p[0] for p in parts])} outside={[p[1] for p in parts]} "
                  f"argmax={[p[2] for p in parts]} num={fmt([p[3] for p in parts], 4)} den={fmt([p[4] for p in parts], 4)}")
    print("min denominator over all", denominators_min, "| argmax outside stage 0 at events 1-3:", outside_argmax)

    print("\n== Score-lead table and count of events 1-3 above 1 ==")
    for arm in ARMS:
        row = [fmt([lead[arm][s][k] for s in SEEDS], 2) for k in range(4)]
        counts = [sum(1 for k in (1, 2, 3) if lead[arm][s][k] > 1) for s in SEEDS]
        print(f"{arm:7s} ev0 {row[0]} | ev1 {row[1]} | ev2 {row[2]} | ev3 {row[3]} | #>1 {counts}")

    # event 1 equalities
    for a, b in (("V3", "rgf1"), ("fgf1", "gf1")):
        for s in SEEDS:
            equal = runs[a][s]["growth"][1]["first_order_improvements"] == runs[b][s]["growth"][1]["first_order_improvements"]
            equal2 = runs[a][s]["growth"][2]["first_order_improvements"] == runs[b][s]["growth"][2]["first_order_improvements"]
            print(f"event-1 improvements equal {a} vs {b} seed {s}: {equal}; event 2: {equal2}")

    print("\n== First-install (event 0) median gain at epochs 4, 6, 8 (epoch records, before that epoch's growth) ==")
    first_gain = {}
    for arm in ARMS:
        first_gain[arm] = {}
        for s in SEEDS:
            epochs = runs[arm][s]["epochs"]
            values = []
            for epoch in (4, 6, 8):
                record = epochs[epoch - 1]
                assert record["epoch"] == epoch
                values.append(channel(record["channels"], 0)["gain_new"])
            first_gain[arm][s] = values
        print(f"{arm:7s} ep4 {fmt([first_gain[arm][s][0] for s in SEEDS])} | ep6 {fmt([first_gain[arm][s][1] for s in SEEDS])} | ep8 {fmt([first_gain[arm][s][2] for s in SEEDS])}")
        # also eval gain for reference
    print("first-install eval_gain_new at epochs 4/6/8 (reference only)")
    for arm in ARMS:
        cells = []
        for s in SEEDS:
            epochs = runs[arm][s]["epochs"]
            cells.append(fmt([channel(epochs[e - 1]["channels"], 0)["eval_gain_new"] for e in (4, 6, 8)]))
        print(f"  {arm:7s} " + " | ".join(cells))

    print("\n== Regrowths: install gain, floor, next record gain and dead fraction ==")
    regrowth_summary = {}
    for arm in ARMS:
        installs, nexts, dead, factors = [], [], [], []
        for s in SEEDS:
            run = runs[arm][s]
            for k in (1, 2, 3):
                g = run["growth"][k]
                installed = g["channels_installed"]
                floor = g["gain_floor"]
                after = channel(g["channels_after_growth"], k)
                line = (f"  {arm} s{s} ev{k}: s*={g['amplitude']} added={g['added_neurons']} range={g['channel_range']} "
                        f"install gain={installed['gain_new']:.5f} after_growth gain={after['gain_new']:.5f} "
                        f"floor={None if floor is None else (floor['raised'], round(floor['factor_median'], 2), round(floor['factor_min'], 2), round(floor['factor_max'], 2), floor['regrowth'])}")
                installs.append(installed["gain_new"])
                if floor is not None and floor["raised"] > 0:
                    factors.append(floor["factor_median"])
                if k <= 2:
                    record = run["epochs"][2 * (k + 1) + 2 - 1]
                    assert record["epoch"] == 2 * (k + 1) + 2
                    nxt = channel(record["channels"], k)
                    nexts.append(nxt["gain_new"])
                    dead.append(nxt["dead_fraction_new"] >= 0.5)
                    line += f" | next ep{record['epoch']} gain={nxt['gain_new']:.5f} dead_frac={nxt['dead_fraction_new']:.3f} eval_gain={nxt['eval_gain_new']:.4f}"
                print(line)
        regrowth_summary[arm] = (min(installs), max(installs), min(nexts), max(nexts), sum(dead), len(dead),
                                 (min(factors), max(factors)) if factors else None)
    for arm, (a, b, c, d, n_dead, n, factors) in regrowth_summary.items():
        print(f"{arm:7s} install {a:.5f}-{b:.5f} next {c:.5f}-{d:.5f} dead {n_dead}/{n} factor_median range {factors}")

    print("\n== Epoch 8: train loss, test accuracy (epoch record) and final_test (after epoch-8 growth) ==")
    for arm in ARMS:
        e8 = [runs[arm][s]["epochs"][7] for s in SEEDS]
        final = [runs[arm][s]["final_test"]["accuracy"] for s in SEEDS]
        print(f"{arm:7s} train {fmt([e['train_loss'] for e in e8], 4)} test% {fmt([100 * e['test_accuracy'] for e in e8], 2)} "
              f"final_test% {fmt([100 * f for f in final], 2)}")
    for s in SEEDS:
        order = sorted(ARMS, key=lambda arm: runs[arm][s]["epochs"][7]["train_loss"])
        print(f"seed {s} train-loss order: {order}")
    for a in ("fgf1", "rgf1", "V3"):
        tl = [runs[a][s]["epochs"][7]["train_loss"] - runs["gf1"][s]["epochs"][7]["train_loss"] for s in SEEDS]
        ta = [100 * (runs[a][s]["epochs"][7]["test_accuracy"] - runs["gf1"][s]["epochs"][7]["test_accuracy"]) for s in SEEDS]
        tf = [100 * (runs[a][s]["final_test"]["accuracy"] - runs["gf1"][s]["final_test"]["accuracy"]) for s in SEEDS]
        print(f"{a} - gf1: train loss {fmt(tl, 4)} test acc ep8 {fmt(ta, 2)} pt, final_test {fmt(tf, 2)} pt")

    print("\n== Floor dependence ==")
    order = list(FLOOR_ARMS)
    cells = [lead[arm][s][k] for arm in ("fgf0.2", "fgf0.3", "fgf0.5", "fgf0.7") for s in SEEDS for k in (1, 2, 3)]
    print(f"F=0.2-0.7 cells above 1: {sum(c > 1 for c in cells)}/{len(cells)} min {min(cells):.3f}")
    decreasing, exceptions = 0, []
    for k in (1, 2, 3):
        for s in SEEDS:
            for a, b in zip(order, order[1:]):
                if lead[b][s][k] < lead[a][s][k]:
                    decreasing += 1
                else:
                    exceptions.append((k, s, a, b, round(lead[a][s][k], 3), round(lead[b][s][k], 3)))
    print(f"adjacent pairs with lead falling: {decreasing}/{3 * 3 * 5}; exceptions {exceptions}")
    for k in (1, 2, 3):
        means = [np.mean([lead[arm][s][k] for s in SEEDS]) for arm in order]
        print(f"event {k} mean lead V3->fgf1: {fmt(means, 2)}")
    for k in (1, 2, 3):
        crossings = []
        for s in SEEDS:
            hi, lo = lead["fgf0.7"][s][k], lead["fgf1"][s][k]
            crossings.append(0.7 + 0.3 * (hi - 1) / (hi - lo) if hi > 1 > lo else math.nan)
        print(f"event {k} interpolated F* (0.7..1): {crossings}")
    fgf07 = {k: [lead["fgf0.7"][s][k] for s in SEEDS] for k in (1, 2, 3)}
    print(f"fgf0.7 leads ev1 {fmt(fgf07[1])} ev3 {fmt(fgf07[3])}")

    print("\n== Log-log fit: lead vs first-install gain measured just before event k (6 arms x 3 seeds) ==")
    slopes = {}
    for k in (1, 2, 3):
        x = np.array([math.log(first_gain[arm][s][k - 1]) for arm in FLOOR_ARMS for s in SEEDS])
        y = np.array([math.log(lead[arm][s][k]) for arm in FLOOR_ARMS for s in SEEDS])
        slope, intercept = np.polyfit(x, y, 1)
        residual = y - (slope * x + intercept)
        slopes[k] = slope
        rms = math.sqrt(np.mean(residual ** 2))
        # also the version including rgf1 and gf1
        x8 = np.array([math.log(first_gain[arm][s][k - 1]) for arm in ARMS for s in SEEDS])
        y8 = np.array([math.log(lead[arm][s][k]) for arm in ARMS for s in SEEDS])
        slope8, _ = np.polyfit(x8, y8, 1)
        print(f"event {k}: slope {slope:.3f} rms {rms:.3f} (natural log); with rgf1+gf1 slope {slope8:.3f}")
    for k in (2, 3):
        predicted = [(first_gain["rgf1"][s][k - 1] / first_gain["V3"][s][k - 1]) ** slopes[k] for s in SEEDS]
        observed = [lead["rgf1"][s][k] / lead["V3"][s][k] for s in SEEDS]
        print(f"event {k}: rgf1/V3 first-install gain ratio {fmt([first_gain['rgf1'][s][k - 1] / first_gain['V3'][s][k - 1] for s in SEEDS])} "
              f"-> predicted lead ratio {fmt(predicted)} observed {fmt(observed)}")

    print("\n== 2x2 at floor 1 (log2 score lead) ==")
    for k in (1, 2, 3):
        first_effect, regrowth_effect, interaction = [], [], []
        for s in SEEDS:
            v3, rg, fg, g1 = (math.log2(lead[a][s][k]) for a in ("V3", "rgf1", "fgf1", "gf1"))
            first_effect.append(0.5 * ((v3 - fg) + (rg - g1)))
            regrowth_effect.append(0.5 * ((v3 - rg) + (fg - g1)))
            interaction.append((v3 - fg) - (rg - g1))
        folds_r = [lead["V3"][s][k] / lead["rgf1"][s][k] for s in SEEDS]
        folds_f = [lead["fgf1"][s][k] / lead["gf1"][s][k] for s in SEEDS]
        folds_first_tiny_reg = [lead["V3"][s][k] / lead["fgf1"][s][k] for s in SEEDS]
        folds_first_floor_reg = [lead["rgf1"][s][k] / lead["gf1"][s][k] for s in SEEDS]
        print(f"event {k}: first {fmt(first_effect, 2)} (mean {np.mean(first_effect):.2f}) regrowth {fmt(regrowth_effect, 2)} "
              f"(mean {np.mean(regrowth_effect):.2f}) interaction(full DiD) {fmt(interaction, 2)} mean {np.mean(interaction):.2f} "
              f"| V3/rgf1 {fmt(folds_r, 2)} fgf1/gf1 {fmt(folds_f, 2)} V3/fgf1 {fmt(folds_first_tiny_reg, 2)} rgf1/gf1 {fmt(folds_first_floor_reg, 2)}")
    print("numerator / denominator by arm at events 2,3 (stage-0 max FO, outside max FO)")
    for k in (2, 3):
        for s in SEEDS:
            cells = []
            for arm in ("V3", "rgf1", "fgf1", "gf1"):
                _, _, _, num, den = score_lead(runs[arm][s]["growth"][k])
                cells.append(f"{arm} {num:.4f}/{den:.4f}")
            print(f"  ev{k} s{s}: " + "  ".join(cells))

    print("\n== Round-2/3 context: V3-sequence counts of events 1-19 with lead > 1 ==")
    context = {
        "V3 (round 2)": (ROUND2, "resnet18_adam_V3_eval_seed{s}"),
        "gf1_replay-V3": (ROUND3, "resnet18_adam_V3_eval_seed{s}_gf1_replay-V3"),
        "rgf0.2_replay-V3": (ROUND3, "resnet18_adam_V3_eval_seed{s}_rgf0.2_replay-V3"),
        "baseline_replay-V3": (ROUND2, "resnet18_adam_baseline_eval_seed{s}_replay-V3"),
    }
    for label, (directory, pattern) in context.items():
        counts, counts0, first3 = [], [], []
        for s in SEEDS:
            run = load(directory, pattern.format(s=s))
            leads = [score_lead(g)[0] for g in run["growth"]]
            counts.append(sum(1 for k in range(1, 20) if leads[k] > 1))
            counts0.append(sum(1 for k in range(0, 20) if leads[k] > 1))
            first3.append(fmt(leads[1:4], 2))
            above = [k for k in range(1, 20) if leads[k] > 1]
            print(f"  {label} s{s}: events>1 (1-19) {above}; leads 1-19 {fmt(leads[1:20], 2)}")
        print(f"{label}: events 1-19 above 1 {counts}; events 0-19 {counts0}; ev1-3 {first3}")
    # check the A1 V3 probe agrees with round-2 V3 at events 0-3
    for s in SEEDS:
        r2 = load(ROUND2, f"resnet18_adam_V3_eval_seed{s}")
        same = all(r2["growth"][k]["first_order_improvements"] == runs["V3"][s]["growth"][k]["first_order_improvements"] for k in range(4))
        print(f"round-2 V3 vs A1 V3 seed {s}: improvements equal through event 3: {same}")

    print("\n== B6 side numbers: score vs realised (events 1-3, 24 probes) ==")
    top_diff = {"eval": 0, "train": 0}
    stage_diff = {"eval": 0, "train": 0}
    total = 0
    realised_means = {}
    nan_count = 0
    for arm in ARMS:
        values_eval = []
        for s in SEEDS:
            for k in (1, 2, 3):
                g = runs[arm][s]["growth"][k]
                improvements = g["first_order_improvements"]
                top_score = max(range(8), key=lambda i: improvements[i])
                total += 1
                for mode in ("eval", "train"):
                    d = drops(g, mode)
                    top_drop = max(range(8), key=lambda i: d[i])
                    if top_drop != top_score:
                        top_diff[mode] += 1
                    realised, _, den = realised_lead(g, mode)
                    if math.isnan(realised):
                        nan_count += 1
                    if (score_lead(g)[0] > 1) != (realised > 1):
                        stage_diff[mode] += 1
                    if mode == "eval":
                        values_eval.append(realised)
        realised_means[arm] = (np.mean(values_eval), min(values_eval), max(values_eval))
    print(f"events {total}; top layer differs eval {top_diff['eval']} train {top_diff['train']}; "
          f"stage call differs eval {stage_diff['eval']} train {stage_diff['train']}; nan realised {nan_count}")
    for arm, (mean, lo, hi) in realised_means.items():
        print(f"  realised eval lead {arm}: mean {mean:.3f} range {lo:.3f}-{hi:.3f}; mean score lead "
              f"{np.mean([lead[arm][s][k] for s in SEEDS for k in (1, 2, 3)]):.3f}")
    print("realised eval and train leads per arm, seed, event 1-3")
    for arm in ARMS:
        for s in SEEDS:
            ev = [realised_lead(runs[arm][s]["growth"][k], "eval")[0] for k in (1, 2, 3)]
            tr = [realised_lead(runs[arm][s]["growth"][k], "train")[0] for k in (1, 2, 3)]
            print(f"  {arm} s{s}: eval {fmt(ev)} train {fmt(tr)}")
    # check that baseline caveat does not apply: variant of line search
    variants = {runs[arm][s]["growth"][k]["line_search_all"]["variant"] for arm in ARMS for s in SEEDS for k in range(4)}
    same_train = all(
        runs[arm][s]["growth"][k]["line_search_all"]["loss_best_train"] == runs[arm][s]["growth"][k]["line_search_all"]["loss_best_train_installed"]
        for arm in ARMS for s in SEEDS for k in range(4)
    )
    print("line-search variants:", variants, "| loss_best_train == installed everywhere:", same_train)


if __name__ == "__main__":
    main()


def addendum() -> None:
    """Second pass: alternative 'next record' reading, digits, and B2 block openings."""
    runs = {arm: {s: load(STAGE_A, pattern.format(s=s)) for s in SEEDS} for arm, pattern in ARMS.items()}
    print("\n== Addendum: regrowth gain at the record one epoch after install (epochs 5 and 7) ==")
    for arm in ARMS:
        gains, dead, total = [], 0, 0
        for s in SEEDS:
            for k in (1, 2):
                record = runs[arm][s]["epochs"][2 * (k + 1)]  # epoch 2(k+1)+1
                assert record["epoch"] == 2 * (k + 1) + 1
                entry = channel(record["channels"], k)
                gains.append(entry["gain_new"])
                dead += entry["dead_fraction_new"] >= 0.5
                total += 1
        print(f"{arm:7s} gain {min(gains):.5f}-{max(gains):.5f} dead {dead}/{total} values {fmt(gains, 5)}")
    print("\n== Addendum: epoch-8 train-loss contrasts, 6 digits ==")
    for a in ("fgf1", "rgf1"):
        print(a, "- gf1:", [round(runs[a][s]["epochs"][7]["train_loss"] - runs["gf1"][s]["epochs"][7]["train_loss"], 6) for s in SEEDS])
    for arm in ("fgf1", "rgf1", "gf1"):
        print(arm, [round(runs[arm][s]["epochs"][7]["train_loss"], 6) for s in SEEDS])
    print("\n== Addendum: numerator vs denominator split of the 2x2 effects (log2) ==")
    for k in (2, 3):
        for s in SEEDS:
            parts = {arm: score_lead(runs[arm][s]["growth"][k]) for arm in ("V3", "rgf1", "fgf1", "gf1")}
            num = {arm: math.log2(p[3]) for arm, p in parts.items()}
            den = {arm: math.log2(p[4]) for arm, p in parts.items()}
            first_num = 0.5 * ((num["V3"] - num["fgf1"]) + (num["rgf1"] - num["gf1"]))
            first_den = -0.5 * ((den["V3"] - den["fgf1"]) + (den["rgf1"] - den["gf1"]))
            reg_num = 0.5 * ((num["V3"] - num["rgf1"]) + (num["fgf1"] - num["gf1"]))
            reg_den = -0.5 * ((den["V3"] - den["rgf1"]) + (den["fgf1"] - den["gf1"]))
            print(f"ev{k} s{s}: first-install effect = numerator {first_num:+.2f} + denominator {first_den:+.2f}; "
                  f"regrowth effect = numerator {reg_num:+.2f} + denominator {reg_den:+.2f}")
    print("\n== Addendum: crossing F* by event, per seed (trend check) ==")
    for s in SEEDS:
        values = []
        for k in (2, 3):
            hi = score_lead(runs["fgf0.7"][s]["growth"][k])[0]
            lo = score_lead(runs["fgf1"][s]["growth"][k])[0]
            values.append(0.7 + 0.3 * (hi - 1) / (hi - lo))
        print(f"seed {s}: F* event 2 {values[0]:.3f} event 3 {values[1]:.3f} ({'down' if values[1] < values[0] else 'up'})")
    print("\n== Addendum: gain ranges of V3 / fgf0.2 / fgf0.3 first install by epoch (do they overlap?) ==")
    for epoch in (4, 6, 8):
        cells = []
        for arm in ("V3", "fgf0.2", "fgf0.3"):
            values = [channel(runs[arm][s]["epochs"][epoch - 1]["channels"], 0)["gain_new"] for s in SEEDS]
            cells.append(f"{arm} {min(values):.3f}-{max(values):.3f}")
        print(f"epoch {epoch}: " + " | ".join(cells))
    print("\n== Addendum: block openings in V3's sequence inside events 1-19 (B2 replays) ==")
    for s in SEEDS:
        layers = [g["layer_index"] for g in load(ROUND2, f"resnet18_adam_V3_eval_seed{s}")["growth"]]
        openings = {}
        for event, layer in enumerate(layers):
            openings.setdefault(layer, event)
        print(f"seed {s}: first growth event per layer {openings}")
    rg = load(ROUND3, "resnet18_adam_V3_eval_seed2_rgf0.2_replay-V3")
    for k in (6, 7, 8, 9):
        g = rg["growth"][k]
        print(f"round-3 rgf0.2_replay-V3 seed 2 event {k}: layer {g['layer_index']} floor {g.get('gain_floor')}")


addendum()


def addendum2() -> None:
    """Simple effects of the 2x2, and rgf0.2 (round 3) as a third regrowth-gain level through event 3."""
    runs = {arm: {s: load(STAGE_A, pattern.format(s=s)) for s in SEEDS} for arm, pattern in ARMS.items()}
    lead = {arm: {s: [score_lead(g)[0] for g in runs[arm][s]["growth"]] for s in SEEDS} for arm in ARMS}
    print("\n== Addendum 2: simple effects (log2 fold) ==")
    for k in (1, 2, 3):
        rows = {
            "first|tiny reg (V3/fgf1)": [math.log2(lead["V3"][s][k] / lead["fgf1"][s][k]) for s in SEEDS],
            "first|floored reg (rgf1/gf1)": [math.log2(lead["rgf1"][s][k] / lead["gf1"][s][k]) for s in SEEDS],
            "reg|tiny first (V3/rgf1)": [math.log2(lead["V3"][s][k] / lead["rgf1"][s][k]) for s in SEEDS],
            "reg|floored first (fgf1/gf1)": [math.log2(lead["fgf1"][s][k] / lead["gf1"][s][k]) for s in SEEDS],
        }
        print(f"event {k}: " + "; ".join(f"{name} {fmt(values, 2)}" for name, values in rows.items()))
    print("\n== Addendum 2: regrowth gain levels at fixed tiny first install: V3 (dead tiny), rgf0.2 (round 3), rgf1 ==")
    for s in SEEDS:
        rg = load(ROUND3, f"resnet18_adam_V3_eval_seed{s}_rgf0.2_replay-V3")
        rg_leads = [score_lead(g)[0] for g in rg["growth"][:4]]
        same0 = rg["growth"][0]["first_order_improvements"] == runs["V3"][s]["growth"][0]["first_order_improvements"]
        same1 = rg["growth"][1]["first_order_improvements"] == runs["V3"][s]["growth"][1]["first_order_improvements"]
        layers = [g["layer_index"] for g in rg["growth"][:4]]
        print(f"seed {s}: layers {layers}, ev0/ev1 improvements equal to V3: {same0}/{same1}; "
              f"ev1-3 V3 {fmt(lead['V3'][s][1:4], 2)} | rgf0.2 {fmt(rg_leads[1:4], 2)} | rgf1 {fmt(lead['rgf1'][s][1:4], 2)}")
        for k in (1, 2):
            record = rg["epochs"][2 * (k + 1)]
            entry = channel(record["channels"], k)
            print(f"   rgf0.2 s{s} ev{k}: gain at epoch {record['epoch']} {entry['gain_new']:.4f} dead_frac {entry.get('dead_fraction_new')}")


addendum2()
