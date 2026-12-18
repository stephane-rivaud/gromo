"""Independent verification of the round-4 question-3 answer (B2: first install against regrowths).

Reads only the JSON files. Prints every number a check rests on, with its run and event.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

EVIDENCE = Path("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar")
SEEDS = (0, 1, 2)
STAGE0 = (0, 4)
OTHERS = (1, 2, 3, 5, 6, 7)

ARM_PATHS = {
    "V3": "followup/results/resnet18_adam_V3_eval_seed{s}.json",
    "rgf1": "round4/stageB/resnet18_adam_V3_eval_seed{s}_rgf1_replay-V3_lsall.json",
    "first1": "round4/stageB/resnet18_adam_V3_eval_seed{s}_fgf1_replay-V3_lsall.json",
    "gf1": "round3/results/resnet18_adam_V3_eval_seed{s}_gf1_replay-V3.json",
    "baseline": "followup/results/resnet18_adam_baseline_eval_seed{s}_replay-V3.json",
}
PROBE_PATHS = {
    "V3": "round4/stageA/resnet18_adam_V3_eval_seed{s}_forced_lsall_stop8.json",
    "rgf1": "round4/stageA/resnet18_adam_V3_eval_seed{s}_rgf1_forced_lsall_stop8.json",
    "first1": "round4/stageA/resnet18_adam_V3_eval_seed{s}_fgf1_forced_lsall_stop8.json",
    "gf1": "round4/stageA/resnet18_adam_V3_eval_seed{s}_gf1_forced_lsall_stop8.json",
}
ARMS = ("V3", "rgf1", "first1", "gf1", "baseline")


def load(relative: str, seed: int) -> dict:
    """Load one run's JSON."""
    path = EVIDENCE / relative.format(s=seed)
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def mean_sd(values: list[float]) -> str:
    """Mean and sample SD, formatted."""
    array = np.asarray(values, dtype=float)
    return f"{array.mean():+.2f} +- {array.std(ddof=1):.2f}"


def per_seed(values: list[float], fmt: str = "{:+.2f}") -> str:
    """Per-seed values joined by '/'."""
    return "/".join(fmt.format(v) for v in values)


def score_lead(improvements: list[float]) -> tuple[float, float, float]:
    """Stage-0 score lead: max over layers {0, 4} / max over the other six."""
    numerator = max(improvements[i] for i in STAGE0)
    denominator = max(improvements[i] for i in OTHERS)
    lead = numerator / denominator if denominator > 0 else math.nan
    return lead, numerator, denominator


def channel_entry(entries: list[dict], event: int) -> dict | None:
    """Channel-state entry of one tracked event."""
    for entry in entries:
        if entry.get("event") == event:
            return entry
    return None


def epoch_record(run: dict, epoch: int) -> dict:
    """Epoch record with epoch number ``epoch``."""
    matches = [record for record in run["epochs"] if record["epoch"] == epoch]
    assert len(matches) == 1, epoch
    return matches[0]


def is_dead_channelwise(entry: dict) -> bool | None:
    """At least half of the event's channels have beta/|gamma| < -3."""
    fraction = entry.get("dead_fraction_new")
    return None if fraction is None else fraction >= 0.5


def is_dead_proxy(entry: dict) -> bool:
    """Round-2 proxy: median beta / median |gamma| < -3."""
    return entry["bias_new"] / entry["gain_new"] < -3


def main() -> None:
    runs = {arm: {s: load(ARM_PATHS[arm], s) for s in SEEDS} for arm in ARMS}
    probes = {arm: {s: load(PROBE_PATHS[arm], s) for s in SEEDS} for arm in PROBE_PATHS}

    print("=" * 100)
    print("0. Run identity, status, mapping, sequence")
    for arm in ARMS:
        for s in SEEDS:
            run = runs[arm][s]
            config = run["config"]
            growth = run["growth"]
            print(
                f"{arm:8s} s{s} run={run['run']} status={run['status']} seed={config['seed']} variant={config['variant']} "
                f"opt={config['optimizer']} floor={config.get('identity_gain_floor')} scope={config.get('gain_floor_scope')} "
                f"force={config.get('force_from_run')} gpu={run['environment'].get('gpu')} events={len(growth)} "
                f"rejected={sum(g['rejected'] for g in growth)} epochs={len(run['epochs'])} "
                f"final_params={run['final_parameters']}"
            )
            assert config["seed"] == s
    # Layer sequences equal to V3's own
    for s in SEEDS:
        reference = [g["layer_index"] for g in runs["V3"][s]["growth"]]
        for arm in ARMS:
            sequence = [g["layer_index"] for g in runs[arm][s]["growth"]]
            print(f"seq s{s} {arm:8s} equal_to_V3={sequence == reference} stage0={sum(i in STAGE0 for i in sequence)}")
        print(f"  V3 s{s} sequence {reference}")

    print("=" * 100)
    print("1. Score leads, events 0-19, and counts of events 1-19 with lead > 1")
    leads: dict[str, dict[int, list[float]]] = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for s in SEEDS:
            values = []
            denominators = []
            for k, g in enumerate(runs[arm][s]["growth"]):
                lead, numerator, denominator = score_lead(g["first_order_improvements"])
                values.append(lead)
                denominators.append(denominator)
            leads[arm][s] = values
            count = sum(1 for k in range(1, 20) if values[k] > 1)
            count_ge = sum(1 for k in range(1, 20) if values[k] >= 1)
            free_stage0 = [k for k in range(1, 20) if runs[arm][s]["growth"][k]["free_choice_index"] in STAGE0]
            lead_above = [k for k in range(1, 20) if values[k] > 1]
            print(
                f"{arm:8s} s{s} count(lead>1, ev1-19)={count} (>=1: {count_ge}) events={lead_above} "
                f"free_choice_stage0={free_stage0} same={free_stage0 == lead_above} min_denominator={min(denominators):.3e}"
            )
            print("    leads: " + " ".join(f"{k}:{v:.2f}" for k, v in enumerate(values)))
    # event-0 tie between layers 0 and 4
    for arm in ARMS:
        for s in SEEDS:
            fo = runs[arm][s]["growth"][0]["first_order_improvements"]
            print(f"event0 {arm:8s} s{s} fo0={fo[0]:.6g} fo4={fo[4]:.6g} tie={fo[0] == fo[4]} free={runs[arm][s]['growth'][0]['free_choice_index']}")
    # Rule
    counts = {arm: [sum(1 for k in range(1, 20) if leads[arm][s][k] > 1) for s in SEEDS] for arm in ARMS}
    print("counts", counts)
    first_decides = all(c <= 2 for c in counts["first1"]) and all(c >= 9 for c in counts["rgf1"])
    regrowths_decide = all(c <= 2 for c in counts["rgf1"])
    regrowths_recreate = all(c >= 5 for c in counts["first1"]) and all(c >= 5 for c in counts["rgf1"])
    print(f"rule first-install-decides={first_decides} regrowths-decide={regrowths_decide} recreate={regrowths_recreate}")
    # maxima, geometric means over 4-19
    for arm in ARMS:
        maxima = []
        argmaxima = []
        geometric = []
        for s in SEEDS:
            window = leads[arm][s][4:20]
            maxima.append(max(window))
            argmaxima.append(4 + int(np.argmax(window)))
            geometric.append(float(np.exp(np.mean(np.log(window)))))
        print(
            f"{arm:8s} e1-4: " + " | ".join(per_seed([leads[arm][s][k] for s in SEEDS], "{:.2f}") for k in range(0, 5))
            + f" ; max e4-19 {per_seed(maxima, '{:.2f}')} at {argmaxima} ; geo-mean e4-19 {per_seed(geometric, '{:.2f}')}"
        )
    interaction_log = []
    for s in SEEDS:
        def lg(arm: str) -> float:
            return float(np.mean(np.log2(leads[arm][s][4:20])))
        interaction_log.append(lg("V3") - lg("first1") - lg("rgf1") + lg("gf1"))
    print(f"log2 lead interaction e4-19 (V3-first1-rgf1+gf1): {per_seed(interaction_log)}")
    # event 1 scores identical
    for s in SEEDS:
        a = runs["rgf1"][s]["growth"][1]["first_order_improvements"] == runs["V3"][s]["growth"][1]["first_order_improvements"]
        b = runs["first1"][s]["growth"][1]["first_order_improvements"] == runs["gf1"][s]["growth"][1]["first_order_improvements"]
        c = runs["rgf1"][s]["growth"][2]["first_order_improvements"] == runs["V3"][s]["growth"][2]["first_order_improvements"]
        print(f"s{s} event1 scores rgf1==V3 {a}, first1==gf1 {b}; event2 rgf1==V3 {c}")

    print("=" * 100)
    print("2. Accuracy")
    accuracy = {arm: [runs[arm][s]["final_test"]["accuracy"] * 100 for s in SEEDS] for arm in ARMS}
    for arm in ARMS:
        a = np.asarray(accuracy[arm])
        print(f"{arm:8s} {per_seed(accuracy[arm], '{:.2f}')}  mean {a.mean():.2f} +- {a.std(ddof=1):.2f}")

    def diff(a: str, b: str) -> list[float]:
        return [x - y for x, y in zip(accuracy[a], accuracy[b])]

    contrasts = {
        "first1 - gf1": diff("first1", "gf1"),
        "rgf1 - gf1": diff("rgf1", "gf1"),
        "V3 - first1": diff("V3", "first1"),
        "V3 - rgf1": diff("V3", "rgf1"),
        "gf1 - baseline": diff("gf1", "baseline"),
        "V3 - gf1": diff("V3", "gf1"),
        "V3 - baseline": diff("V3", "baseline"),
    }
    contrasts["sum of single costs"] = [x + y for x, y in zip(contrasts["first1 - gf1"], contrasts["rgf1 - gf1"])]
    contrasts["interaction"] = [v - f - r + g for v, f, r, g in zip(accuracy["V3"], accuracy["first1"], accuracy["rgf1"], accuracy["gf1"])]
    contrasts["main effect tiny first install"] = [(x + y) / 2 for x, y in zip(contrasts["V3 - first1"], contrasts["rgf1 - gf1"])]
    contrasts["main effect tiny regrowths"] = [(x + y) / 2 for x, y in zip(contrasts["V3 - rgf1"], contrasts["first1 - gf1"])]
    for name, values in contrasts.items():
        print(f"{name:32s} {per_seed(values)}   {mean_sd(values)}")
    ratio = [x / y for x, y in zip(contrasts["sum of single costs"], contrasts["V3 - gf1"])]
    print(f"sum / (V3 - gf1) = {per_seed(ratio, '{:.2f}')}")
    print(f"rgf1 - gf1 signs: {[np.sign(v) for v in contrasts['rgf1 - gf1']]}")

    print("=" * 100)
    print("3. Mechanism: event-0 channels median |gamma|")
    for arm in ARMS:
        rows = []
        installed = [runs[arm][s]["growth"][0]["channels_installed"]["gain_new"] for s in SEEDS]
        rows.append("install " + per_seed(installed, "{:.3f}"))
        for epoch in (4, 6, 8, 20, 50):
            values = [channel_entry(epoch_record(runs[arm][s], epoch)["channels"], 0)["gain_new"] for s in SEEDS]
            rows.append(f"ep{epoch} " + per_seed(values, "{:.3f}"))
        print(f"{arm:8s} " + " ; ".join(rows))
    print("first-install events and floors")
    for arm in ARMS:
        for s in SEEDS:
            run = runs[arm][s]
            firsts = [k for k, g in enumerate(run["growth"]) if g["channel_range"][0] == 0]
            floors = [(k, (g.get("gain_floor") or {}).get("raised")) for k, g in enumerate(run["growth"])]
            raised = [k for k, r in floors if r]
            print(f"  {arm:8s} s{s} first installs {firsts} raised-by-floor events {raised}")
    # other first installs gains (events other than 0)
    for arm in ("V3", "rgf1", "first1", "gf1"):
        for s in SEEDS:
            run = runs[arm][s]
            firsts = [k for k, g in enumerate(run["growth"]) if g["channel_range"][0] == 0 and k > 0]
            out = []
            for k in firsts:
                inst = run["growth"][k]["channels_installed"]["gain_new"]
                end = channel_entry(epoch_record(run, 50)["channels"], k)["gain_new"]
                out.append(f"e{k}: {inst:.3g}->{end:.3g}")
            print(f"  later first installs {arm:8s} s{s}: {out}")

    print("Regrowths: medians over the run's regrowths")
    for arm in ARMS:
        for s in SEEDS:
            run = runs[arm][s]
            regrowths = [k for k, g in enumerate(run["growth"]) if g["channel_range"][0] > 0]
            install = []
            plus2 = []
            end = []
            dead_plus2_cw = dead_end_cw = dead_plus2_px = dead_end_px = 0
            cw_available = True
            dead_any_record_cw = 0
            for k in regrowths:
                g = run["growth"][k]
                install.append(g["channels_installed"]["gain_new"])
                e2 = channel_entry(epoch_record(run, g["epoch"] + 2)["channels"], k)
                e50 = channel_entry(epoch_record(run, 50)["channels"], k)
                plus2.append(e2["gain_new"])
                end.append(e50["gain_new"])
                d2 = is_dead_channelwise(e2)
                d50 = is_dead_channelwise(e50)
                if d2 is None:
                    cw_available = False
                else:
                    dead_plus2_cw += d2
                    dead_end_cw += d50
                    ever = any(
                        is_dead_channelwise(channel_entry(r["channels"], k))
                        for r in run["epochs"] if r["epoch"] > g["epoch"]
                    )
                    dead_any_record_cw += ever
                dead_plus2_px += is_dead_proxy(e2)
                dead_end_px += is_dead_proxy(e50)
            cw = (f"dead(channelwise) +2 {dead_plus2_cw} ep50 {dead_end_cw} any-record {dead_any_record_cw}"
                  if cw_available else "dead(channelwise) n/a")
            print(
                f"{arm:8s} s{s} n={len(regrowths)} install {np.median(install):.2e} +2 {np.median(plus2):.2e} "
                f"ep50 {np.median(end):.2e} ; {cw} ; dead(proxy) +2 {dead_plus2_px} ep50 {dead_end_px}"
            )

    print("Final ablation (cost in pt = reference - ablated; raw ; recalibrated)")
    for arm in ("rgf1", "first1"):
        for s in SEEDS:
            ablation = runs[arm][s]["final_ablation"]
            reference = ablation["reference"]
            check_ok = (ablation["check"]["accuracy"] == runs[arm][s]["final_test"]["accuracy"]
                        and ablation["check"]["loss"] == runs[arm][s]["final_test"]["loss"])
            groups = ablation["groups"]
            print(f"  {arm} s{s} groups {list(groups)} check_ok={check_ok} ref acc {reference['accuracy']:.4f} recal {reference['recalibrated_accuracy']:.4f}")
            for name, group in groups.items():
                if "same_as" in group and group["same_as"]:
                    print(f"     {name}: same as {group['same_as']} events {group['events']}")
                    continue
                raw = (reference["accuracy"] - group["accuracy"]) * 100
                recal = (reference["recalibrated_accuracy"] - group["recalibrated_accuracy"]) * 100
                print(f"     {name}: events {group['events']} raw {raw:+.2f} recal {recal:+.2f}")
            event0 = [e for e in ablation["events"] if e["events"] == [0]][0]
            print(f"     event0: raw {(reference['accuracy'] - event0['accuracy']) * 100:+.2f} "
                  f"recal {(reference['recalibrated_accuracy'] - event0['recalibrated_accuracy']) * 100:+.2f}")

    print("=" * 100)
    print("4. A2 probes against B2 / comparators")
    for arm in PROBE_PATHS:
        for s in SEEDS:
            probe = probes[arm][s]
            full = runs[arm][s]
            same_epochs = all(
                probe["epochs"][j][key] == full["epochs"][j][key]
                for j in range(8) for key in ("train_loss", "test_accuracy", "test_loss")
            )
            same_growth = all(
                probe["growth"][k]["first_order_improvements"] == full["growth"][k]["first_order_improvements"]
                and probe["growth"][k]["amplitude"] == full["growth"][k]["amplitude"]
                and probe["growth"][k]["layer_index"] == full["growth"][k]["layer_index"]
                for k in range(4)
            )
            same_lsall = all(
                probe["growth"][k].get("line_search_all", {}).get("curves")
                == full["growth"][k].get("line_search_all", {}).get("curves")
                for k in range(4)
            ) if "line_search_all" in full["growth"][0] else "n/a (full run has no lsall)"
            probe_leads = [score_lead(probe["growth"][k]["first_order_improvements"])[0] for k in range(4)]
            count = sum(1 for k in (1, 2, 3) if probe_leads[k] > 1)
            print(
                f"{arm:8s} s{s} probe={probe['run']} status={probe['status']} n_events={len(probe['growth'])} "
                f"same epochs1-8={same_epochs} same growth0-3={same_growth} same lsall={same_lsall} "
                f"leads e0-3 {per_seed(probe_leads, '{:.2f}')} count e1-3 {count}"
            )
    for arm in ("V3", "rgf1", "first1", "gf1"):
        early = [sum(1 for k in (1, 2, 3) if leads[arm][s][k] > 1) for s in SEEDS]
        late = [sum(1 for k in range(4, 20) if leads[arm][s][k] > 1) for s in SEEDS]
        print(f"{arm:8s} full-run counts e1-3 {early} e4-19 {late}")
    train8 = {arm: [epoch_record(probes[arm][s], 8)["train_loss"] for s in SEEDS] for arm in PROBE_PATHS}
    for arm in PROBE_PATHS:
        print(f"epoch-8 train loss {arm:8s} {per_seed(train8[arm], '{:.4f}')}")
    first_effect = [((train8["V3"][i] - train8["first1"][i]) + (train8["rgf1"][i] - train8["gf1"][i])) / 2 for i in range(3)]
    regrowth_effect = [((train8["V3"][i] - train8["rgf1"][i]) + (train8["first1"][i] - train8["gf1"][i])) / 2 for i in range(3)]
    print(f"epoch-8 train loss main effect tiny first install {per_seed(first_effect, '{:+.4f}')}")
    print(f"epoch-8 train loss main effect tiny regrowths    {per_seed(regrowth_effect, '{:+.4f}')}")
    simple = {
        "V3-first1": [train8["V3"][i] - train8["first1"][i] for i in range(3)],
        "rgf1-gf1": [train8["rgf1"][i] - train8["gf1"][i] for i in range(3)],
        "V3-rgf1": [train8["V3"][i] - train8["rgf1"][i] for i in range(3)],
        "first1-gf1": [train8["first1"][i] - train8["gf1"][i] for i in range(3)],
    }
    for name, values in simple.items():
        print(f"  epoch-8 train loss {name}: {per_seed(values, '{:+.4f}')}")
    acc8 = {arm: [epoch_record(probes[arm][s], 8)["test_accuracy"] * 100 for s in SEEDS] for arm in PROBE_PATHS}
    for arm in PROBE_PATHS:
        print(f"epoch-8 test acc {arm:8s} {per_seed(acc8[arm], '{:.2f}')}")

    print("=" * 100)
    print("5. Trigger supplements (B6 / B1)")
    for arm in ("rgf1", "first1"):
        for s in SEEDS:
            run = runs[arm][s]
            differ_eval = differ_train = stage_eval = stage_train = 0
            realised_above = 0
            for k, g in enumerate(run["growth"]):
                search = g["line_search_all"]
                fo = g["first_order_improvements"]
                drop_eval = [search["loss_before_eval"] - x for x in search["loss_best_eval"]]
                drop_train = [search["loss_before_train"] - x for x in search["loss_best_train_installed"]]
                top_score = int(np.argmax(fo))
                top_eval = int(np.argmax(drop_eval))
                top_train = int(np.argmax(drop_train))
                differ_eval += top_score != top_eval
                differ_train += top_score != top_train
                stage_eval += (top_score in STAGE0) != (top_eval in STAGE0)
                stage_train += (top_score in STAGE0) != (top_train in STAGE0)
                if k >= 1:
                    d = max(drop_eval[i] for i in OTHERS)
                    realised = max(drop_eval[i] for i in STAGE0) / d if d > 0 else math.nan
                    realised_above += realised > 1
            print(f"{arm:8s} s{s} top layer differs eval {differ_eval}/20 train {differ_train}/20 ; "
                  f"stage-level differs eval {stage_eval}/20 train {stage_train}/20 ; realised eval lead>1 ev1-19 {realised_above}")
    # B1: regrowths followed by a same-block growth
    for arm in ("first1", "rgf1"):
        for s in SEEDS:
            run = runs[arm][s]
            growth = run["growth"]
            followed = dead_before = 0
            s_stars = []
            fan_ratios = []
            for k, g in enumerate(growth):
                if g["channel_range"][0] == 0:
                    continue
                later = [j for j in range(k + 1, len(growth)) if growth[j]["layer_index"] == g["layer_index"]]
                if not later:
                    continue
                j = later[0]
                followed += 1
                before = channel_entry(epoch_record(run, growth[j]["epoch"])["channels"], k)
                after = channel_entry(growth[j]["channels_after_growth"], k)
                dead_before += bool(is_dead_channelwise(before))
                s_stars.append(growth[j]["amplitude"])
                fan_ratios.append(after["fan_out_new"] / before["fan_out_new"])
            print(f"{arm:8s} s{s} regrowths followed by same-block growth {followed}, dead before it {dead_before}; "
                  f"next s* range {min(s_stars):.3g}-{max(s_stars):.3g}; fan-out ratio range {min(fan_ratios):.4f}-{max(fan_ratios):.4f}")
            if arm == "rgf1":
                big = [(s_, r) for s_, r in zip(s_stars, fan_ratios) if s_ >= 1]
                print(f"   rgf1 s{s} followed at s*>=1: {len(big)} fan-out ratios {[round(r, 3) for _, r in big]}")
    print("final parameters (M):")
    for arm in ARMS:
        print(f"  {arm:8s} " + per_seed([runs[arm][s]["final_parameters"] / 1e6 for s in SEEDS], "{:.3f}"))


if __name__ == "__main__":
    main()


def extra() -> None:
    """Borderline leads, scale dependence of the interaction, and its t statistic."""
    runs = {arm: {s: load(ARM_PATHS[arm], s) for s in SEEDS} for arm in ARMS}
    print("=" * 100)
    print("6. Extra checks")
    for arm in ARMS:
        for s in SEEDS:
            for k, g in enumerate(runs[arm][s]["growth"]):
                lead = score_lead(g["first_order_improvements"])[0]
                if k >= 1 and abs(lead - 1) < 0.02:
                    print(f"  borderline lead {arm} s{s} e{k}: {lead:.5f}")
    error = {arm: [100 - runs[arm][s]["final_test"]["accuracy"] * 100 for s in SEEDS] for arm in ARMS}
    log_error = {arm: np.log(error[arm]) for arm in ARMS}
    interaction = log_error["V3"] - log_error["first1"] - log_error["rgf1"] + log_error["gf1"]
    single = (log_error["first1"] - log_error["gf1"]) + (log_error["rgf1"] - log_error["gf1"])
    total = log_error["V3"] - log_error["gf1"]
    print(f"  log-error interaction {per_seed(list(interaction), '{:+.3f}')} ; sum of singles / total {per_seed(list(single / total), '{:.2f}')}")
    accuracy = {arm: np.array([runs[arm][s]["final_test"]["accuracy"] * 100 for s in SEEDS]) for arm in ARMS}
    inter = accuracy["V3"] - accuracy["first1"] - accuracy["rgf1"] + accuracy["gf1"]
    t = inter.mean() / (inter.std(ddof=1) / math.sqrt(3))
    print(f"  accuracy interaction t (df 2) = {t:.2f}")
    for name, values in (("first1-gf1", accuracy["first1"] - accuracy["gf1"]), ("rgf1-gf1", accuracy["rgf1"] - accuracy["gf1"])):
        print(f"  {name} t (df 2) = {values.mean() / (values.std(ddof=1) / math.sqrt(3)):.2f}")


extra()
