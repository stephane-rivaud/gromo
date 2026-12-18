"""Round 4, question 5 (SGD and gain 1): B3 full runs against round-3 SGD arms.

On Adam V3's layer sequence, seeds 0-2, eval scoring, SGD lr 0.05, wd 5e-4:
- SGD gf1 (B3, new):  round4/stageB/resnet18_sgd_V3_eval_seed{s}_gf1_replay-adam-V3_lsall
- SGD V3 (round 3):   round3/results/resnet18_sgd_V3_eval_seed{s}_replay-adam-V3
- SGD baseline (r3):  round3/results/resnet18_sgd_baseline_eval_seed{s}_replay-adam-V3
Adam comparators on the same sequence:
- Adam gf1 (round 3): round3/results/resnet18_adam_V3_eval_seed{s}_gf1_replay-V3
- Adam V3 (round 2):  followup/results/resnet18_adam_V3_eval_seed{s} (the sequence's source)
- Adam baseline (r2): followup/results/resnet18_adam_baseline_eval_seed{s}_replay-V3

Reads only JSON files; writes nothing (stdout is redirected to q5.txt).

Conventions
-----------
- Layer order: 0 S0B0, 1 S1B0, 2 S2B0, 3 S3B0, 4 S0B1, 5 S1B1, 6 S2B1, 7 S3B1.
  Stage 0 = {0, 4}.
- Score lead = max first_order_improvements over stage 0 / max over the six others.
- Realised lead = the same ratio with loss drops from line_search_all
  (drop = loss_before - loss_best; positive = the loss goes down). Eval mode:
  loss_best_eval. Train mode: loss_best_train_installed.
- Recovered fraction (plan, question 5) = (gf1 - V3) / (baseline - V3) of final
  test accuracy, per seed.
- Event k grows at the end of epoch 2(k+1). epochs[j]["channels"] is recorded just
  before that epoch's growth, so the record of epoch 2(k+1)+1 is the state after
  one epoch of training following install k, and the record of epoch 2(k+1)+2 the
  state after two epochs, before growth k+1.
- Mean +- SD: sample SD (ddof = 1) over the 3 seeds.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

EVIDENCE = Path("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar")
ROUND2 = EVIDENCE / "followup" / "results"
ROUND3 = EVIDENCE / "round3" / "results"
STAGE_A = EVIDENCE / "round4" / "stageA"
STAGE_B = EVIDENCE / "round4" / "stageB"

STAGE0 = (0, 4)
OTHERS = (1, 2, 3, 5, 6, 7)
LAYER_NAMES = ["S0B0", "S1B0", "S2B0", "S3B0", "S0B1", "S1B1", "S2B1", "S3B1"]
SEEDS = (0, 1, 2)
MISSING: list[str] = []

ARMS: dict[str, tuple[Path, str]] = {
    "SGD gf1": (STAGE_B, "resnet18_sgd_V3_eval_seed{s}_gf1_replay-adam-V3_lsall"),
    "SGD V3": (ROUND3, "resnet18_sgd_V3_eval_seed{s}_replay-adam-V3"),
    "SGD baseline": (ROUND3, "resnet18_sgd_baseline_eval_seed{s}_replay-adam-V3"),
    "Adam gf1": (ROUND3, "resnet18_adam_V3_eval_seed{s}_gf1_replay-V3"),
    "Adam V3": (ROUND2, "resnet18_adam_V3_eval_seed{s}"),
    "Adam baseline": (ROUND2, "resnet18_adam_baseline_eval_seed{s}_replay-V3"),
}
PROBES: dict[str, tuple[Path, str]] = {
    "SGD gf1 probe (A1)": (STAGE_A, "resnet18_sgd_V3_eval_seed{s}_gf1_forced_lsall_stop8"),
    "SGD V3 probe (A1)": (STAGE_A, "resnet18_sgd_V3_eval_seed{s}_forced_lsall_stop8"),
}

# Spreads the CIFAR note reports (pt), used only to flag unstable denominators.
NOTE_SPREADS = {
    "within-arm SD, median (note 'Setup')": 0.20,
    "within-arm SD, max (note 'Setup')": 0.76,
    "paired SD at the SGD spread (note, round 2 next experiments)": 0.95,
}


def load(directory: Path, name: str) -> dict | None:
    """Load one run's JSON, or record it as missing and return None."""
    path = directory / f"{name}.json"
    if not path.exists():
        MISSING.append(str(path))
        return None
    with path.open() as handle:
        return json.load(handle)


def fmt(value: float | None, digits: int = 2) -> str:
    """Format a number, None, inf or nan."""
    if value is None:
        return "None"
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    if isinstance(value, float) and math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return f"{value:.{digits}f}"


def mean_sd(values: list[float], digits: int = 2) -> str:
    """'mean +- sd' over finite values (sample SD)."""
    finite = [v for v in values if v is not None and math.isfinite(v)]
    if not finite:
        return "n/a"
    if len(finite) == 1:
        return f"{finite[0]:.{digits}f}"
    return f"{np.mean(finite):.{digits}f} +- {np.std(finite, ddof=1):.{digits}f}"


def score_lead(improvements: list[float]) -> float:
    """Stage-0 score lead."""
    stage0 = max(improvements[i] for i in STAGE0)
    other = max(improvements[i] for i in OTHERS)
    return stage0 / other if other > 0 else math.inf


def realised_drops(search: dict, mode: str) -> list[float]:
    """Loss drop per layer from line_search_all (positive = the loss goes down)."""
    if mode == "eval":
        before, best = search["loss_before_eval"], search["loss_best_eval"]
    else:
        before, best = search["loss_before_train"], search["loss_best_train_installed"]
    return [math.nan if loss is None else before - loss for loss in best]


def realised_lead(search: dict, mode: str) -> float:
    """Realised stage-0 lead in eval or installed-train mode."""
    drops = realised_drops(search, mode)
    stage0 = max(drops[i] for i in STAGE0)
    other = max(drops[i] for i in OTHERS)
    if other <= 0:
        return math.inf if stage0 > 0 else math.nan
    return stage0 / other


def channel_entry(entries: list[dict], event: int) -> dict | None:
    """The tracked-channel entry of one event in an epoch or growth record."""
    for entry in entries or []:
        if entry.get("event") == event:
            return entry
    return None


def epoch_record(run: dict, epoch: int) -> dict | None:
    """The epoch record with this 1-based epoch number."""
    for record in run["epochs"]:
        if record["epoch"] == epoch:
            return record
    return None


def main() -> None:
    """Run all four parts and print the results."""
    runs = {arm: {s: load(d, pattern.format(s=s)) for s in SEEDS} for arm, (d, pattern) in ARMS.items()}
    probes = {arm: {s: load(d, pattern.format(s=s)) for s in SEEDS} for arm, (d, pattern) in PROBES.items()}

    print("=" * 100)
    print("Q5. SGD and gain 1, on Adam V3's sequence")
    print("=" * 100)
    print("\nFiles:")
    for arm, (directory, pattern) in {**ARMS, **PROBES}.items():
        print(f"  {arm:20s} {directory.relative_to(EVIDENCE)}/{pattern}.json")
    if MISSING:
        print("\nMISSING FILES:")
        for path in MISSING:
            print("  ", path)

    # ------------------------------------------------------------------
    print("\n" + "-" * 100)
    print("0. Data quality")
    print("-" * 100)
    sequences = {}
    for s in SEEDS:
        source = runs["Adam V3"][s]
        sequences[s] = [g["layer_index"] for g in source["growth"]]
        stage0 = sum(1 for layer in sequences[s] if layer in STAGE0)
        print(f"seed {s}: Adam V3 sequence ({stage0}/20 in stage 0): {sequences[s]}")
    print()
    print(f"{'arm':15s} {'seed':>4s} {'status':>7s} {'gpu':>27s} {'#growth':>7s} {'same seq':>8s} "
          f"{'forced':>6s} {'rejected':>8s} {'final acc':>9s}")
    for arm, by_seed in runs.items():
        for s, run in by_seed.items():
            if run is None:
                print(f"{arm:15s} {s:4d} MISSING")
                continue
            layers = [g["layer_index"] for g in run["growth"]]
            forced = sum(1 for g in run["growth"] if g.get("forced"))
            rejected = sum(1 for g in run["growth"] if g.get("rejected"))
            print(f"{arm:15s} {s:4d} {run['status']:>7s} {run['environment']['gpu']:>27s} {len(run['growth']):7d} "
                  f"{str(layers == sequences[s]):>8s} {forced:6d} {rejected:8d} "
                  f"{100 * run['final_test']['accuracy']:9.2f}")
    print("\nGain floor in the gf1 arms (raised channels / added neurons per event, factor medians):")
    for arm in ("SGD gf1", "Adam gf1"):
        for s in SEEDS:
            run = runs[arm][s]
            raised = [g["gain_floor"]["raised"] if g.get("gain_floor") else None for g in run["growth"]]
            added = [g["added_neurons"] for g in run["growth"]]
            factors = [g["gain_floor"]["factor_median"] for g in run["growth"] if g.get("gain_floor")]
            all_raised = all(r == a for r, a in zip(raised, added))
            print(f"  {arm:9s} seed {s}: every new channel raised at every event: {all_raised}; "
                  f"added {sum(added)} neurons; factor median range {min(factors):.1f}-{max(factors):.1f}")
            if not all_raised:
                print(f"    raised {raised}\n    added  {added}")
    print("\nB3 final_ablation check equals final_test:")
    for s in SEEDS:
        run = runs["SGD gf1"][s]
        ablation = run.get("final_ablation")
        if ablation is None:
            print(f"  seed {s}: no final_ablation")
            continue
        same = (ablation["check"]["accuracy"] == run["final_test"]["accuracy"]
                and ablation["check"]["loss"] == run["final_test"]["loss"])
        print(f"  seed {s}: {same} (reference raw {100 * ablation['reference']['accuracy']:.2f}%, "
              f"recalibrated {100 * ablation['reference']['recalibrated_accuracy']:.2f}%)")
    print("\nTwin spot check, B3 against its A1 probe and round-3 SGD V3 against its A1 probe, through epoch 8:")
    for full_arm, probe_arm in (("SGD gf1", "SGD gf1 probe (A1)"), ("SGD V3", "SGD V3 probe (A1)")):
        for s in SEEDS:
            full, probe = runs[full_arm][s], probes[probe_arm][s]
            if full is None or probe is None:
                print(f"  {full_arm} seed {s}: missing")
                continue
            keys = ("train_loss", "test_loss", "test_accuracy")
            epochs_equal = all(
                all(full["epochs"][j][k] == probe["epochs"][j][k] for k in keys) for j in range(8)
            )
            growth_keys = ("amplitude", "first_order_improvements", "loss_installed_eval", "loss_installed_train")
            growth_equal = all(
                all(full["growth"][k][key] == probe["growth"][k][key] for key in growth_keys) for k in range(4)
            )
            print(f"  {full_arm:8s} seed {s}: epochs 1-8 equal {epochs_equal}; events 0-3 equal {growth_equal}")

    # ------------------------------------------------------------------
    print("\n" + "-" * 100)
    print("1. Recovered fraction (gf1 - V3) / (baseline - V3), SGD, final test accuracy")
    print("-" * 100)
    accuracy = {arm: {s: 100 * runs[arm][s]["final_test"]["accuracy"] for s in SEEDS} for arm in runs}
    print(f"{'seed':>4s} {'gf1 %':>7s} {'V3 %':>7s} {'base %':>7s} {'D=base-V3':>10s} {'N=gf1-V3':>9s} "
          f"{'f=N/D':>7s} {'gf1-base':>9s} {'gf1 - 0.75 line':>16s} {'gf1 - 0.25 line':>16s}")
    fractions: dict[str, list[float]] = {}
    for optimiser in ("SGD", "Adam"):
        fractions[optimiser] = []
        print(f"  {optimiser}:")
        for s in SEEDS:
            gf1 = accuracy[f"{optimiser} gf1"][s]
            v3 = accuracy[f"{optimiser} V3"][s]
            base = accuracy[f"{optimiser} baseline"][s]
            denominator = base - v3
            numerator = gf1 - v3
            fraction = numerator / denominator
            fractions[optimiser].append(fraction)
            line75 = v3 + 0.75 * denominator
            line25 = v3 + 0.25 * denominator
            print(f"{s:4d} {gf1:7.2f} {v3:7.2f} {base:7.2f} {denominator:10.2f} {numerator:9.2f} "
                  f"{fraction:7.3f} {gf1 - base:9.2f} {gf1 - line75:16.2f} {gf1 - line25:16.2f}")
        diffs = {
            "D = base - V3": [accuracy[f"{optimiser} baseline"][s] - accuracy[f"{optimiser} V3"][s] for s in SEEDS],
            "N = gf1 - V3": [accuracy[f"{optimiser} gf1"][s] - accuracy[f"{optimiser} V3"][s] for s in SEEDS],
            "gf1 - base": [accuracy[f"{optimiser} gf1"][s] - accuracy[f"{optimiser} baseline"][s] for s in SEEDS],
        }
        for label, values in diffs.items():
            print(f"     {label:14s}: {' / '.join(f'{v:+.2f}' for v in values)} pt, mean {mean_sd(values)}")
        print(f"     fraction      : {' / '.join(f'{v:.3f}' for v in fractions[optimiser])}, "
              f"mean {mean_sd(fractions[optimiser], 3)}")
        at_least_75 = sum(1 for f in fractions[optimiser] if f >= 0.75)
        at_most_25 = sum(1 for f in fractions[optimiser] if f <= 0.25)
        if at_least_75 == 3:
            verdict = "generalises" if optimiser == "SGD" else "(Adam reference) >= 0.75 in 3 of 3"
        elif at_most_25 >= 2:
            verdict = "fails"
        else:
            verdict = "partial"
        print(f"     >= 0.75 in {at_least_75} of 3; <= 0.25 in {at_most_25} of 3 -> {verdict}")

    print("\nSGD gf1 minus Adam gf1 (same sequence, different optimiser): "
          + " / ".join(f"{accuracy['SGD gf1'][s] - accuracy['Adam gf1'][s]:+.2f}" for s in SEEDS) + " pt")
    print("SGD baseline minus Adam baseline: "
          + " / ".join(f"{accuracy['SGD baseline'][s] - accuracy['Adam baseline'][s]:+.2f}" for s in SEEDS) + " pt")

    print("\nDenominator stability. D in units of each spread the note reports, and the fraction's")
    print("sensitivity: a shift of x pt in gf1 alone moves f by x / D.")
    for s in SEEDS:
        denominator = accuracy["SGD baseline"][s] - accuracy["SGD V3"][s]
        parts = ", ".join(f"{denominator / sd:.1f}x {label.split(' (')[0]}" for label, sd in NOTE_SPREADS.items())
        print(f"  seed {s}: D = {denominator:.2f} pt = {parts}")
        for label, sd in NOTE_SPREADS.items():
            paired = sd * math.sqrt(2) if "within-arm" in label else sd
            print(f"     gf1-vs-base difference noise {paired:.2f} pt ({label}) -> f moves by +-{paired / denominator:.2f}")
    print("  (within-arm SDs are per-run; a difference of two runs has sqrt(2) times that SD.)")
    print("  Adam's own gf1 - baseline spread on this sequence: SD "
          f"{np.std([accuracy['Adam gf1'][s] - accuracy['Adam baseline'][s] for s in SEEDS], ddof=1):.3f} pt")

    print("\nEnd-of-training train loss (epoch 50 record), for context:")
    for arm in ("SGD gf1", "SGD V3", "SGD baseline", "Adam gf1", "Adam V3", "Adam baseline"):
        values = [runs[arm][s]["epochs"][-1]["train_loss"] for s in SEEDS]
        params = [runs[arm][s]["final_parameters"] for s in SEEDS]
        print(f"  {arm:14s}: train loss {' / '.join(f'{v:.4f}' for v in values)}; "
              f"final parameters {' / '.join(str(p) for p in params)}")
    print("\nEpoch-16 test accuracy (one snapshot; the note treats contrasts under 2 pt as noise):")
    for arm in ("SGD gf1", "SGD V3", "SGD baseline"):
        values = [100 * epoch_record(runs[arm][s], 16)["test_accuracy"] for s in SEEDS]
        print(f"  {arm:14s}: {' / '.join(f'{v:.2f}' for v in values)}")

    # ------------------------------------------------------------------
    print("\n" + "-" * 100)
    print("3. Fan-out growth of each install in the first epoch after it")
    print("-" * 100)
    print("fan-out = median over the event's channels of the norm of its conv2 columns (fan_out_new).")
    print("x1 = record one epoch after the install / installed value; x2 = two epochs after (before the next growth).")
    print("install value: growth[k].channels_installed; for B3 also growth[k].channels_after_growth[event k].")
    print("check of the two install fields in B3 (fan_out_new and gain_new equal at every event):")
    for s in SEEDS:
        run = runs["SGD gf1"][s]
        equal = all(
            channel_entry(g["channels_after_growth"], k)["fan_out_new"] == g["channels_installed"]["fan_out_new"]
            and channel_entry(g["channels_after_growth"], k)["gain_new"] == g["channels_installed"]["gain_new"]
            for k, g in enumerate(run["growth"]) if "channels_installed" in g
        )
        print(f"  seed {s}: {equal}")
    print("fields present per arm (growth[0]): "
          + "; ".join(f"{arm}: " + ",".join(k for k in ("channels_installed", "channels_after_growth")
                                                 if k in runs[arm][0]["growth"][0]) for arm in runs))

    fan_rows: dict[str, list[dict]] = {}
    for arm in runs:
        rows = []
        for s in SEEDS:
            run = runs[arm][s]
            for k, g in enumerate(run["growth"]):
                installed = g.get("channels_installed")
                if not installed:
                    continue
                after1 = channel_entry(epoch_record(run, g["epoch"] + 1)["channels"], k)
                after2 = channel_entry(epoch_record(run, g["epoch"] + 2)["channels"], k)
                rows.append({
                    "seed": s, "event": k, "layer": g["layer_index"], "first": installed["start"] == 0,
                    "added": g["added_neurons"], "amplitude": g["amplitude"],
                    "fan0": installed["fan_out_new"], "gain0": installed["gain_new"],
                    "fan1": after1["fan_out_new"], "gain1": after1["gain_new"],
                    "fan2": after2["fan_out_new"], "gain2": after2["gain_new"],
                    "dead1": after1.get("dead_fraction_new"),
                    "fan_other0": installed.get("fan_out_other"),
                })
        fan_rows[arm] = rows

    def summary(arm: str, kind: str, events: range | None = None) -> str:
        rows = [r for r in fan_rows[arm] if (r["first"] if kind == "first" else not r["first"])
                and (events is None or r["event"] in events)]
        if not rows:
            return f"{arm:14s} {kind:9s}: none"
        x1 = [r["fan1"] / r["fan0"] for r in rows]
        x2 = [r["fan2"] / r["fan0"] for r in rows]
        g1 = [r["gain1"] / r["gain0"] for r in rows]
        return (f"{arm:14s} {kind:9s} n={len(rows):2d}: install fan-out median {np.median([r['fan0'] for r in rows]):.2e}; "
                f"x1 median {np.median(x1):8.1f} (range {min(x1):.1f}-{max(x1):.1f}); "
                f"x2 median {np.median(x2):8.1f}; gain x1 median {np.median(g1):.2f} "
                f"(range {min(g1):.2f}-{max(g1):.2f}); fan-out after 1 epoch median {np.median([r['fan1'] for r in rows]):.2e}")

    print("\nSummary over seeds (medians over installs):")
    for arm in runs:
        for kind in ("first", "regrowth"):
            print("  " + summary(arm, kind))
    print("\nRegrowths by half of training (cosine lr: early events see a larger step):")
    for arm in ("SGD gf1", "Adam gf1", "SGD V3", "SGD baseline", "Adam baseline"):
        for label, events in (("events 1-9", range(1, 10)), ("events 10-19", range(10, 20))):
            print(f"  [{label}] " + summary(arm, "regrowth", events))

    print("\nPer-seed medians of the regrowths' one-epoch fan-out factor x1:")
    for arm in runs:
        per_seed = []
        for s in SEEDS:
            x1 = [r["fan1"] / r["fan0"] for r in fan_rows[arm] if r["seed"] == s and not r["first"]]
            per_seed.append(f"{np.median(x1):.1f} (n={len(x1)})" if x1 else "none")
        print(f"  {arm:14s}: {' / '.join(per_seed)}")

    print("\nSame event, same seed: gf1 regrowth fan-out against the same optimiser's baseline (same layer):")
    for optimiser in ("SGD", "Adam"):
        install_ratio, after_ratio, after2_ratio = [], [], []
        for s in SEEDS:
            base_rows = {r["event"]: r for r in fan_rows[f"{optimiser} baseline"] if r["seed"] == s}
            for r in fan_rows[f"{optimiser} gf1"]:
                if r["seed"] != s or r["first"] or r["event"] not in base_rows:
                    continue
                b = base_rows[r["event"]]
                if b["first"]:
                    continue
                install_ratio.append(r["fan0"] / b["fan0"])
                after_ratio.append(r["fan1"] / b["fan1"])
                after2_ratio.append(r["fan2"] / b["fan2"])
        print(f"  {optimiser}: n={len(install_ratio)} regrowth events; gf1/baseline fan-out at install median "
              f"{np.median(install_ratio):.3f} (range {min(install_ratio):.4f}-{max(install_ratio):.3f}); "
              f"after 1 epoch median {np.median(after_ratio):.3f} (range {min(after_ratio):.3f}-{max(after_ratio):.3f}); "
              f"after 2 epochs median {np.median(after2_ratio):.3f}")

    print("\nDead regrowths (dead_fraction_new >= 0.5) one and two epochs after install, and at epoch 50:")
    for arm in ("SGD gf1", "SGD V3", "SGD baseline", "Adam gf1"):
        regrowths = [r for r in fan_rows[arm] if not r["first"]]
        dead1 = sum(1 for r in regrowths if r["dead1"] is not None and r["dead1"] >= 0.5)
        dead2, dead50, known = 0, 0, 0
        for r in regrowths:
            run = runs[arm][r["seed"]]
            entry2 = channel_entry(epoch_record(run, run["growth"][r["event"]]["epoch"] + 2)["channels"], r["event"])
            entry50 = channel_entry(epoch_record(run, 50)["channels"], r["event"])
            if entry2.get("dead_fraction_new") is None or entry50.get("dead_fraction_new") is None:
                continue
            known += 1
            dead2 += entry2["dead_fraction_new"] >= 0.5
            dead50 += entry50["dead_fraction_new"] >= 0.5
        print(f"  {arm:14s}: +1 epoch {dead1}/{len(regrowths)}, +2 epochs {dead2}/{known}, epoch 50 {dead50}/{known}")

    print("\nPer event (seed, event, layer, first install?, added, s*, install fan-out, x1, x2, gain at install, gain x1):")
    for arm in ("SGD gf1", "Adam gf1", "SGD V3", "SGD baseline"):
        print(f"  {arm}:")
        for r in fan_rows[arm]:
            print(f"    s{r['seed']} e{r['event']:2d} {LAYER_NAMES[r['layer']]} {'first' if r['first'] else 'regr '} "
                  f"+{r['added']:2d} s*={r['amplitude']:<9.4g} fan0={r['fan0']:.3e} x1={r['fan1'] / r['fan0']:9.1f} "
                  f"x2={r['fan2'] / r['fan0']:9.1f} gain0={r['gain0']:.4f} gain x1={r['gain1'] / r['gain0']:.3f}"
                  f" dead1={fmt(r['dead1'])}")

    # ------------------------------------------------------------------
    print("\n" + "-" * 100)
    print("4. Score lead per event (forced sequence: about scores, not choices)")
    print("-" * 100)
    leads: dict[str, dict[int, list[float]]] = {}
    for arm in runs:
        leads[arm] = {s: [score_lead(g["first_order_improvements"]) for g in runs[arm][s]["growth"]] for s in SEEDS}
    for arm in ("SGD gf1", "SGD V3", "SGD baseline", "Adam gf1", "Adam V3", "Adam baseline"):
        for s in SEEDS:
            values = leads[arm][s]
            count_all = sum(1 for v in values if v > 1)
            count_late = sum(1 for v in values[1:] if v > 1)
            above = [k for k, v in enumerate(values) if v > 1]
            print(f"  {arm:14s} seed {s}: lead > 1 at {count_all:2d}/20 (events 1-19: {count_late:2d}/19) "
                  f"events {above}; event 0 {values[0]:.3f}; max {max(values):.3f} at e{int(np.argmax(values))}; "
                  f"median e1-19 {np.median(values[1:]):.3f}")
    print("\nPer-event score leads, SGD arms:")
    for s in SEEDS:
        print(f"  seed {s}, sequence {''.join(str(x) for x in sequences[s])}")
        for arm in ("SGD gf1", "SGD V3", "SGD baseline"):
            print(f"    {arm:13s} " + " ".join(f"{v:.2f}" for v in leads[arm][s]))
    print("\nEvents 1-19: median over the three seeds of each arm's per-seed median score lead:")
    for arm in ("SGD gf1", "SGD V3", "SGD baseline", "Adam gf1", "Adam V3", "Adam baseline"):
        medians = [float(np.median(leads[arm][s][1:])) for s in SEEDS]
        print(f"  {arm:14s}: per seed {' / '.join(f'{m:.3f}' for m in medians)}")
    print("\nSGD V3 / SGD gf1 score-lead ratio at events 1-3 (both identity init; differ in install gain):")
    for s in SEEDS:
        ratios = [leads["SGD V3"][s][k] / leads["SGD gf1"][s][k] for k in (1, 2, 3)]
        adam = [leads["Adam V3"][s][k] / leads["Adam gf1"][s][k] for k in (1, 2, 3)]
        print(f"  seed {s}: SGD {' '.join(f'{r:.2f}' for r in ratios)}; Adam (V3 / gf1) {' '.join(f'{r:.2f}' for r in adam)}")

    print("\nSGD gf1 realised lead (line_search_all), eval and installed-train mode, and top-1 agreement with the score:")
    for s in SEEDS:
        run = runs["SGD gf1"][s]
        eval_leads, train_leads, disagree_eval, disagree_train = [], [], 0, 0
        for g in run["growth"]:
            search = g["line_search_all"]
            eval_leads.append(realised_lead(search, "eval"))
            train_leads.append(realised_lead(search, "train"))
            top_score = int(np.argmax(g["first_order_improvements"]))
            disagree_eval += int(np.nanargmax(realised_drops(search, "eval"))) != top_score
            disagree_train += int(np.nanargmax(realised_drops(search, "train"))) != top_score
        print(f"  seed {s}: eval  realised lead > 1 at {sum(1 for v in eval_leads if v > 1):2d}/20: "
              + " ".join(fmt(v) for v in eval_leads))
        print(f"          train realised lead > 1 at {sum(1 for v in train_leads if v > 1):2d}/20: "
              + " ".join(fmt(v) for v in train_leads))
        print(f"          score's top layer differs from the realised top layer at {disagree_eval}/20 (eval), "
              f"{disagree_train}/20 (train)")
    print("\nSpread across the 8 layers at each SGD gf1 event: max/min of the score against max/min of the")
    print("realised drop (only events where every drop is positive), median over events:")
    for s in SEEDS:
        run = runs["SGD gf1"][s]
        score_spread, eval_spread, train_spread = [], [], []
        for g in run["growth"]:
            improvements = g["first_order_improvements"]
            if min(improvements) > 0:
                score_spread.append(max(improvements) / min(improvements))
            for mode, target in (("eval", eval_spread), ("train", train_spread)):
                drops = realised_drops(g["line_search_all"], mode)
                if min(drops) > 0:
                    target.append(max(drops) / min(drops))
        print(f"  seed {s}: score max/min median {np.median(score_spread):.1f} (n={len(score_spread)}); "
              f"eval drop max/min median {np.median(eval_spread):.2f} (n={len(eval_spread)}); "
              f"train drop max/min median {np.median(train_spread):.2f} (n={len(train_spread)})")

    print("\nSGD V3 realised lead at events 0-3 (A1 probe, twin of round-3 SGD V3), for comparison:")
    for s in SEEDS:
        probe = probes["SGD V3 probe (A1)"][s]
        if probe is None:
            print(f"  seed {s}: missing")
            continue
        eval_leads = [realised_lead(g["line_search_all"], "eval") for g in probe["growth"]]
        train_leads = [realised_lead(g["line_search_all"], "train") for g in probe["growth"]]
        score = [score_lead(g["first_order_improvements"]) for g in probe["growth"]]
        print(f"  seed {s}: score {' '.join(fmt(v) for v in score)}; eval {' '.join(fmt(v) for v in eval_leads)}; "
              f"train {' '.join(fmt(v) for v in train_leads)}")

    if MISSING:
        print("\nMISSING FILES (repeated):")
        for path in MISSING:
            print("  ", path)


if __name__ == "__main__":
    main()
