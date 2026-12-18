"""Round 4, question 4 (optimiser): creation (A0) and keeping (A1, pooled with A2) of the stage-0 lead.

Reads only the round-4 stage-A JSON files (and, for the round-3 cross-check, the
round-2 and round-3 JSON files). Writes nothing; print to stdout (redirected to
q4.txt).

Conventions
-----------
- Layer order: 0 S0B0, 1 S1B0, 2 S2B0, 3 S3B0, 4 S0B1, 5 S1B1, 6 S2B1, 7 S3B1.
  Stage 0 = {0, 4}.
- Score lead = max first_order_improvements over stage 0 / max over the six others.
- Realised lead = the same ratio with loss drops (loss_before - loss_best; positive
  = the loss goes down). Eval: loss_best_eval. Train: loss_best_train_installed
  (for the baseline, loss_best_train is a pass-around forward, not the install).
- Event k is at the end of epoch 2(k+1). epochs[j]["channels"] is the state just
  before that epoch's growth; growth[k]["channels_after_growth"] right after it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

EVIDENCE = Path("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar")
STAGE_A = EVIDENCE / "round4" / "stageA"
ROUND2 = EVIDENCE / "followup" / "results"
ROUND3 = EVIDENCE / "round3" / "results"

STAGE0 = (0, 4)
OTHERS = (1, 2, 3, 5, 6, 7)
LAYER_NAMES = ["S0B0", "S1B0", "S2B0", "S3B0", "S0B1", "S1B1", "S2B1", "S3B1"]
SEEDS = (0, 1, 2)
MISSING: list[str] = []


def load(directory: Path, name: str) -> dict | None:
    """Load one run's JSON, or record it as missing and return None."""
    path = directory / f"{name}.json"
    if not path.exists():
        MISSING.append(str(path))
        return None
    with path.open() as handle:
        return json.load(handle)


def score_lead(improvements: list[float]) -> dict:
    """Stage-0 score lead and its parts."""
    stage0 = max(improvements[i] for i in STAGE0)
    other_index = max(OTHERS, key=lambda i: improvements[i])
    other = improvements[other_index]
    return {"lead": stage0 / other if other > 0 else math.inf, "stage0": stage0,
            "other": other, "other_layer": LAYER_NAMES[other_index]}


def realised_lead(search: dict, mode: str) -> dict:
    """Realised stage-0 lead from line_search_all, in eval or installed-train mode."""
    if mode == "eval":
        before, best = search["loss_before_eval"], search["loss_best_eval"]
    else:
        before, best = search["loss_before_train"], search["loss_best_train_installed"]
    drops = [before - loss for loss in best]
    stage0 = max(drops[i] for i in STAGE0)
    other_index = max(OTHERS, key=lambda i: drops[i])
    other = drops[other_index]
    if other <= 0:
        lead = math.inf if stage0 > 0 else math.nan
    else:
        lead = stage0 / other
    return {"lead": lead, "stage0": stage0, "other": other, "other_layer": LAYER_NAMES[other_index],
            "drops": drops}


def fmt(value: float | None, digits: int = 2) -> str:
    """Format a number, None, inf or nan."""
    if value is None:
        return "None"
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    if isinstance(value, float) and math.isinf(value):
        return "inf"
    return f"{value:.{digits}f}"


def rank(values: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank)."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    sorted_values = values[order]
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and sorted_values[j + 1] == sorted_values[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(x: np.ndarray, y: np.ndarray, permutations: int = 20000, seed: int = 0) -> tuple[float, float]:
    """Spearman rho and a two-sided permutation p-value (points treated as exchangeable)."""
    rx, ry = rank(np.asarray(x, float)), rank(np.asarray(y, float))
    rho = float(np.corrcoef(rx, ry)[0, 1])
    generator = np.random.default_rng(seed)
    count = 0
    for _ in range(permutations):
        if abs(np.corrcoef(rx, generator.permutation(ry))[0, 1]) >= abs(rho) - 1e-12:
            count += 1
    return rho, (count + 1) / (permutations + 1)


def least_squares(x: np.ndarray, y: np.ndarray) -> dict:
    """Fit y = a + b x; return coefficients, residual SD, R^2 and the design for predictions."""
    design = np.column_stack([np.ones_like(x), x])
    coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
    fitted = design @ coefficients
    residuals = y - fitted
    n = len(x)
    dof = n - 2
    residual_sd = float(np.sqrt(residuals @ residuals / dof)) if dof > 0 else math.nan
    total = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(residuals @ residuals) / total if total > 0 else math.nan
    covariance = np.linalg.inv(design.T @ design)
    return {"a": float(coefficients[0]), "b": float(coefficients[1]), "sd": residual_sd, "r2": r2,
            "n": n, "residuals": residuals, "covariance": covariance, "xmin": float(x.min()),
            "xmax": float(x.max()), "max_abs_residual": float(np.abs(residuals).max())}


def prediction_interval(fit: dict, x0: float, t: float) -> tuple[float, float, float]:
    """Prediction and half-width of a t-based prediction interval at x0 (log space)."""
    vector = np.array([1.0, x0])
    prediction = fit["a"] + fit["b"] * x0
    half = t * fit["sd"] * math.sqrt(1.0 + float(vector @ fit["covariance"] @ vector))
    return prediction, half, x0


# Two-sided 95% t quantiles by degrees of freedom (from tables; no scipy here).
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
       10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110,
       18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
       26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042, 40: 2.021, 60: 2.000}


def t95(dof: int) -> float:
    """Nearest tabulated t quantile at or below the degrees of freedom (conservative)."""
    keys = sorted(k for k in T95 if k <= dof)
    return T95[keys[-1]] if keys else math.nan


def event0_entry(entries: list[dict]) -> dict | None:
    """The first install's (event 0) entry in a channels list."""
    for entry in entries:
        if entry.get("event") == 0:
            return entry
    return None


def epoch_record(run: dict, epoch: int) -> dict | None:
    """The epoch record with this epoch number."""
    for record in run["epochs"]:
        if record["epoch"] == epoch:
            return record
    return None


# ---------------------------------------------------------------------------
# Part (i): A0, creation of the lead at event 0
# ---------------------------------------------------------------------------

A0_SETTINGS = [
    # key, label, family, reference lr?, name template, expected (optimizer, lr, wd)
    ("adam", "Adam lr1e-3 (ref)", "adam", True, "resnet18_adam_baseline_eval_seed{s}_lsall_stop2"),
    ("adamw", "AdamW lr1e-3 wd0.25", "adam", True, "resnet18_adamw_baseline_eval_seed{s}_wd0.25_lsall_stop2"),
    ("sgd", "SGD lr0.05 wd5e-4 (ref)", "sgd", True, "resnet18_sgd_baseline_eval_seed{s}_lsall_stop2"),
    ("sgd_wd0", "SGD lr0.05 wd0", "sgd", True, "resnet18_sgd_baseline_eval_seed{s}_wd0_lsall_stop2"),
    ("adam_lr1e-4", "Adam lr1e-4", "adam", False, "resnet18_adam_baseline_eval_seed{s}_lr0.0001_lsall_stop2"),
    ("sgd_lr0.005", "SGD lr0.005 wd5e-4", "sgd", False, "resnet18_sgd_baseline_eval_seed{s}_lr0.005_lsall_stop2"),
    ("sgd_lr0.005_wd0", "SGD lr0.005 wd0", "sgd", False, "resnet18_sgd_baseline_eval_seed{s}_lr0.005_wd0_lsall_stop2"),
]


def optimiser_description(config: dict) -> str:
    """Optimiser, learning rate and decay actually configured."""
    optimizer = config["optimizer"]
    if optimizer == "adam":
        return f"adam lr={config['adam_lr']:g}"
    if optimizer == "adamw":
        return f"adamw lr={config['adam_lr']:g} wd={config['adamw_weight_decay']:g}"
    return f"sgd lr={config['sgd_lr']:g} wd={config['weight_decay']:g}"


def part_one() -> dict:
    """A0: event-0 score and realised leads, training state, rule (i), B4 first part."""
    print("=" * 100)
    print("PART (i): A0, creation of the stage-0 lead at event 0 (baseline, stopped after epoch 2)")
    print("=" * 100)
    results: dict[str, list[dict]] = {}
    for key, label, family, _reference, template in A0_SETTINGS:
        results[key] = []
        for seed in SEEDS:
            name = template.format(s=seed)
            run = load(STAGE_A, name)
            if run is None:
                results[key].append(None)
                continue
            growth = run["growth"][0]
            search = growth["line_search_all"]
            row = {
                "name": name, "seed": seed, "status": run["status"], "events": len(run["growth"]),
                "optimiser": optimiser_description(run["config"]), "variant": run["config"]["variant"],
                "forced": growth["forced"], "chosen": LAYER_NAMES[growth["layer_index"]],
                "score": score_lead(growth["first_order_improvements"]),
                "eval": realised_lead(search, "eval"), "train": realised_lead(search, "train"),
                "fo": growth["first_order_improvements"],
                "pud_max": max(abs(v) for v in growth["parameter_update_decreases"] if v is not None),
                "epoch1": epoch_record(run, 1), "epoch2": epoch_record(run, 2),
                "loss_before_eval": search["loss_before_eval"], "loss_before_train": search["loss_before_train"],
                "best_amplitude": search["best_amplitude"],
            }
            results[key].append(row)

    print("\nRun checks (status, events, optimiser actually configured, variant, forced):")
    for key, label, *_ in A0_SETTINGS:
        for row in results[key]:
            if row is None:
                continue
            print(f"  {row['name']}: status={row['status']} events={row['events']} {row['optimiser']} "
                  f"variant={row['variant']} forced={row['forced']}")

    print("\nTable i-a. Event-0 leads per setting and seed (score lead; realised eval lead; realised installed-train lead).")
    print("  Drops are loss_before - loss_best at each layer's own best amplitude; stage-0 drop / best other drop.")
    header = f"  {'setting':26s} {'seed':>4s} {'score':>6s} {'eval':>6s} {'train':>7s} | {'S0 FO':>9s} {'other FO':>9s} {'(layer)':>7s} | {'S0 dEval':>8s} {'oth dEval':>9s} | {'S0 dTrain':>9s} {'oth dTrain':>10s} | chosen"
    print(header)
    for key, label, *_ in A0_SETTINGS:
        for row in results[key]:
            if row is None:
                print(f"  {label:26s} MISSING")
                continue
            print(f"  {label:26s} {row['seed']:4d} {fmt(row['score']['lead']):>6s} {fmt(row['eval']['lead']):>6s} "
                  f"{fmt(row['train']['lead']):>7s} | {row['score']['stage0']:9.5f} {row['score']['other']:9.5f} "
                  f"{row['score']['other_layer']:>7s} | {row['eval']['stage0']:8.4f} {row['eval']['other']:9.4f} | "
                  f"{row['train']['stage0']:9.4f} {row['train']['other']:10.4f} | {row['chosen']}")

    print("\nReference check against the note (score lead at event 0): Adam 3.18 / 3.58 / 3.58, SGD 0.49 / 0.48 / 0.39")
    for key, expected in (("adam", (3.18, 3.58, 3.58)), ("sgd", (0.49, 0.48, 0.39))):
        got = [row["score"]["lead"] for row in results[key]]
        ok = all(round(g, 2) == e for g, e in zip(got, expected))
        print(f"  {key}: {' / '.join(fmt(g) for g in got)}  -> {'MATCH' if ok else 'MISMATCH'}")
    print("  Realised leads of the Adam reference (eval; installed train), as asked to be checked against 3.18/3.58/3.58:")
    for row in results["adam"]:
        print(f"    seed {row['seed']}: score {fmt(row['score']['lead'])}, eval {fmt(row['eval']['lead'])}, "
              f"train {fmt(row['train']['lead'])}")
    # Cross-check with round-2 twins (first-order improvements identical => same score lead)
    print("  Cross-check, round-2 twins (event-0 score lead): ", end="")
    cross = []
    for key, template in (("adam", "resnet18_adam_baseline_eval_seed{s}"), ("sgd", "resnet18_sgd_baseline_eval_seed{s}")):
        for seed in SEEDS:
            twin = load(ROUND2, template.format(s=seed))
            if twin is None:
                cross.append(f"{key} s{seed} MISSING")
                continue
            twin_lead = score_lead(twin["growth"][0]["first_order_improvements"])["lead"]
            same = twin["growth"][0]["first_order_improvements"] == results[key][seed]["fo"]
            cross.append(f"{key} s{seed} {fmt(twin_lead)} ({'identical FO' if same else 'FO DIFFER'})")
    print("; ".join(cross))

    print("\nTable i-b. Training state at event 0 (end of epoch 2, before growth) and first-order magnitudes.")
    print("  All 8 first-order improvements (the score is new_neuron_improvements; parameter_update_decreases max |.| shown).")
    print(f"  {'setting':26s} {'seed':>4s} {'ep1 trL':>7s} {'ep2 trL':>7s} {'ep2 trAcc':>9s} {'ep2 teL':>7s} {'ep2 teAcc':>9s} {'lossB_eval':>10s} {'lossB_train':>11s} | FO x1e3 [S0B0 S1B0 S2B0 S3B0 S0B1 S1B1 S2B1 S3B1] | max|PUD|")
    for key, label, *_ in A0_SETTINGS:
        for row in results[key]:
            if row is None:
                continue
            e1, e2 = row["epoch1"], row["epoch2"]
            fo = " ".join(f"{1e3 * v:6.3f}" for v in row["fo"])
            print(f"  {label:26s} {row['seed']:4d} {e1['train_loss']:7.4f} {e2['train_loss']:7.4f} {e2['train_accuracy']:9.4f} "
                  f"{e2['test_loss']:7.4f} {e2['test_accuracy']:9.4f} {row['loss_before_eval']:10.4f} "
                  f"{row['loss_before_train']:11.4f} | {fo} | {row['pud_max']:.1e}")

    print("\nTable i-c. Per-setting summary (mean over seeds; min-max).")
    print(f"  {'setting':26s} {'score lead':>18s} {'eval lead':>18s} {'train lead':>20s} {'ep2 trL':>7s} {'ep2 teAcc':>9s} {'S0 FO':>8s} {'oth FO':>8s}")
    summary = {}
    for key, label, *_ in A0_SETTINGS:
        rows = [row for row in results[key] if row is not None]
        if not rows:
            print(f"  {label:26s} MISSING")
            continue

        def span(values: list[float]) -> str:
            return f"{np.mean(values):5.2f} [{min(values):5.2f},{max(values):5.2f}]"

        scores = [row["score"]["lead"] for row in rows]
        evals = [row["eval"]["lead"] for row in rows]
        trains = [row["train"]["lead"] for row in rows]
        summary[key] = {"score": scores, "eval": evals, "train": trains}
        print(f"  {label:26s} {span(scores):>18s} {span(evals):>18s} {span(trains):>20s} "
              f"{np.mean([r['epoch2']['train_loss'] for r in rows]):7.4f} "
              f"{np.mean([r['epoch2']['test_accuracy'] for r in rows]):9.4f} "
              f"{np.mean([r['score']['stage0'] for r in rows]):8.5f} {np.mean([r['score']['other'] for r in rows]):8.5f}")

    # Rule (i), at the reference learning rates
    print("\nRule (i), at the reference learning rates (Adam 1e-3, AdamW 1e-3 wd0.25, SGD 0.05 wd5e-4, SGD 0.05 wd0):")

    def count(key: str, predicate) -> int:
        return sum(1 for row in results[key] if row is not None and predicate(row["score"]["lead"]))

    adam_above = count("adam", lambda v: v > 1.5)
    adamw_above = count("adamw", lambda v: v > 1.5)
    sgd_below = count("sgd", lambda v: v < 1)
    sgdwd0_below = count("sgd_wd0", lambda v: v < 1)
    sgdwd0_above = count("sgd_wd0", lambda v: v > 1.5)
    adamw_below = count("adamw", lambda v: v < 1)
    print(f"  Adam > 1.5: {adam_above}/3; AdamW > 1.5: {adamw_above}/3; SGD ref < 1: {sgd_below}/3; SGD wd0 < 1: {sgdwd0_below}/3")
    print(f"  SGD wd0 > 1.5: {sgdwd0_above}/3; AdamW < 1: {adamw_below}/3")
    if adam_above == 3 and adamw_above == 3 and sgd_below == 3 and sgdwd0_below == 3:
        verdict = "Adam's normalised step"
    elif sgdwd0_above == 3 and adamw_below == 3:
        verdict = "weight decay"
    else:
        verdict = "pattern without label"
    print(f"  -> verdict (i): {verdict}")

    print("\nModifiers (learning rate), event-0 score lead per seed:")
    for key in ("adam_lr1e-4", "sgd_lr0.005", "sgd_lr0.005_wd0"):
        label = next(l for k, l, *_ in A0_SETTINGS if k == key)
        print(f"  {label}: {' / '.join(fmt(row['score']['lead']) for row in results[key] if row is not None)}")

    print("\nPer-seed ratios of event-0 score leads between settings (s0 / s1 / s2):")
    contrasts = [
        ("AdamW / Adam (decay, Adam step)", "adamw", "adam"),
        ("SGD wd5e-4 / SGD wd0 at lr0.05 (decay, SGD step)", "sgd", "sgd_wd0"),
        ("SGD lr0.005 wd5e-4 / SGD lr0.005 wd0 (decay, low lr)", "sgd_lr0.005", "sgd_lr0.005_wd0"),
        ("Adam / SGD wd0 (step, no decay)", "adam", "sgd_wd0"),
        ("AdamW / SGD (step, matched decay)", "adamw", "sgd"),
        ("Adam lr1e-4 / Adam lr1e-3", "adam_lr1e-4", "adam"),
        ("SGD lr0.005 / SGD lr0.05 (wd5e-4)", "sgd_lr0.005", "sgd"),
        ("SGD lr0.005 / SGD lr0.05 (wd0)", "sgd_lr0.005_wd0", "sgd_wd0"),
        ("Adam lr1e-4 / SGD lr0.005 wd5e-4", "adam_lr1e-4", "sgd_lr0.005"),
    ]
    for label, numerator, denominator in contrasts:
        values = [results[numerator][s]["score"]["lead"] / results[denominator][s]["score"]["lead"] for s in SEEDS]
        print(f"  {label:55s} {' / '.join(f'{v:.3f}' for v in values)}")
    print("  Stage-0 FO ratio and best-other FO ratio, Adam / SGD (ref lr): "
          + " / ".join(f"{results['adam'][s]['score']['stage0'] / results['sgd'][s]['score']['stage0']:.1f}x, "
                       f"{results['adam'][s]['score']['other'] / results['sgd'][s]['score']['other']:.2f}x" for s in SEEDS))

    print("\nB4 trigger, first part: settings whose event-0 score lead crosses 1 against the family reference")
    print("  Adam family reference (Adam lr1e-3) is above 1 in every seed: crossing = lead < 1.")
    print("  SGD family reference (SGD lr0.05 wd5e-4) is below 1 in every seed: crossing = lead > 1.")
    ref_adam_above1 = count("adam", lambda v: v > 1)
    ref_sgd_below1 = count("sgd", lambda v: v < 1)
    print(f"  (reference sides: Adam > 1 in {ref_adam_above1}/3; SGD < 1 in {ref_sgd_below1}/3)")
    crossing = {}
    for key, family in (("adam_lr1e-4", "adam"), ("adamw", "adam"), ("sgd_wd0", "sgd"),
                        ("sgd_lr0.005", "sgd"), ("sgd_lr0.005_wd0", "sgd")):
        label = next(l for k, l, *_ in A0_SETTINGS if k == key)
        if family == "adam":
            n = count(key, lambda v: v < 1)
        else:
            n = count(key, lambda v: v > 1)
        crossing[key] = n
        leads = " / ".join(fmt(row["score"]["lead"]) for row in results[key] if row is not None)
        print(f"  {label:26s} leads {leads:20s} crosses in {n}/3 seeds")

    print("\nContext for question 1 / B6 (event 0 only): does the score's best layer give the best drop?")
    print("  Score top = argmax first-order improvement; realised top = argmax drop (eval; installed train).")
    print("  Layers 0 and 4 are identical at event 0 and are treated as one (stage 0).")
    group = lambda i: "S0" if i in STAGE0 else LAYER_NAMES[i]
    disagree_eval = disagree_train = total = 0
    for key, label, *_ in A0_SETTINGS:
        parts = []
        for row in results[key]:
            if row is None:
                continue
            score_top = group(max(range(8), key=lambda i: row["fo"][i]))
            eval_top = group(max(range(8), key=lambda i: row["eval"]["drops"][i]))
            train_top = group(max(range(8), key=lambda i: row["train"]["drops"][i]))
            total += 1
            disagree_eval += score_top != eval_top
            disagree_train += score_top != train_top
            parts.append(f"s{row['seed']} score {score_top} eval {eval_top} train {train_top}")
        print(f"  {label:26s} " + "; ".join(parts))
    print(f"  event-0 disagreements over {total} probes: eval {disagree_eval}, installed train {disagree_train}")
    return {"results": results, "verdict": verdict, "crossing": crossing}


# ---------------------------------------------------------------------------
# Part (ii): A1 (+ A2), keeping the lead
# ---------------------------------------------------------------------------

A1_SETTINGS = [
    ("adam", "Adam", "resnet18_adam_V3_eval_seed{s}_forced_lsall_stop8", "resnet18_adam_V3_eval_seed{s}_gf1_forced_lsall_stop8"),
    ("sgd", "SGD", "resnet18_sgd_V3_eval_seed{s}_forced_lsall_stop8", "resnet18_sgd_V3_eval_seed{s}_gf1_forced_lsall_stop8"),
    ("adamw", "AdamW wd0.25", "resnet18_adamw_V3_eval_seed{s}_wd0.25_forced_lsall_stop8", "resnet18_adamw_V3_eval_seed{s}_wd0.25_gf1_forced_lsall_stop8"),
    ("sgd_wd0", "SGD wd0", "resnet18_sgd_V3_eval_seed{s}_wd0_forced_lsall_stop8", "resnet18_sgd_V3_eval_seed{s}_wd0_gf1_forced_lsall_stop8"),
]
A2_ARMS = [
    ("fgf0.2", "resnet18_adam_V3_eval_seed{s}_fgf0.2_forced_lsall_stop8"),
    ("fgf0.3", "resnet18_adam_V3_eval_seed{s}_fgf0.3_forced_lsall_stop8"),
    ("fgf0.5", "resnet18_adam_V3_eval_seed{s}_fgf0.5_forced_lsall_stop8"),
    ("fgf0.7", "resnet18_adam_V3_eval_seed{s}_fgf0.7_forced_lsall_stop8"),
    ("fgf1", "resnet18_adam_V3_eval_seed{s}_fgf1_forced_lsall_stop8"),
    ("rgf1", "resnet18_adam_V3_eval_seed{s}_rgf1_forced_lsall_stop8"),
]


def probe_summary(run: dict) -> dict:
    """Per-event leads and the first install's channel state at every record."""
    events = []
    for k, growth in enumerate(run["growth"]):
        search = growth["line_search_all"]
        events.append({
            "k": k, "layer": growth["layer_index"], "forced": growth["forced"], "rejected": growth["rejected"],
            "amplitude": growth["amplitude"], "free": LAYER_NAMES[growth["free_choice_index"]],
            "score": score_lead(growth["first_order_improvements"]),
            "eval": realised_lead(search, "eval"), "train": realised_lead(search, "train"),
            "floor": growth.get("gain_floor"),
            "after": event0_entry(growth.get("channels_after_growth") or []),
            "installed": growth.get("channels_installed"),
        })
    records = {}
    for epoch in (2, 3, 4, 5, 6, 7, 8):
        record = epoch_record(run, epoch)
        records[epoch] = None if record is None else event0_entry(record["channels"])
    trainstate = {epoch: epoch_record(run, epoch) for epoch in (2, 4, 6, 8)}
    return {"events": events, "records": records, "trainstate": trainstate, "status": run["status"],
            "stopped": run.get("stopped_after_epoch"), "optimiser": optimiser_description(run["config"]),
            "floor_config": (run["config"]["identity_gain_floor"], run["config"]["gain_floor_scope"])}


def part_two() -> dict:
    """A1 leads and ratios, first-install gains, pooled points with A2, rule (ii)."""
    print("\n" + "=" * 100)
    print("PART (ii): A1 (+ A2), keeping the lead; events 0-3 forced to S0B0, stopped after epoch 8")
    print("=" * 100)
    probes: dict[tuple[str, str, int], dict] = {}
    for key, label, v3_template, gf1_template in A1_SETTINGS:
        for seed in SEEDS:
            for arm, template in (("V3", v3_template), ("gf1", gf1_template)):
                run = load(STAGE_A, template.format(s=seed))
                if run is not None:
                    probes[(key, arm, seed)] = probe_summary(run) | {"name": template.format(s=seed)}
    for arm, template in A2_ARMS:
        for seed in SEEDS:
            run = load(STAGE_A, template.format(s=seed))
            if run is not None:
                probes[("adam", arm, seed)] = probe_summary(run) | {"name": template.format(s=seed)}

    print("\nRun checks: status, stop epoch, optimiser, floor; every event forced to S0B0, s*>0, not rejected.")
    for (key, arm, seed), probe in sorted(probes.items()):
        layers = [e["layer"] for e in probe["events"]]
        ok = (len(layers) == 4 and all(l == 0 for l in layers) and all(e["forced"] for e in probe["events"])
              and not any(e["rejected"] for e in probe["events"]) and all(e["amplitude"] > 0 for e in probe["events"]))
        print(f"  {probe['name']}: status={probe['status']} stop={probe['stopped']} {probe['optimiser']} "
              f"floor={probe['floor_config']} layers={layers} s*={[e['amplitude'] for e in probe['events']]} "
              f"{'OK' if ok else 'CHECK'}")

    print("\nGain floor records at event 0 (raised channels, median factor) for floored arms:")
    for (key, arm, seed), probe in sorted(probes.items()):
        floor = probe["events"][0]["floor"]
        if floor:
            print(f"  {key:8s} {arm:7s} s{seed}: event0 floor={floor.get('floor')} scope={floor.get('scope')} "
                  f"raised={floor.get('raised')} factor_median={fmt(floor.get('factor_median'), 3)}; "
                  f"event1 raised={probe['events'][1]['floor'].get('raised') if probe['events'][1]['floor'] else None}")

    print("\nTable ii-a. A1 score leads per event, V3 and gf1, and the ratio V3/gf1 (same setting, same seed).")
    print(f"  {'setting':13s} {'seed':>4s} | {'V3 lead e0..e3':>27s} | {'gf1 lead e0..e3':>27s} | {'V3/gf1 e1..e3':>20s}")
    for key, label, *_ in A1_SETTINGS:
        for seed in SEEDS:
            v3, gf1 = probes.get((key, "V3", seed)), probes.get((key, "gf1", seed))
            if v3 is None or gf1 is None:
                print(f"  {label:13s} {seed:4d} MISSING")
                continue
            lv = [e["score"]["lead"] for e in v3["events"]]
            lg = [e["score"]["lead"] for e in gf1["events"]]
            ratios = [lv[k] / lg[k] for k in (1, 2, 3)]
            print(f"  {label:13s} {seed:4d} | {' '.join(f'{v:6.3f}' for v in lv)} | {' '.join(f'{v:6.3f}' for v in lg)} | "
                  f"{' '.join(f'{v:6.2f}' for v in ratios)}")

    print("\nTable ii-b. A1 realised leads (eval / installed train) per event, V3 and gf1.")
    for key, label, *_ in A1_SETTINGS:
        for seed in SEEDS:
            for arm in ("V3", "gf1"):
                probe = probes.get((key, arm, seed))
                if probe is None:
                    continue
                parts = [f"e{e['k']} {fmt(e['eval']['lead'])}/{fmt(e['train']['lead'])}" for e in probe["events"]]
                print(f"  {label:13s} s{seed} {arm:4s}: " + "  ".join(parts))

    print("\nTable ii-c. First install (event 0 channels): gain_new | eval_gain_new, right after install (epoch 2,")
    print("  channels_after_growth of event 0) and at the end-of-epoch records 4, 6, 8 (each just before that epoch's growth).")
    print(f"  {'setting':13s} {'arm':7s} {'seed':>4s} | {'gain ep2+':>9s} {'ep4':>7s} {'ep6':>7s} {'ep8':>7s} | {'evalg ep2+':>10s} {'ep4':>7s} {'ep6':>7s} {'ep8':>7s} | {'fan_out ep2+':>12s} {'ep4':>7s} {'ep6':>7s} {'ep8':>7s} | dead ep4/6/8")
    order = [(k, a) for k, *_ in A1_SETTINGS for a in ("V3", "gf1")] + [("adam", a) for a, _ in A2_ARMS]
    for key, arm in order:
        for seed in SEEDS:
            probe = probes.get((key, arm, seed))
            if probe is None:
                print(f"  {key:13s} {arm:7s} {seed:4d} MISSING")
                continue
            after = probe["events"][0]["after"]
            rec = probe["records"]
            gains = [after["gain_new"]] + [rec[e]["gain_new"] for e in (4, 6, 8)]
            evals = [after["eval_gain_new"]] + [rec[e]["eval_gain_new"] for e in (4, 6, 8)]
            fans = [after["fan_out_new"]] + [rec[e]["fan_out_new"] for e in (4, 6, 8)]
            dead = [rec[e].get("dead_fraction_new") for e in (4, 6, 8)]
            print(f"  {key:13s} {arm:7s} {seed:4d} | {gains[0]:9.4f} {gains[1]:7.4f} {gains[2]:7.4f} {gains[3]:7.4f} | "
                  f"{evals[0]:10.4f} {evals[1]:7.4f} {evals[2]:7.4f} {evals[3]:7.4f} | "
                  f"{fans[0]:12.4f} {fans[1]:7.4f} {fans[2]:7.4f} {fans[3]:7.4f} | "
                  f"{'/'.join(fmt(d) for d in dead)}")

    print("\nTable ii-d. Training state of the A1 probes (train loss | test accuracy) at epochs 2, 4, 6, 8.")
    for key, label, *_ in A1_SETTINGS:
        for seed in SEEDS:
            for arm in ("V3", "gf1"):
                probe = probes.get((key, arm, seed))
                if probe is None:
                    continue
                ts = probe["trainstate"]
                print(f"  {label:13s} s{seed} {arm:4s}: " + "  ".join(
                    f"ep{e} {ts[e]['train_loss']:.4f}|{ts[e]['test_accuracy']:.4f}" for e in (2, 4, 6, 8)))

    # A2 leads
    print("\nTable ii-e. A2 score leads per event and the ratio to the Adam gf1 probe of the same seed.")
    print(f"  {'arm':7s} {'seed':>4s} | {'lead e0..e3':>27s} | {'ratio to Adam gf1 e1..e3':>24s}")
    for arm, _ in A2_ARMS:
        for seed in SEEDS:
            probe, gf1 = probes.get(("adam", arm, seed)), probes.get(("adam", "gf1", seed))
            if probe is None or gf1 is None:
                print(f"  {arm:7s} {seed:4d} MISSING")
                continue
            lv = [e["score"]["lead"] for e in probe["events"]]
            lg = [e["score"]["lead"] for e in gf1["events"]]
            print(f"  {arm:7s} {seed:4d} | {' '.join(f'{v:6.3f}' for v in lv)} | "
                  f"{' '.join(f'{lv[k] / lg[k]:6.2f}' for k in (1, 2, 3))}")

    # Points
    points = []
    for (key, arm, seed), probe in probes.items():
        if arm == "gf1":
            continue
        comparator = probes.get((key, "gf1", seed))
        if comparator is None:
            continue
        source = "A1" if arm == "V3" else "A2"
        for k in (1, 2, 3):
            epoch = 2 * (k + 1)
            record = probe["records"][epoch]
            comparator_record = comparator["records"][epoch]
            lead = probe["events"][k]["score"]["lead"]
            comparator_lead = comparator["events"][k]["score"]["lead"]
            points.append({
                "setting": key, "arm": arm, "seed": seed, "event": k, "source": source, "epoch": epoch,
                "gain": record["gain_new"], "eval_gain": record["eval_gain_new"],
                "gain_after_install": probe["events"][0]["after"]["gain_new"],
                "comparator_gain": comparator_record["gain_new"], "lead": lead,
                "comparator_lead": comparator_lead, "ratio": lead / comparator_lead,
                "eval_ratio": probe["events"][k]["eval"]["lead"] / comparator["events"][k]["eval"]["lead"],
                # median |gamma| of the block's other channels (the regrowths) at the same record
                "regrowth_gain": record.get("gain_other"),
                "comparator_regrowth_gain": comparator_record.get("gain_other"),
            })
    anchors = []
    for (key, arm, seed), probe in probes.items():
        if arm != "gf1":
            continue
        for k in (1, 2, 3):
            anchors.append({"setting": key, "seed": seed, "event": k,
                            "gain": probe["records"][2 * (k + 1)]["gain_new"],
                            "eval_gain": probe["records"][2 * (k + 1)]["eval_gain_new"]})

    setting_order = {"adam": 0, "adamw": 1, "sgd": 2, "sgd_wd0": 3}
    arm_order = {"V3": 0, "fgf0.2": 1, "fgf0.3": 2, "fgf0.5": 3, "fgf0.7": 4, "fgf1": 5, "rgf1": 6}
    points.sort(key=lambda p: (setting_order[p["setting"]], arm_order[p["arm"]], p["seed"], p["event"]))

    print("\nTable ii-f. Points: first-install gain at the record preceding event k (epoch 2(k+1)), the arm's score lead,")
    print("  the same-setting same-seed gf1 lead, and the ratio. A2 arms use the Adam gf1 probe of the same seed.")
    print(f"  {'setting':8s} {'arm':7s} {'seed':>4s} {'ev':>2s} {'rec':>3s} | {'gain':>7s} {'evalg':>7s} {'gf1 gain':>8s} | {'lead':>6s} {'gf1 lead':>8s} {'ratio':>6s} | {'evalRealRatio':>13s} | {'regrowth g':>10s} {'gf1 regr g':>10s}")
    for p in points:
        print(f"  {p['setting']:8s} {p['arm']:7s} {p['seed']:4d} {p['event']:2d} {p['epoch']:3d} | {p['gain']:7.4f} "
              f"{p['eval_gain']:7.4f} {p['comparator_gain']:8.4f} | {p['lead']:6.3f} {p['comparator_lead']:8.3f} "
              f"{p['ratio']:6.2f} | {fmt(p['eval_ratio']):>13s} | {fmt(p['regrowth_gain'], 4):>10s} {fmt(p['comparator_regrowth_gain'], 4):>10s}")
    print("\n  gf1 anchors (ratio 1 by definition): setting seed event gain")
    for a in sorted(anchors, key=lambda a: (setting_order[a["setting"]], a["seed"], a["event"])):
        print(f"    {a['setting']:8s} s{a['seed']} e{a['event']} gain {a['gain']:.4f} eval_gain {a['eval_gain']:.4f}")

    # Relationship
    def subset(predicate) -> list[dict]:
        return [p for p in points if predicate(p)]

    def describe(label: str, chosen: list[dict], xkey: str = "gain") -> None:
        if len(chosen) < 3:
            print(f"  {label}: n={len(chosen)}, too few")
            return
        x = np.log(np.array([p[xkey] for p in chosen]))
        y = np.log(np.array([p["ratio"] for p in chosen]))
        rho, pvalue = spearman(x, y)
        fit = least_squares(x, y)
        print(f"  {label}: n={len(chosen)} Spearman rho={rho:+.3f} (perm p={pvalue:.5f}); "
              f"log ratio = {fit['a']:+.3f} {fit['b']:+.3f} log {xkey}; R2={fit['r2']:.3f} resid SD={fit['sd']:.3f}")

    print("\nTable ii-h. Compact: per setting/arm and event, first-install gain_new at the preceding record (min-max over seeds)")
    print("  -> score-lead ratio to gf1 (min-max), and the arm's own score lead (min-max).")
    rows = [("adam", "V3"), ("adam", "fgf0.2"), ("adam", "fgf0.3"), ("adam", "fgf0.5"), ("adam", "fgf0.7"),
            ("adam", "fgf1"), ("adam", "rgf1"), ("adamw", "V3"), ("sgd", "V3"), ("sgd_wd0", "V3")]
    for key, arm in rows:
        cells = []
        for k in (1, 2, 3):
            chosen = [p for p in points if p["setting"] == key and p["arm"] == arm and p["event"] == k]
            g = [p["gain"] for p in chosen]
            r = [p["ratio"] for p in chosen]
            lv = [p["lead"] for p in chosen]
            cells.append(f"e{k}: g {min(g):.2f}-{max(g):.2f} -> r {min(r):.2f}-{max(r):.2f} (lead {min(lv):.2f}-{max(lv):.2f})")
        print(f"  {key:8s} {arm:7s} | " + " | ".join(cells))
    for key in ("adam", "adamw", "sgd", "sgd_wd0"):
        text = []
        for k in (1, 2, 3):
            lv = [probes[(key, "gf1", s)]["events"][k]["score"]["lead"] for s in SEEDS]
            g = [probes[(key, "gf1", s)]["records"][2 * (k + 1)]["gain_new"] for s in SEEDS]
            text.append(f"e{k}: g {min(g):.2f}-{max(g):.2f} lead {min(lv):.2f}-{max(lv):.2f}")
        print(f"  {key:8s} gf1     | " + " | ".join(text))

    print("\nRelationship, log(ratio) against log(first-install gain at the preceding record):")
    adam_curve = lambda p: p["setting"] == "adam"
    describe("all non-anchor points", points)
    describe("Adam curve (A1 Adam V3 + A2 fgf*/rgf1)", subset(adam_curve))
    describe("Adam curve without rgf1", subset(lambda p: adam_curve(p) and p["arm"] != "rgf1"))
    describe("Adam curve without fgf1 at event 1 (ratio exactly 1 by identity)",
             subset(lambda p: adam_curve(p) and not (p["arm"] == "fgf1" and p["event"] == 1)))
    for k in (1, 2, 3):
        describe(f"Adam curve, event {k} only", subset(lambda p, k=k: adam_curve(p) and p["event"] == k))
    describe("Adam curve, x = eval_gain", subset(adam_curve), "eval_gain")
    describe("SGD + SGD wd0 points", subset(lambda p: p["setting"] in ("sgd", "sgd_wd0")))

    # Monotonicity on the Adam curve: within each seed and event, across arms ordered by gain
    print("\nMonotonicity on Adam's curve: within each (seed, event), arms sorted by first-install gain; ratio should fall.")
    discordant_total, pairs_total = 0, 0
    for seed in SEEDS:
        for k in (1, 2, 3):
            chosen = sorted(subset(lambda p, seed=seed, k=k: adam_curve(p) and p["seed"] == seed and p["event"] == k),
                            key=lambda p: p["gain"])
            discordant = 0
            pairs = 0
            for i in range(len(chosen)):
                for j in range(i + 1, len(chosen)):
                    if chosen[i]["gain"] == chosen[j]["gain"]:
                        continue
                    pairs += 1
                    if chosen[j]["ratio"] > chosen[i]["ratio"]:
                        discordant += 1
            discordant_total += discordant
            pairs_total += pairs
            print(f"  seed {seed} event {k}: " + ", ".join(f"{p['arm']} {p['gain']:.3f}->{p['ratio']:.2f}" for p in chosen)
                  + f"   discordant pairs {discordant}/{pairs}")
    print(f"  total discordant pairs: {discordant_total}/{pairs_total}")

    # Rule (ii): SGD points against Adam's curve
    print("\nRule (ii): do the SGD points fall on Adam's curve? Adam curve = A1 Adam V3 + A2 (all arms), pooled events 1-3.")
    adam_points = subset(adam_curve)
    x = np.log(np.array([p["gain"] for p in adam_points]))
    y = np.log(np.array([p["ratio"] for p in adam_points]))
    fit = least_squares(x, y)
    t = t95(fit["n"] - 2)
    print(f"  fit: log ratio = {fit['a']:+.4f} + ({fit['b']:+.4f}) log gain; n={fit['n']}, resid SD={fit['sd']:.4f}, "
          f"max |resid|={fit['max_abs_residual']:.4f}, x range gain {math.exp(fit['xmin']):.4f}-{math.exp(fit['xmax']):.4f}; t95={t}")
    # per-event Adam fits as well, since time is confounded with gain
    event_fits = {}
    for k in (1, 2, 3):
        ep = subset(lambda p, k=k: adam_curve(p) and p["event"] == k)
        ex = np.log(np.array([p["gain"] for p in ep]))
        ey = np.log(np.array([p["ratio"] for p in ep]))
        event_fits[k] = least_squares(ex, ey)
    print(f"  {'setting':8s} {'arm':4s} {'seed':>4s} {'ev':>2s} | {'gain':>7s} {'ratio':>6s} {'pred':>6s} {'95% PI':>15s} {'in PI':>5s} {'resid':>7s} {'in x-range':>10s} | {'ev-fit pred':>11s} {'ev PI':>15s} {'in':>3s}")
    verdict_rows = []
    for p in subset(lambda p: p["setting"] in ("sgd", "sgd_wd0", "adamw")):
        lx = math.log(p["gain"])
        prediction, half, _ = prediction_interval(fit, lx, t)
        residual = math.log(p["ratio"]) - prediction
        inside = abs(residual) <= half
        in_range = fit["xmin"] <= lx <= fit["xmax"]
        ef = event_fits[p["event"]]
        e_prediction, e_half, _ = prediction_interval(ef, lx, t95(ef["n"] - 2))
        e_inside = abs(math.log(p["ratio"]) - e_prediction) <= e_half
        verdict_rows.append({**p, "pred": math.exp(prediction), "inside": inside, "in_range": in_range,
                             "residual": residual, "e_inside": e_inside, "e_pred": math.exp(e_prediction)})
        print(f"  {p['setting']:8s} {p['arm']:4s} {p['seed']:4d} {p['event']:2d} | {p['gain']:7.4f} {p['ratio']:6.2f} "
              f"{math.exp(prediction):6.2f} [{math.exp(prediction - half):6.2f},{math.exp(prediction + half):6.2f}] "
              f"{'yes' if inside else 'NO':>5s} {residual:+7.3f} {'yes' if in_range else 'no':>10s} | "
              f"{math.exp(e_prediction):11.2f} [{math.exp(e_prediction - e_half):6.2f},{math.exp(e_prediction + e_half):6.2f}] "
              f"{'yes' if e_inside else 'NO':>3s}")
    for setting in ("sgd", "sgd_wd0", "adamw"):
        rows = [r for r in verdict_rows if r["setting"] == setting]
        print(f"  {setting}: inside pooled 95% PI {sum(r['inside'] for r in rows)}/{len(rows)}; inside per-event PI "
              f"{sum(r['e_inside'] for r in rows)}/{len(rows)}; within Adam's gain range {sum(r['in_range'] for r in rows)}/{len(rows)}; "
              f"mean log residual {np.mean([r['residual'] for r in rows]):+.3f} (ratio x{math.exp(np.mean([r['residual'] for r in rows])):.2f}); "
              f"residual < 0 in {sum(r['residual'] < 0 for r in rows)}/{len(rows)}")
    adam_residuals = fit["residuals"]
    print(f"  Adam's own residuals: mean {adam_residuals.mean():+.3f}, SD {adam_residuals.std(ddof=2):.3f}, "
          f"range [{adam_residuals.min():+.3f}, {adam_residuals.max():+.3f}]")

    # Nearest-gain comparison: SGD points against Adam points of the same event and similar gain
    print("\nNearest Adam point (same event, same seed, closest first-install gain) for each SGD/SGD-wd0/AdamW point:")
    for p in subset(lambda p: p["setting"] in ("sgd", "sgd_wd0", "adamw")):
        candidates = subset(lambda q, p=p: adam_curve(q) and q["event"] == p["event"] and q["seed"] == p["seed"])
        nearest = min(candidates, key=lambda q: abs(math.log(q["gain"]) - math.log(p["gain"])))
        print(f"  {p['setting']:8s} s{p['seed']} e{p['event']} gain {p['gain']:.4f} ratio {p['ratio']:.2f}  vs  "
              f"Adam {nearest['arm']} gain {nearest['gain']:.4f} ratio {nearest['ratio']:.2f}")

    # Growth of the first install's gain, and the regrowths' gain
    print("\nTable ii-g. Growth of the first install's gain_new (median over seeds; per seed in brackets):")
    print("  factor ep2+ -> ep4, increase ep2+ -> ep4, increase ep4 -> ep6, increase ep6 -> ep8;"
          " regrowths' gain (gain_other of the event-0 entry) at ep6 and ep8")
    for key, arm in [("adam", "V3"), ("adamw", "V3"), ("sgd", "V3"), ("sgd_wd0", "V3"), ("adam", "rgf1"),
                     ("adam", "fgf0.2"), ("adam", "fgf0.5"), ("adam", "fgf1"),
                     ("adam", "gf1"), ("adamw", "gf1"), ("sgd", "gf1"), ("sgd_wd0", "gf1")]:
        rows = [probes.get((key, arm, seed)) for seed in SEEDS]
        if any(r is None for r in rows):
            print(f"  {key} {arm}: MISSING")
            continue
        g2 = [r["events"][0]["after"]["gain_new"] for r in rows]
        g4 = [r["records"][4]["gain_new"] for r in rows]
        g6 = [r["records"][6]["gain_new"] for r in rows]
        g8 = [r["records"][8]["gain_new"] for r in rows]
        o6 = [r["records"][6]["gain_other"] for r in rows]
        o8 = [r["records"][8]["gain_other"] for r in rows]
        factor = [b / a for a, b in zip(g2, g4)]
        inc24 = [b - a for a, b in zip(g2, g4)]
        inc46 = [b - a for a, b in zip(g4, g6)]
        inc68 = [b - a for a, b in zip(g6, g8)]
        show = lambda vs, d=3: f"{np.median(vs):.{d}f} [{', '.join(f'{v:.{d}f}' for v in vs)}]"
        print(f"  {key:8s} {arm:6s}: x{show(factor, 2)}  +{show(inc24)}  +{show(inc46)}  +{show(inc68)}  "
              f"regrowth gain ep6 {show(o6)} ep8 {show(o8)}")

    # Per-event Adam curves and the residuals of the other settings' points
    print("\nRule (ii), per event. Primary Adam curve = Adam V3 + fgf0.2..fgf1 (tiny regrowths, like SGD V3);")
    print("  rgf1 is left out (identical to V3 at event 1; gain-1 regrowths at events 2-3). Residual = log(ratio) - fit.")
    print("  'z' = residual / Adam's residual SD at that event.")
    for xkey in ("gain", "eval_gain"):
        for include_rgf1 in (False, True):
            label = f"x = log {xkey}, Adam curve {'with' if include_rgf1 else 'without'} rgf1"
            print(f"\n  [{label}]")
            for k in (1, 2, 3):
                adam = subset(lambda p, k=k: p["setting"] == "adam" and p["event"] == k
                              and (include_rgf1 or p["arm"] != "rgf1"))
                ax = np.log(np.array([p[xkey] for p in adam]))
                ay = np.log(np.array([p["ratio"] for p in adam]))
                efit = least_squares(ax, ay)
                rho, pvalue = spearman(ax, ay, permutations=5000)
                print(f"    event {k}: Adam n={efit['n']} log ratio = {efit['a']:+.3f} {efit['b']:+.3f} log {xkey}; "
                      f"R2={efit['r2']:.3f}; resid SD={efit['sd']:.3f}; Spearman {rho:+.3f} (p={pvalue:.4f}); "
                      f"x range {math.exp(efit['xmin']):.3f}-{math.exp(efit['xmax']):.3f}")
                for setting in ("sgd", "sgd_wd0", "adamw"):
                    others = subset(lambda p, k=k, setting=setting: p["setting"] == setting and p["event"] == k)
                    residuals = []
                    for p in others:
                        lx = math.log(p[xkey])
                        prediction, half, _ = prediction_interval(efit, lx, t95(efit["n"] - 2))
                        residuals.append((math.log(p["ratio"]) - prediction, abs(math.log(p["ratio"]) - prediction) <= half,
                                          math.exp(prediction)))
                    text = ", ".join(f"s{p['seed']} x={p[xkey]:.3f} r={p['ratio']:.2f} pred={pr:.2f} res={res:+.3f} "
                                     f"z={res / efit['sd']:+.1f}{'' if inside else ' OUT'}"
                                     for p, (res, inside, pr) in zip(others, residuals))
                    print(f"      {setting:8s}: {text}")

    # Monotonicity without rgf1
    discordant_total, pairs_total = 0, 0
    for seed in SEEDS:
        for k in (1, 2, 3):
            chosen = sorted(subset(lambda p, seed=seed, k=k: p["setting"] == "adam" and p["arm"] != "rgf1"
                                   and p["seed"] == seed and p["event"] == k), key=lambda p: p["gain"])
            for i in range(len(chosen)):
                for j in range(i + 1, len(chosen)):
                    pairs_total += 1
                    discordant_total += chosen[j]["ratio"] > chosen[i]["ratio"]
    print(f"\n  Monotonicity without rgf1: discordant pairs {discordant_total}/{pairs_total} "
          f"(within seed and event, ordered by first-install gain)")
    for k in (1, 2, 3):
        d, n = 0, 0
        for seed in SEEDS:
            chosen = sorted(subset(lambda p, seed=seed, k=k: p["setting"] == "adam" and p["arm"] != "rgf1"
                                   and p["seed"] == seed and p["event"] == k), key=lambda p: p["gain"])
            for i in range(len(chosen)):
                for j in range(i + 1, len(chosen)):
                    n += 1
                    d += chosen[j]["ratio"] > chosen[i]["ratio"]
        print(f"    event {k}: {d}/{n}")

    # rgf1 against V3 at events 2-3: same first install, different regrowth gain
    print("\n  rgf1 against V3 (same untouched first install; rgf1's regrowths floored at 1):")
    for seed in SEEDS:
        for k in (2, 3):
            v3 = next(p for p in points if p["setting"] == "adam" and p["arm"] == "V3" and p["seed"] == seed and p["event"] == k)
            rg = next(p for p in points if p["setting"] == "adam" and p["arm"] == "rgf1" and p["seed"] == seed and p["event"] == k)
            print(f"    s{seed} e{k}: V3 gain {v3['gain']:.3f} regrowth gain {fmt(v3['regrowth_gain'], 3)} ratio {v3['ratio']:.2f} | "
                  f"rgf1 gain {rg['gain']:.3f} regrowth gain {fmt(rg['regrowth_gain'], 3)} ratio {rg['ratio']:.2f}")

    print("\n  Regrowth gain at the preceding record (events 2, 3) for V3 arms, per setting:")
    for key in ("adam", "adamw", "sgd", "sgd_wd0"):
        text = ", ".join(f"s{p['seed']} e{p['event']} {p['regrowth_gain']:.3f}" for p in points
                         if p["setting"] == key and p["arm"] == "V3" and p["event"] >= 2)
        print(f"    {key:8s}: {text}")

    # Round-3 cross-check of the ratios quoted in the plan
    print("\nRound-3 cross-check of 'V3/gain-1 ratio 1.6-1.8 (SGD) vs 2.5-2.6 (Adam)' at event 1:")
    for seed in SEEDS:
        sgd_v3 = load(ROUND3, f"resnet18_sgd_V3_eval_seed{seed}_replay-adam-V3")
        sgd_base = load(ROUND3, f"resnet18_sgd_baseline_eval_seed{seed}_replay-adam-V3")
        adam_v3 = load(ROUND2, f"resnet18_adam_V3_eval_seed{seed}")
        adam_gf1 = load(ROUND3, f"resnet18_adam_V3_eval_seed{seed}_gf1_replay-V3")
        if None in (sgd_v3, sgd_base, adam_v3, adam_gf1):
            print(f"  seed {seed}: MISSING")
            continue
        lead = lambda run, k: score_lead(run["growth"][k]["first_order_improvements"])["lead"]
        new_sgd = probes.get(("sgd", "V3", seed)), probes.get(("sgd", "gf1", seed))
        print(f"  seed {seed}: SGD V3/SGD-baseline (round 3) e1..e3 "
              f"{' '.join(f'{lead(sgd_v3, k) / lead(sgd_base, k):.2f}' for k in (1, 2, 3))}; "
              f"Adam V3/gf1 (rounds 2/3) e1..e3 {' '.join(f'{lead(adam_v3, k) / lead(adam_gf1, k):.2f}' for k in (1, 2, 3))}; "
              f"SGD V3/SGD-gf1 (round 4) e1..e3 "
              f"{' '.join(f'{new_sgd[0]['events'][k]['score']['lead'] / new_sgd[1]['events'][k]['score']['lead']:.2f}' for k in (1, 2, 3))}")
    return {"points": points, "fit": fit, "verdict_rows": verdict_rows}


def main() -> None:
    """Run both parts and report missing files."""
    part_one()
    part_two()
    print("\nMissing files:", MISSING if MISSING else "none")


if __name__ == "__main__":
    main()
