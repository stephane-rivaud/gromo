"""B4 (SGD lr 0.005, decay 5e-4, free choice): the pre-registered rule and the layer sequences.

Reads only JSON files. Prints:

1. run identity checks (config, status, commit, GPU, slurm index, rejected / forced events);
2. the plan's B4 rule, per seed and as a whole;
3. layer sequences and stage counts of B4 and of the references (SGD lr 0.05 free:
   V3 round-3 indices 38-40, baseline follow-up indices 25-27; Adam free: V3 1/7/13,
   baseline 0/6/12), with V3 - baseline per seed.

Layer order: 0 S0B0, 1 S1B0, 2 S2B0, 3 S3B0, 4 S0B1, 5 S1B1, 6 S2B1, 7 S3B1. Stage 0 = {0, 4}.
A "stage-0 event" is a growth record with layer_index in {0, 4} that was not rejected.
Final accuracy = final_test.accuracy (checked against the epoch-50 test accuracy).

Run: python3 rule_and_sequences.py > rule_and_sequences.txt
"""

from __future__ import annotations

import json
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
STAGE0 = (0, 4)
LAYER_NAMES = ("S0B0", "S1B0", "S2B0", "S3B0", "S0B1", "S1B1", "S2B1", "S3B1")

SETTINGS: dict[str, dict[str, tuple[Path, str]]] = {
    "B4 SGD lr0.005 wd5e-4": {
        "V3": (B4, "resnet18_sgd_V3_eval_seed{s}_lr0.005_lsall"),
        "baseline": (B4, "resnet18_sgd_baseline_eval_seed{s}_lr0.005_lsall"),
    },
    "SGD lr0.05 wd5e-4 (ref)": {
        "V3": (ROUND3, "resnet18_sgd_V3_eval_seed{s}"),
        "baseline": (ROUND2, "resnet18_sgd_baseline_eval_seed{s}"),
    },
    "Adam lr1e-3 (ref)": {
        "V3": (ROUND2, "resnet18_adam_V3_eval_seed{s}"),
        "baseline": (ROUND2, "resnet18_adam_baseline_eval_seed{s}"),
    },
}


def load(directory: Path, template: str, seed: int) -> dict[str, Any]:
    """Load one run's JSON."""
    path = directory / f"{template.format(s=seed)}.json"
    with path.open() as handle:
        run = json.load(handle)
    run["_path"] = str(path)
    return run


def sequence(run: dict[str, Any]) -> list[int]:
    """Layer index grown at each event (rejected events kept, marked separately)."""
    return [int(g["layer_index"]) for g in run["growth"]]


def stage0_events(run: dict[str, Any]) -> list[int]:
    """Event numbers at which stage 0 (layer 0 or 4) was grown and not rejected."""
    return [k for k, g in enumerate(run["growth"]) if g["layer_index"] in STAGE0 and not g.get("rejected")]


def final_accuracy(run: dict[str, Any]) -> float:
    """final_test accuracy, checked against the last epoch record."""
    final = float(run["final_test"]["accuracy"])
    last = run["epochs"][-1]
    if last["epoch"] != 50 or abs(float(last["test_accuracy"]) - final) > 0:
        print(f"  NOTE {run['run']}: final_test {final} vs epoch {last['epoch']} test {last['test_accuracy']}")
    return final


def identity(run: dict[str, Any]) -> str:
    """One line describing the run's configuration and provenance."""
    c, e = run["config"], run["environment"]
    rejected = sum(bool(g.get("rejected")) for g in run["growth"])
    forced = sum(bool(g.get("forced")) for g in run["growth"])
    mismatch_free = sum(g["layer_index"] != g["free_choice_index"] for g in run["growth"])
    lr = c["sgd_lr"] if c["optimizer"] == "sgd" else c["adam_lr"]
    return (
        f"{run['run']}: status={run['status']} variant={c['variant']} opt={c['optimizer']} lr={lr:g} "
        f"wd={c['weight_decay']:g} epochs={c['epochs']} scoring={c['scoring']} lsall={c.get('line_search_all')} "
        f"force_from_run={c.get('force_from_run')} force_layers={c.get('force_layers')} "
        f"sha={e.get('gromo_sha', '')[:8]} idx={e.get('slurm_array_task')} gpu={e.get('gpu')} "
        f"events={len(run['growth'])} rejected={rejected} forced={forced} layer!=free_choice={mismatch_free}"
    )


def sample_sd(values: list[float]) -> float:
    """Sample standard deviation (ddof = 1)."""
    return statistics.stdev(values) if len(values) > 1 else float("nan")


def main() -> None:
    """Print the checks, the B4 rule and the sequence comparison."""
    runs: dict[str, dict[str, dict[int, dict[str, Any]]]] = {}
    print("=" * 100)
    print("0. RUN IDENTITY")
    print("=" * 100)
    for setting, arms in SETTINGS.items():
        runs[setting] = {}
        for arm, (directory, template) in arms.items():
            runs[setting][arm] = {}
            for seed in SEEDS:
                run = load(directory, template, seed)
                runs[setting][arm][seed] = run
                print(f"[{setting} | {arm} | seed {seed}] {identity(run)}")
                print(f"    path {run['_path']}")

    print()
    print("=" * 100)
    print("1. B4 RULE: 'V3 free grows stage 0 at 6 or more events while the baseline grows it at 3 or fewer,")
    print("   and V3 - baseline <= -1.5 pt in 3 of 3 seeds.'")
    print("=" * 100)
    b4 = runs["B4 SGD lr0.005 wd5e-4"]
    placement_pass = accuracy_pass = both_pass = 0
    v3_half = base_half = 0
    for seed in SEEDS:
        v3, base = b4["V3"][seed], b4["baseline"][seed]
        n_v3, n_base = len(stage0_events(v3)), len(stage0_events(base))
        acc_v3, acc_base = final_accuracy(v3), final_accuracy(base)
        diff = 100 * (acc_v3 - acc_base)
        v3_ok, base_ok = n_v3 >= 6, n_base <= 3
        placement = v3_ok and base_ok
        accuracy = diff <= -1.5
        v3_half += v3_ok
        base_half += base_ok
        placement_pass += placement
        accuracy_pass += accuracy
        both_pass += placement and accuracy
        print(
            f"seed {seed}: stage-0 events V3 {n_v3} (>=6? {v3_ok}) at {stage0_events(v3)}, "
            f"baseline {n_base} (<=3? {base_ok}) at {stage0_events(base)} -> placement half {placement}; "
            f"final acc V3 {100 * acc_v3:.2f} baseline {100 * acc_base:.2f}, V3 - baseline {diff:+.2f} pt "
            f"(<= -1.5? {accuracy}) -> seed passes both {placement and accuracy}"
        )
    diffs = [100 * (final_accuracy(b4["V3"][s]) - final_accuracy(b4["baseline"][s])) for s in SEEDS]
    print(f"V3 >= 6 stage-0 events in {v3_half}/3 seeds; baseline <= 3 in {base_half}/3 seeds")
    print(f"placement half holds in {placement_pass}/3 seeds -> {'HOLDS' if placement_pass == 3 else 'FAILS'} (3 of 3 needed)")
    print(f"accuracy half holds in {accuracy_pass}/3 seeds -> {'HOLDS' if accuracy_pass == 3 else 'FAILS'} (3 of 3 needed)")
    print(f"whole rule (both halves in the same seed) in {both_pass}/3 seeds -> {'HOLDS' if both_pass == 3 else 'FAILS'}")
    print(f"V3 - baseline mean {statistics.mean(diffs):+.2f} +- {sample_sd(diffs):.2f} pt (sample SD), "
          f"range {min(diffs):+.2f} .. {max(diffs):+.2f}")

    print()
    print("=" * 100)
    print("2. LAYER SEQUENCES (events 0-19), STAGE COUNTS, FINAL ACCURACY")
    print("=" * 100)
    summary: dict[str, dict[str, Any]] = {}
    for setting in SETTINGS:
        print(f"\n--- {setting}")
        counts: dict[str, list[int]] = {"V3": [], "baseline": []}
        accuracies: dict[str, list[float]] = {"V3": [], "baseline": []}
        for seed in SEEDS:
            for arm in ("V3", "baseline"):
                run = runs[setting][arm][seed]
                seq = sequence(run)
                per_layer = [seq.count(i) for i in range(8)]
                per_stage = [per_layer[i] + per_layer[i + 4] for i in range(4)]
                n0 = len(stage0_events(run))
                counts[arm].append(n0)
                accuracies[arm].append(100 * final_accuracy(run))
                last0 = max(stage0_events(run)) if n0 else None
                print(
                    f"seed {seed} {arm:8s} seq {''.join(str(i) for i in seq)} | per layer {per_layer} | "
                    f"per stage {per_stage} | stage-0 events {n0} (last {last0}) | final {100 * final_accuracy(run):.2f} | "
                    f"params {run['final_parameters']}"
                )
            v3s, bases = sequence(runs[setting]["V3"][seed]), sequence(runs[setting]["baseline"][seed])
            first_diff = next((k for k, (a, b) in enumerate(zip(v3s, bases)) if a != b), None)
            same = sum(a == b for a, b in zip(v3s, bases))
            print(f"seed {seed}: first event where V3 and baseline choose differently: {first_diff}; "
                  f"same layer at {same}/20 events; V3 - baseline "
                  f"{accuracies['V3'][-1] - accuracies['baseline'][-1]:+.2f} pt")
        diffs = [a - b for a, b in zip(accuracies["V3"], accuracies["baseline"])]
        summary[setting] = dict(counts=counts, diffs=diffs, accuracies=accuracies)
        print(
            f"stage-0 events V3 {counts['V3']} baseline {counts['baseline']}; "
            f"final V3 {['%.2f' % a for a in accuracies['V3']]} mean {statistics.mean(accuracies['V3']):.2f} +- "
            f"{sample_sd(accuracies['V3']):.2f}; baseline {['%.2f' % a for a in accuracies['baseline']]} mean "
            f"{statistics.mean(accuracies['baseline']):.2f} +- {sample_sd(accuracies['baseline']):.2f}; "
            f"V3 - baseline {['%+.2f' % d for d in diffs]} mean {statistics.mean(diffs):+.2f} +- {sample_sd(diffs):.2f}"
        )

    print()
    print("SUMMARY TABLE (seeds 0/1/2)")
    print("setting | V3 stage-0 events | baseline stage-0 events | V3 final | baseline final | V3 - baseline (pt) | mean +- SD")
    for setting, s in summary.items():
        print(
            f"{setting} | {'/'.join(map(str, s['counts']['V3']))} | {'/'.join(map(str, s['counts']['baseline']))} | "
            f"{'/'.join('%.2f' % a for a in s['accuracies']['V3'])} | "
            f"{'/'.join('%.2f' % a for a in s['accuracies']['baseline'])} | "
            f"{'/'.join('%+.2f' % d for d in s['diffs'])} | {statistics.mean(s['diffs']):+.2f} +- {sample_sd(s['diffs']):.2f}"
        )

    print()
    print("B4 against the SGD lr 0.05 reference, same seed, same arm (pt):")
    for arm in ("V3", "baseline"):
        b4_acc = summary["B4 SGD lr0.005 wd5e-4"]["accuracies"][arm]
        ref_acc = summary["SGD lr0.05 wd5e-4 (ref)"]["accuracies"][arm]
        d = [a - b for a, b in zip(b4_acc, ref_acc)]
        print(f"  {arm}: B4 - lr0.05 = {['%+.2f' % x for x in d]} mean {statistics.mean(d):+.2f}")


if __name__ == "__main__":
    main()
