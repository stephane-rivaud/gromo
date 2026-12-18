"""Analyse the BatchNorm growth follow-up grid (cifar_growth.py --followup-index).

Usage: python3 analyze_followup.py RESULTS_DIR [RESULTS_DIR ...] [--old OLD_DIR ...]

Prints, per section: run status; pairing checks (same-seed runs identical before
the first growth); reproduction of the first grid's 2080 Ti runs; the Adam cell
(final and epoch-16 accuracy, 2x2 decomposition under train scoring, stage-0
lock-in, improvement retention, BatchNorm gains); the zero-width BatchNorm fix;
the train-scored control; the placement replay; V2 against V3 with eval scoring.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

STAGE0_BLOCK0 = 0


def load(directories: list[str]) -> dict[str, dict]:
    """Newest done-or-not JSON per run name across directories."""
    runs: dict[str, dict] = {}
    for directory in directories:
        for path in sorted(Path(directory).glob("*.json")):
            data = json.loads(path.read_text())
            name = data["run"]
            previous = runs.get(name)
            if previous is None or (previous["status"] != "done" and data["status"] == "done"):
                data["_path"] = str(path)
                runs[name] = data
    return runs


def accuracy_at(run: dict, epoch: int) -> float | None:
    for record in run["epochs"]:
        if record["epoch"] == epoch:
            return record["test_accuracy"]
    return None


def final(run: dict) -> float | None:
    return run.get("final_test", {}).get("accuracy") if run["status"] == "done" else None


def first_divergence(a: dict, b: dict, key: str = "train_loss") -> int | None:
    """First epoch whose value differs (None if identical over the common epochs)."""
    for x, y in zip(a["epochs"], b["epochs"]):
        if x[key] != y[key]:
            return x["epoch"]
    return None


def layers(run: dict) -> list[int]:
    return [event["layer_index"] for event in run["growth"]]


def first_layer_difference(a: dict, b: dict) -> int | None:
    for index, (x, y) in enumerate(zip(layers(a), layers(b))):
        if x != y:
            return index
    return None


def retention(run: dict) -> list[float]:
    """Next-event improvement of the layer grown at the previous event, relative to its value when chosen."""
    values = []
    for before, after in zip(run["growth"], run["growth"][1:]):
        index = before["layer_index"]
        chosen = before["first_order_improvements"][index]
        if chosen > 0:
            values.append(after["first_order_improvements"][index] / chosen)
    return values


def fmt(value: float | None, digits: int = 4) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def pct(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.2f}"


def main(argv: list[str]) -> None:
    old_dirs: list[str] = []
    if "--old" in argv:
        position = argv.index("--old")
        old_dirs = argv[position + 1:]
        argv = argv[:position]
    runs = load(argv)
    old = load(old_dirs) if old_dirs else {}
    seeds = (0, 1, 2)

    print("== Status")
    for name in sorted(runs):
        run = runs[name]
        env = run["environment"]
        peak = max((e.get("peak_memory_train_gib") or 0) for e in run["epochs"]) if run["epochs"] else None
        print(f"{name:52s} {run['status']:7s} {env['host'] or '-':10s} {env['gpu'] or '-':28s} "
              f"final {pct(final(run))} train-peak {fmt(peak, 2)} GiB {run.get('seconds', 0) / 60:.0f} min "
              f"{run.get('error', '')}")

    print("\n== Pairing: same optimizer and seed, epoch-1 train loss identical across arms (before any growth)")
    for optimizer in ("adam", "sgd"):
        for seed in seeds:
            group = [r for r in runs.values() if r["config"]["optimizer"] == optimizer
                     and r["config"]["seed"] == seed and r["epochs"]]
            values = {r["epochs"][0]["train_loss"] for r in group}
            print(f"{optimizer} seed {seed}: {len(group)} runs, {len(values)} distinct epoch-1 train losses")

    if old:
        print("\n== Reproduction of the first grid (same name, old run on an RTX 2080 Ti)")
        for name in sorted(runs):
            if name in old and "2080 Ti" in (old[name]["environment"]["gpu"] or ""):
                divergence = first_divergence(runs[name], old[name])
                print(f"{name:52s} first differing epoch {divergence}  final new {pct(final(runs[name]))} "
                      f"old {pct(final(old[name]))}")

    print("\n== Adam cell: final / epoch-16 test accuracy (%)")
    arms = [("baseline", "eval"), ("V3", "eval"), ("V2", "eval"), ("baseline", "train"),
            ("V1", "train"), ("V2", "train"), ("V3", "train")]
    cell: dict[tuple[str, str, int], dict] = {}
    for variant, scoring in arms:
        cells = []
        for seed in seeds:
            run = runs.get(f"resnet18_adam_{variant}_{scoring}_seed{seed}")
            if run is not None:
                cell[(variant, scoring, seed)] = run
            cells.append(f"{pct(final(run)) if run else 'missing':>6s}/{pct(accuracy_at(run, 16)) if run else '-':>6s}")
        print(f"{variant:8s} {scoring:5s} " + "  ".join(cells))

    def paired(a: tuple[str, str], b: tuple[str, str], getter) -> list[float]:
        differences = []
        for seed in seeds:
            x, y = cell.get((*a, seed)), cell.get((*b, seed))
            if x and y and getter(x) is not None and getter(y) is not None:
                differences.append(100 * (getter(x) - getter(y)))
        return differences

    print("\n== Paired differences (pt; per seed, then mean)")
    contrasts = [
        ("V3 - baseline, eval", ("V3", "eval"), ("baseline", "eval")),
        ("V3 - baseline, train", ("V3", "train"), ("baseline", "train")),
        ("V1 - baseline (honest scoring alone), train", ("V1", "train"), ("baseline", "train")),
        ("V2 - baseline (identity init alone), train", ("V2", "train"), ("baseline", "train")),
        ("V3 - V2 (honest scoring given identity init), train", ("V3", "train"), ("V2", "train")),
        ("V3 - V1 (identity init given honest scoring), train", ("V3", "train"), ("V1", "train")),
    ]
    for label, a, b in contrasts:
        for title, getter in (("final", final), ("epoch 16", lambda r: accuracy_at(r, 16))):
            values = paired(a, b, getter)
            mean = statistics.mean(values) if values else None
            print(f"{label:55s} {title:8s} {' '.join(f'{v:+.2f}' for v in values):24s} mean {fmt(mean, 2)}")

    print("\n== Stage-0 lock-in (events on Stage 0 Block 0 out of 20) and layer sequences")
    for key, run in sorted(cell.items()):
        sequence = layers(run)
        print(f"{key[0]:8s} {key[1]:5s} seed {key[2]}: {sequence.count(STAGE0_BLOCK0):2d}  {sequence}")

    print("\n== Improvement retention after a stage-0 install (next-event value / value when chosen)")
    for key, run in sorted(cell.items()):
        values = []
        for before, after in zip(run["growth"], run["growth"][1:]):
            if before["layer_index"] == STAGE0_BLOCK0 and before["first_order_improvements"][0] > 0:
                values.append(after["first_order_improvements"][0] / before["first_order_improvements"][0])
        print(f"{key[0]:8s} {key[1]:5s} seed {key[2]}: n={len(values):2d} median {fmt(statistics.median(values) if values else None, 3)}")

    print("\n== Parts of the grown layer's improvement at install and at the next event (first event)")
    for key, run in sorted(cell.items()):
        if len(run["growth"]) < 2 or "parameter_update_decreases" not in run["growth"][0]:
            continue
        first, second = run["growth"][0], run["growth"][1]
        index = first["layer_index"]
        print(f"{key[0]:8s} {key[1]:5s} seed {key[2]}: layer {index} "
              f"install PUD {first['parameter_update_decreases'][index]:.3g} NNI {first['new_neuron_improvements'][index]:.3g} | "
              f"next PUD {second['parameter_update_decreases'][index]:.3g} NNI {second['new_neuron_improvements'][index]:.3g}")

    print("\n== BatchNorm gain of the first event's channels: at install, then end of epochs 4, 8, 16, 50")
    for key, run in sorted(cell.items()):
        installed = run["growth"][0].get("channels_installed") or {}
        trail = []
        for epoch in (4, 8, 16, 50):
            record = next((e for e in run["epochs"] if e["epoch"] == epoch), None)
            state = next((c for c in (record or {}).get("channels", []) if c["event"] == 0), None)
            trail.append(f"{fmt(state.get('gain_new'), 3)}/{fmt(state.get('gain_other'), 3)}" if state else "-")
        print(f"{key[0]:8s} {key[1]:5s} seed {key[2]}: s*={run['growth'][0]['amplitude']:<9.4g} "
              f"install gain {fmt(installed.get('gain_new'), 3)} eval-gain {fmt(installed.get('eval_gain_new'), 3)} "
              f"fan-out {fmt(installed.get('fan_out_new'), 3)} | new/other gain at 4,8,16,50: {'  '.join(trail)}")

    print("\n== Zero-width BatchNorm fix (eval scoring): fixed vs unfixed, same seed")
    for optimizer, variant in (("adam", "baseline"), ("sgd", "baseline"), ("adam", "V3")):
        for seed in seeds:
            fixed = runs.get(f"resnet18_{optimizer}_{variant}_eval_seed{seed}_zwfix")
            plain = runs.get(f"resnet18_{optimizer}_{variant}_eval_seed{seed}")
            optimizer_label = f"{optimizer} {variant}"
            if not fixed or not plain:
                print(f"{optimizer_label} seed {seed}: missing")
                continue
            first = first_layer_difference(fixed, plain)
            e0f, e0p = fixed["growth"][0], plain["growth"][0]
            print(f"{optimizer_label} seed {seed}: final fixed {pct(final(fixed))} unfixed {pct(final(plain))} "
                  f"diff {fmt(None if final(fixed) is None or final(plain) is None else 100 * (final(fixed) - final(plain)), 2)} | "
                  f"first differing event {first} | first layer {e0f['layer_index']}/{e0p['layer_index']} "
                  f"stage-0 events {layers(fixed).count(0)}/{layers(plain).count(0)}")
            print(f"    event-0 improvements fixed   {[round(v, 4) for v in e0f['first_order_improvements']]}")
            print(f"    event-0 improvements unfixed {[round(v, 4) for v in e0p['first_order_improvements']]}")

    print("\n== Control: fix with train scoring (must train identically)")
    fixed = runs.get("resnet18_adam_baseline_train_seed0_zwfix")
    plain = runs.get("resnet18_adam_baseline_train_seed0")
    if fixed and plain:
        training_keys = ("layer_index", "free_choice_index", "first_order_improvements", "line_search",
                         "amplitude", "added_neurons", "rejected", "loss_before_train", "loss_scored_train",
                         "loss_installed_train", "gap_train", "survival_train", "channels_installed")
        mismatched = sorted({key for a, b in zip(fixed["growth"], plain["growth"])
                             for key in training_keys if a.get(key) != b.get(key)})
        differing_other = sorted({key for a, b in zip(fixed["growth"], plain["growth"])
                                  for key in a if key not in training_keys and a.get(key) != b.get(key)})
        print(f"first differing train-loss epoch {first_divergence(fixed, plain)}; "
              f"first differing train-accuracy epoch {first_divergence(fixed, plain, 'train_accuracy')}; "
              f"training-path growth fields that differ: {mismatched or 'none'}; "
              f"other growth fields that differ (allowed): {differing_other}; "
              f"final {pct(final(fixed))} vs {pct(final(plain))}")

    print("\n== Placement replay (eval scoring, Adam): accuracy at epoch 16 / final, parameters at epoch 16")
    for seed in seeds:
        rows = [
            ("baseline (free)", runs.get(f"resnet18_adam_baseline_eval_seed{seed}")),
            ("V3 on baseline's sequence", runs.get(f"resnet18_adam_V3_eval_seed{seed}_replay-baseline")),
            ("V3 (free)", runs.get(f"resnet18_adam_V3_eval_seed{seed}")),
            ("baseline on V3's sequence", runs.get(f"resnet18_adam_baseline_eval_seed{seed}_replay-V3")),
        ]
        for label, run in rows:
            if run is None:
                print(f"seed {seed} {label:28s} missing")
                continue
            parameters_16 = next((e.get("parameters_after_growth", e["parameters"]) for e in run["epochs"] if e["epoch"] == 16), None)
            print(f"seed {seed} {label:28s} {pct(accuracy_at(run, 16)):>6s} / {pct(final(run)):>6s}  params@16 {parameters_16}  "
                  f"stage-0 events {layers(run).count(0)}  status {run['status']}")

    print("\n== V2 vs V3 with eval scoring, seed 0")
    v2, v3 = runs.get("resnet18_adam_V2_eval_seed0"), runs.get("resnet18_adam_V3_eval_seed0")
    if v2 and v3:
        print(f"first differing train-loss epoch {first_divergence(v2, v3)}; layers equal {layers(v2) == layers(v3)}; "
              f"final {pct(final(v2))} vs {pct(final(v3))}")


if __name__ == "__main__":
    main(sys.argv[1:])
