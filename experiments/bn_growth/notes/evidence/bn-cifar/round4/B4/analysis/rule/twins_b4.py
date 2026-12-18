"""B4 twin checks.

(a) Each B4 baseline run (SGD lr 0.005, decay 5e-4) against its stage-A probe
    resnet18_sgd_baseline_eval_seed{s}_lr0.005_lsall_stop2 (stopped after epoch 2, event 0):
    initial state, epochs 1-2 and the whole event-0 growth record, including the all-candidate
    search (line_search_all) and channels_after_growth. Only timings and memory peaks are ignored.
    Also the lr 0.005 *no-decay* probes (_wd0_), which are not twins: their first difference is shown.
(b) B4 V3 against B4 baseline, same seed: they must share the initial state, epochs 1-2 and
    event 0's statistics exactly. Every key of growth[0] (and of its line_search_all) is listed as
    equal or different; the first epoch where the two runs differ is reported.

Run: python3 twins_b4.py > twins_b4.txt
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

EVIDENCE = Path(
    "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar"
)
B4 = EVIDENCE / "round4" / "B4"
STAGE_A = EVIDENCE / "round4" / "stageA"
SEEDS = (0, 1, 2)
TIMING = {"seconds", "peak_memory_gib", "peak_memory_train_gib"}


def load(path: Path) -> dict[str, Any]:
    """Load one JSON file."""
    with path.open() as handle:
        return json.load(handle)


def first_difference(a: Any, b: Any, path: str = "", ignored: set[str] = TIMING) -> str | None:
    """Path and values of the first difference between two JSON values (exact equality), or None."""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if key in ignored:
                continue
            if key not in a or key not in b:
                return f"{path}.{key} present only in {'second' if key not in a else 'first'}"
            found = first_difference(a[key], b[key], f"{path}.{key}", ignored)
            if found:
                return found
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path} length {len(a)} != {len(b)}"
        for index, (x, y) in enumerate(zip(a, b)):
            found = first_difference(x, y, f"{path}[{index}]", ignored)
            if found:
                return found
        return None
    return None if a == b else f"{path}: {a!r} != {b!r}"


def count_leaves(value: Any) -> int:
    """Number of scalar leaves of a JSON value (to show how much was compared)."""
    if isinstance(value, dict):
        return sum(count_leaves(v) for k, v in value.items() if k not in TIMING)
    if isinstance(value, list):
        return sum(count_leaves(v) for v in value)
    return 1


def max_abs_difference(a: Any, b: Any) -> float | None:
    """Largest absolute difference between numeric leaves of two same-shaped JSON values."""
    if isinstance(a, dict) and isinstance(b, dict):
        values = [max_abs_difference(a[k], b[k]) for k in a if k in b and k not in TIMING]
        values = [v for v in values if v is not None]
        return max(values) if values else None
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        values = [max_abs_difference(x, y) for x, y in zip(a, b)]
        values = [v for v in values if v is not None]
        return max(values) if values else None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(float(a) - float(b))
    return None


def main() -> None:
    """Print the twin checks."""
    print("=" * 100)
    print("(a) B4 baseline vs stage-A probe (SGD lr 0.005, decay 5e-4), through epoch 2 and event 0")
    print("=" * 100)
    for seed in SEEDS:
        full = load(B4 / f"resnet18_sgd_baseline_eval_seed{seed}_lr0.005_lsall.json")
        probe = load(STAGE_A / f"resnet18_sgd_baseline_eval_seed{seed}_lr0.005_lsall_stop2.json")
        assert probe["status"] == "stopped" and len(probe["growth"]) == 1 and len(probe["epochs"]) == 2
        pieces = {
            "initial_parameters": (full["initial_parameters"], probe["initial_parameters"]),
            "initial_test": (full["initial_test"], probe["initial_test"]),
            "epochs 1-2": (full["epochs"][:2], probe["epochs"]),
            "growth[0] (all keys incl. line_search_all, channels_after_growth)": (full["growth"][0], probe["growth"][0]),
        }
        for label, (a, b) in pieces.items():
            diff = first_difference(a, b)
            print(f"seed {seed} {label}: {'BIT-IDENTICAL' if diff is None else 'DIFF ' + diff} "
                  f"({count_leaves(a)} leaves compared)")
        config_diff = {k: (full["config"].get(k), probe["config"].get(k))
                       for k in set(full["config"]) | set(probe["config"])
                       if full["config"].get(k) != probe["config"].get(k)}
        print(f"seed {seed} config differences (B4, probe): {config_diff}; commits "
              f"{full['environment']['gromo_sha'][:8]} / {probe['environment']['gromo_sha'][:8]}")
        g = full["growth"][0]
        print(f"seed {seed} event-0 score lead check: F0={g['first_order_improvements'][0]!r}, "
              f"F4={g['first_order_improvements'][4]!r}")
        # the no-decay probe is not a twin
        wd0 = load(STAGE_A / f"resnet18_sgd_baseline_eval_seed{seed}_lr0.005_wd0_lsall_stop2.json")
        print(f"seed {seed} vs _wd0_ probe (decay 0, not a twin): first difference "
              f"{first_difference(full['epochs'][:2], wd0['epochs'])}")

    print()
    print("=" * 100)
    print("(b) B4 V3 vs B4 baseline, same seed")
    print("=" * 100)
    for seed in SEEDS:
        v3 = load(B4 / f"resnet18_sgd_V3_eval_seed{seed}_lr0.005_lsall.json")
        base = load(B4 / f"resnet18_sgd_baseline_eval_seed{seed}_lr0.005_lsall.json")
        print(f"\n--- seed {seed}")
        for key in ("initial_parameters", "initial_test"):
            diff = first_difference(v3[key], base[key])
            print(f"{key}: {'IDENTICAL' if diff is None else 'DIFF ' + diff}")
        diff = first_difference(v3["epochs"][:2], base["epochs"][:2])
        print(f"epochs 1-2 (all keys but timings, incl. channels): {'IDENTICAL' if diff is None else 'DIFF ' + diff} "
              f"({count_leaves(v3['epochs'][:2])} leaves)")
        first_epoch_diff = None
        for a, b in zip(v3["epochs"], base["epochs"]):
            if first_difference({k: a[k] for k in ("train_loss", "train_accuracy", "test_loss", "test_accuracy")},
                                {k: b[k] for k in ("train_loss", "train_accuracy", "test_loss", "test_accuracy")}):
                first_epoch_diff = a["epoch"]
                break
        e3a, e3b = v3["epochs"][2], base["epochs"][2]
        print(f"first epoch whose train/test numbers differ: {first_epoch_diff} "
              f"(epoch 3 train loss V3 {e3a['train_loss']:.6f} baseline {e3b['train_loss']:.6f})")
        ga, gb = v3["growth"][0], base["growth"][0]
        equal, different = [], []
        for key in sorted(set(ga) | set(gb)):
            if key in TIMING or key == "line_search_all":
                continue
            (equal if first_difference(ga.get(key), gb.get(key)) is None else different).append(key)
        print(f"growth[0] equal keys: {equal}")
        print(f"growth[0] different keys: {different}")
        sa, sb = ga["line_search_all"], gb["line_search_all"]
        s_equal, s_diff = [], []
        for key in sorted(set(sa) | set(sb)):
            if key in TIMING:
                continue
            (s_equal if first_difference(sa.get(key), sb.get(key)) is None else s_diff).append(key)
        print(f"growth[0].line_search_all equal keys: {s_equal}")
        print(f"growth[0].line_search_all different keys: {s_diff}")
        for key in s_diff:
            print(f"   {key}: max |V3 - baseline| = {max_abs_difference(sa.get(key), sb.get(key))}")
        # where the eval-mode curves differ: relative size and amplitude
        worst_rel, worst_at, worst_abs_small = 0.0, None, 0.0
        for layer, (ca, cb) in enumerate(zip(sa["curves"], sb["curves"])):
            for amplitude, x, y in zip(sa["amplitudes"], ca, cb):
                rel = abs(x - y) / abs(y)
                if rel > worst_rel:
                    worst_rel, worst_at = rel, (layer, amplitude, x, y)
                if amplitude <= 4.0:
                    worst_abs_small = max(worst_abs_small, abs(x - y))
        print(f"   curves: max relative |V3 - baseline| / baseline = {worst_rel:.3g} at (layer, amplitude, V3, baseline) "
              f"{worst_at}; max abs difference at amplitudes <= 4: {worst_abs_small:.3g}")
        for key in different:
            if key in ("variant",):
                continue
            mad = max_abs_difference(ga.get(key), gb.get(key))
            print(f"   {key}: V3 {json.dumps(ga.get(key))[:110]} | baseline {json.dumps(gb.get(key))[:110]} | max abs diff {mad}")
        stats_keys = ["first_order_improvements", "parameter_update_decreases", "new_neuron_improvements",
                      "added_neurons", "loss_before_eval", "loss_before_train", "test_loss_before",
                      "test_accuracy_before", "layer_index", "free_choice_index", "amplitudes", "epoch"]
        ok = all(first_difference(ga[k], gb[k]) is None for k in stats_keys)
        print(f"event-0 statistics {stats_keys}: {'ALL IDENTICAL' if ok else 'SOME DIFFER'}")


if __name__ == "__main__":
    main()
