"""Summary tables for round 3 of the BatchNorm growth experiments.

Usage: python analyze_round3.py <round-3 results dir>

Reads the round-3 runs and their partners from earlier rounds (paths below)
and prints: status, the control, final and epoch-16 accuracy per arm,
paired contrasts, stage-0 counts, and regrowth collapse statistics.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

# Evidence layout: round 2's stage A (free runs) and stage B (replays) both
# sit in ../followup/results; the first grid sits in ../results.
EVIDENCE = Path(__file__).resolve().parent.parent
STAGE_A = EVIDENCE / "followup" / "results"
STAGE_B = EVIDENCE / "followup" / "results"
FIRST_GRID = [EVIDENCE / "results"]
SEEDS = (0, 1, 2)


def load(directory: Path, name: str) -> dict | None:
    """The run's JSON, or None."""
    path = directory / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def final(run: dict | None) -> float | None:
    """Final test accuracy in percent."""
    if run is None or run.get("status") != "done":
        return None
    return 100 * run["final_test"]["accuracy"]


def at_epoch(run: dict | None, epoch: int) -> float | None:
    """Test accuracy in percent after ``epoch`` (1-based)."""
    if run is None or len(run["epochs"]) < epoch:
        return None
    return 100 * run["epochs"][epoch - 1]["test_accuracy"]


def stage0_events(run: dict | None) -> int | None:
    """Growth events on a stage-0 block (layer 0 or 4)."""
    if run is None:
        return None
    return sum(1 for event in run["growth"] if event["layer_index"] in (0, 4))


def collapse(run: dict | None) -> dict | None:
    """Regrowth collapse: installs into a block that already had channels.

    ``ratio`` is the median gain of the event's new channels two epochs after
    install over the gain at install (after any floor). Collapsed: ratio < 0.5.
    ``dead_end``: the event's ``dead_fraction_new`` at the last epoch (round 3
    only; earlier runs fall back to median bias / median gain < -3).
    """
    if run is None:
        return None
    by_event: dict[int, list[tuple[int, dict]]] = {}
    for epoch in run["epochs"]:
        for state in epoch.get("channels", []):
            by_event.setdefault(state["event"], []).append((epoch["epoch"], state))
    regrowths, collapsed, dead_end, install_gains = 0, 0, [], []
    for event_index, event in enumerate(run["growth"]):
        installed = event.get("channels_installed")
        if not installed or event["channel_range"][0] == 0:
            continue
        regrowths += 1
        install_gains.append(installed["gain_new"])
        trace = by_event.get(event_index, [])
        later = [state for epoch, state in trace if epoch == event["epoch"] + 2]
        if later and installed["gain_new"] > 0 and later[0]["gain_new"] / installed["gain_new"] < 0.5:
            collapsed += 1
        if trace:
            last = trace[-1][1]
            if "dead_fraction_new" in last:
                dead_end.append(last["dead_fraction_new"])
            elif last.get("gain_new"):
                dead_end.append(float(last["bias_new"] / last["gain_new"] < -3))
    return {
        "regrowths": regrowths,
        "collapsed": collapsed,
        "median_install_gain": statistics.median(install_gains) if install_gains else None,
        "mean_dead_at_end": statistics.mean(dead_end) if dead_end else None,
    }


def fmt(values: list[float | None], digits: int = 2) -> str:
    """Values joined with ' / '."""
    return " / ".join("-" if value is None else f"{value:.{digits}f}" for value in values)


def diff(a: list[float | None], b: list[float | None]) -> list[float | None]:
    """Element-wise a - b."""
    return [None if x is None or y is None else x - y for x, y in zip(a, b)]


def main() -> None:
    """Print the round-3 tables."""
    round3 = Path(sys.argv[1])
    runs = sorted(round3.glob("*.json"))
    print(f"== status ({len(runs)} runs in {round3})")
    for path in runs:
        run = json.loads(path.read_text())
        environment = run["environment"]
        peak = max((event.get("peak_memory_gib") or 0) for event in run["growth"]) if run["growth"] else 0
        print(f"{run['run']:58s} {run['status']:7s} {environment['gpu']} {environment['host']} "
              f"{(environment['gromo_sha'] or '')[:8]} {run.get('seconds', 0) / 60:5.1f} min "
              f"growth peak {peak:.2f} GiB rejected {run.get('rejected_events')} {run.get('error', '')}")

    def r3(name: str) -> dict | None:
        return load(round3, name)

    def a(name: str) -> dict | None:
        return load(STAGE_A, name)

    def b(name: str) -> dict | None:
        return load(STAGE_B, name)

    print("\n== control: index 41 vs stage-A index 25")
    new, old = r3("resnet18_sgd_baseline_eval_seed0"), a("resnet18_sgd_baseline_eval_seed0")
    if new and old:
        same_train = [e["train_loss"] for e in new["epochs"]] == [e["train_loss"] for e in old["epochs"]]
        same_layers = [g["layer_index"] for g in new["growth"]] == [g["layer_index"] for g in old["growth"]]
        same_amplitudes = [g["amplitude"] for g in new["growth"]] == [g["amplitude"] for g in old["growth"]]
        print(f"train losses identical {same_train}, layers {same_layers}, amplitudes {same_amplitudes}, "
              f"final {final(new)} vs {final(old)}")

    arms: dict[str, list[dict | None]] = {
        # earlier rounds
        "adam baseline free (A)": [a(f"resnet18_adam_baseline_eval_seed{s}") for s in SEEDS],
        "adam V3 free (A)": [a(f"resnet18_adam_V3_eval_seed{s}") for s in SEEDS],
        "adam baseline on V3 seq (B)": [b(f"resnet18_adam_baseline_eval_seed{s}_replay-V3") for s in SEEDS],
        "sgd baseline free (A)": [a(f"resnet18_sgd_baseline_eval_seed{s}") for s in SEEDS],
        # round 3
        "sgd V3 free": [r3(f"resnet18_sgd_V3_eval_seed{s}") for s in SEEDS],
        "sgd V3 on adam V3 seq": [r3(f"resnet18_sgd_V3_eval_seed{s}_replay-adam-V3") for s in SEEDS],
        "sgd baseline on adam V3 seq": [r3(f"resnet18_sgd_baseline_eval_seed{s}_replay-adam-V3") for s in SEEDS],
        "adam baseline keep free": [r3(f"resnet18_adam_baseline_eval_seed{s}_keepopt") for s in SEEDS],
        "adam V3 keep free": [r3(f"resnet18_adam_V3_eval_seed{s}_keepopt") for s in SEEDS],
        "adam V3 keep on V3 seq": [r3(f"resnet18_adam_V3_eval_seed{s}_keepopt_replay-V3") for s in SEEDS],
        "adam baseline keep on V3 seq": [r3(f"resnet18_adam_baseline_eval_seed{s}_keepopt_replay-V3") for s in SEEDS],
        "adam V3 gf1 free": [r3(f"resnet18_adam_V3_eval_seed{s}_gf1") for s in SEEDS],
        "adam V3 gf1 on V3 seq": [r3(f"resnet18_adam_V3_eval_seed{s}_gf1_replay-V3") for s in SEEDS],
        "adam V3 rgf0.2 free": [r3(f"resnet18_adam_V3_eval_seed{s}_rgf0.2") for s in SEEDS],
        "adam V3 rgf0.2 on V3 seq": [r3(f"resnet18_adam_V3_eval_seed{s}_rgf0.2_replay-V3") for s in SEEDS],
    }
    print("\n== per arm, seeds 0/1/2: final %, epoch-16 %, stage-0 events, regrowths collapsed/total, "
          "median install gain, mean dead fraction at end")
    for label, group in arms.items():
        collapses = [collapse(run) for run in group]
        print(f"{label:30s} final {fmt([final(r) for r in group])} | ep16 {fmt([at_epoch(r, 16) for r in group])} | "
              f"stage0 {[stage0_events(r) for r in group]} | collapsed "
              f"{[None if c is None else (c['collapsed'], c['regrowths']) for c in collapses]} | gain "
              f"{fmt([None if c is None else c['median_install_gain'] for c in collapses], 3)} | dead "
              f"{fmt([None if c is None else c['mean_dead_at_end'] for c in collapses])}")

    def contrast(label: str, x: str, y: str) -> None:
        fx, fy = [final(r) for r in arms[x]], [final(r) for r in arms[y]]
        ex, ey = [at_epoch(r, 16) for r in arms[x]], [at_epoch(r, 16) for r in arms[y]]
        print(f"{label:52s} final {fmt(diff(fx, fy))} | ep16 {fmt(diff(ex, ey))}")

    print("\n== paired contrasts (x - y), seeds 0/1/2")
    contrast("SGD: V3 - baseline, free", "sgd V3 free", "sgd baseline free (A)")
    contrast("SGD: V3 - baseline, on adam V3 seq", "sgd V3 on adam V3 seq", "sgd baseline on adam V3 seq")
    contrast("Adam reset: V3 - baseline, free", "adam V3 free (A)", "adam baseline free (A)")
    contrast("Adam keep: V3 - baseline, free", "adam V3 keep free", "adam baseline keep free")
    contrast("Adam reset: V3 - baseline, on V3 seq", "adam V3 free (A)", "adam baseline on V3 seq (B)")
    contrast("Adam keep: V3 - baseline, on V3 seq", "adam V3 keep on V3 seq", "adam baseline keep on V3 seq")
    contrast("keep - reset, V3 on V3 seq", "adam V3 keep on V3 seq", "adam V3 free (A)")
    contrast("keep - reset, baseline on V3 seq", "adam baseline keep on V3 seq", "adam baseline on V3 seq (B)")
    contrast("gf1 - V3, on V3 seq", "adam V3 gf1 on V3 seq", "adam V3 free (A)")
    contrast("gf1 - baseline, on V3 seq", "adam V3 gf1 on V3 seq", "adam baseline on V3 seq (B)")
    contrast("rgf0.2 - V3, on V3 seq", "adam V3 rgf0.2 on V3 seq", "adam V3 free (A)")
    contrast("rgf0.2 - baseline, on V3 seq", "adam V3 rgf0.2 on V3 seq", "adam baseline on V3 seq (B)")
    contrast("gf1 free - baseline free", "adam V3 gf1 free", "adam baseline free (A)")
    contrast("rgf0.2 free - baseline free", "adam V3 rgf0.2 free", "adam baseline free (A)")
    contrast("V3 keep free - baseline free (reset)", "adam V3 keep free", "adam baseline free (A)")


if __name__ == "__main__":
    main()
