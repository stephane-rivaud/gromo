"""Aggregate the BatchNorm growth grid results (one JSON per run).

Usage: python analyze.py <results_dir> [--markdown out.md]
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def mean_std(values: list[float]) -> str:
    """Mean ± sample std of finite values, or '-'."""
    values = [v for v in values if v is not None and math.isfinite(v)]
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:.4f}"
    return f"{statistics.mean(values):.4f} ± {statistics.stdev(values):.4f}"


def median_of(values: list[float]) -> str:
    """Median of finite values with the 10th-90th percentile range."""
    values = sorted(v for v in values if v is not None and math.isfinite(v))
    if not values:
        return "-"
    low = values[int(0.1 * (len(values) - 1))]
    high = values[int(0.9 * (len(values) - 1))]
    return f"{statistics.median(values):.3g} [{low:.3g}, {high:.3g}]"


def main() -> None:
    """Print per-arm tables."""
    parser = argparse.ArgumentParser()
    parser.add_argument("results_dir")
    parser.add_argument("--markdown", default=None)
    arguments = parser.parse_args()

    runs = []
    for path in sorted(Path(arguments.results_dir).rglob("*.json")):
        try:
            runs.append(json.loads(path.read_text()))
        except json.JSONDecodeError:
            print(f"unreadable: {path}")
    # One record per run name: a rerun's "done" copy wins over an earlier
    # failed copy; otherwise the most advanced copy (most epochs) wins.
    status_rank = {"done": 3, "running": 2, "killed": 1, "failed": 0}
    best: dict[str, dict] = {}
    for run in runs:
        key = (status_rank.get(run.get("status"), -1), len(run.get("epochs", [])))
        current = best.get(run["run"])
        if current is None or key > (status_rank.get(current.get("status"), -1), len(current.get("epochs", []))):
            best[run["run"]] = run
    superseded = len(runs) - len(best)
    runs = sorted(best.values(), key=lambda run: run["run"])
    groups: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    for run in runs:
        config = run["config"]
        groups[(config["model"], config["optimizer"], config["variant"], config["scoring"])].append(run)

    lines = []
    lines.append("| model | opt | variant | scoring | runs (done) | final test acc | final params | "
                 "events (rejected s*=0) | s* median [p10, p90] | gap train | gap eval | "
                 "train-loss jump at install | survival train (held-out) | GPUs |")
    lines.append("|" + "---|" * 14)
    for key in sorted(groups):
        group = groups[key]
        done = [r for r in group if r.get("status") == "done"]
        # Events from finished runs only; s* = 0 events installed nothing.
        all_events = [g for r in done for g in r.get("growth", [])]
        events = [g for g in all_events if not g.get("rejected", False)]
        gpus = sorted({str(r["environment"].get("gpu")) for r in group})
        lines.append(
            "| " + " | ".join([
                *key,
                f"{len(group)} ({len(done)})",
                mean_std([r["final_test"]["accuracy"] for r in done]),
                mean_std([r.get("final_parameters") for r in done]).split(".")[0],
                f"{len(all_events)} ({len(all_events) - len(events)})",
                median_of([g["amplitude"] for g in events]),
                median_of([g["gap_train"] for g in events]),
                median_of([g["gap_eval"] for g in events]),
                median_of([g["loss_installed_train"] - g["loss_before_train"] for g in events]),
                median_of([g["survival_train"]["median"] for g in events]),
                ", ".join(gpus),
            ]) + " |"
        )
    failed = [(r["run"], r.get("error")) for r in runs if r.get("status") == "failed"]
    killed = [(r["run"], r.get("error")) for r in runs if r.get("status") == "killed"]
    running = [r["run"] for r in runs if r.get("status") == "running"]
    text = "\n".join(lines)
    if superseded:
        text += f"\n\n{superseded} superseded copies (reruns) ignored."
    if failed:
        text += "\n\nFailed:\n" + "\n".join(f"- {name}: {error}" for name, error in failed)
    if killed:
        text += "\n\nKilled (time limit, cancel, preemption):\n" + "\n".join(
            f"- {name}: {error}" for name, error in killed)
    if running:
        text += "\n\nStill running, or hard-killed: " + ", ".join(running)
    print(text)
    if arguments.markdown:
        Path(arguments.markdown).write_text(text + "\n")


if __name__ == "__main__":
    main()
