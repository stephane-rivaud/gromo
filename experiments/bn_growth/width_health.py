"""Health check of the fixed-width networks (follow-up indices 498-518). It prints no loss and no accuracy.

Usage::

    python width_health.py FOLDER_OF_RUNS FOLDER_OF_LOGS FOLDER_OF_STAGE_PB_RUNS --expect 498-518

It is used on every record before any readout is opened. For every fixed-width run:

1. its training options are those of stage PB's single-neuron run of the same seed, the control;
2. its widths are the control's final ones, or as many parameters spread over every block, and it never grew;
3. it holds every epoch, at the control's learning rates, with finite numbers, and it learned;
4. it saw the same images in the same order as the other runs of its seed (``data_order``). The control has no such
   record, so index 518, which repeats the control of seed 0, stands for it;
5. its log has no sign of a broken GPU, and it did not run on margpu020.

Index 518 must repeat the control bit for bit, over every epoch, growth event and ablation, on another node.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import width_analysis as analysis
from branch_health import SUSPICIOUS, hardware_problems, index_list, not_finite
from width_analysis import REPEAT_INDEX, repeat_problems

Run = Mapping[str, Any]

#: Options that decide how a network trains and is evaluated once its widths are given.
TRAINING_OPTIONS = (
    "model", "optimizer", "seed", "variant", "scoring", "epochs", "growth_every", "last_growth_epoch", "batch_size",
    "stats_batches", "adam_lr", "limit_train_batches", "limit_test_batches", "eval_batch_size", "zero_width_bn_fix",
    "stop_after_epoch", "final_ablation", "ablation_recalibration_batches", "smoke", "keep_optimizer_state",
)
#: Largest relative difference in parameters between the spread network and the control.
SPREAD_TOLERANCE = 0.005
EPOCH_NUMBERS = ("train_loss", "train_accuracy", "test_loss", "test_accuracy")


def option_problems(run: Run, control: Run) -> list[str]:
    """Training options that are not the control's."""
    return [f"option {name}" for name in TRAINING_OPTIONS if run["config"][name] != control["config"][name]]


def width_problems(run: Run, expected: Sequence[int]) -> list[str]:
    """Widths, parameters or growth that a network of the ``expected`` fixed widths would not have."""
    problems = [] if list(run["hidden_widths"]) == list(expected) else ["widths"]
    if run["config"]["hidden_widths"] != ",".join(map(str, expected)):
        problems.append("the widths asked for")
    counts = {run["initial_parameters"], run["final_parameters"], *(epoch["parameters"] for epoch in run["epochs"])}
    if counts != {analysis.parameters(expected)}:
        problems.append("parameters")
    if run["growth"] or any(epoch["channels"] or "parameters_after_growth" in epoch for epoch in run["epochs"]):
        problems.append("the network grew")
    return problems


def epoch_problems(run: Run, control: Run) -> list[str]:
    """Epochs that are missing, not finite, at another learning rate than the control's, or that taught nothing."""
    epochs, problems = run["epochs"], []
    if [epoch["epoch"] for epoch in epochs] != list(range(1, run["config"]["epochs"] + 1)):
        return ["epochs missing"]
    if [epoch["lr"] for epoch in epochs] != [epoch["lr"] for epoch in control["epochs"]]:
        problems.append("learning rates")
    numbers = [[epoch[name] for name in EPOCH_NUMBERS] for epoch in epochs] + [run["final_test"]]
    if any(True for _path in not_finite(numbers)):
        return [*problems, "a value that is not finite"]
    if epochs[-1]["train_loss"] >= epochs[0]["train_loss"]:
        problems.append("the training loss did not fall")
    if (run["final_test"]["loss"], run["final_test"]["accuracy"]) != (
            epochs[-1]["test_loss"], epochs[-1]["test_accuracy"]) and run["config"]["limit_test_batches"] is None:
        problems.append("the final test is not the last epoch's")
    return problems


def ablation_problems(run: Run) -> list[str]:
    """What is wrong with the final evaluation with recalibrated BatchNorm statistics."""
    record = run.get("final_ablation", {})
    if "reference" not in record or "check" not in record:
        return ["no final ablation"]
    problems = [] if not record["events"] and not record["groups"] else ["the final ablation removed channels"]
    if record["check"] != run["final_test"] or any(
            record["reference"][name] != value for name, value in run["final_test"].items()):
        problems.append("the final ablation changed the network")
    if any(True for _path in not_finite(record["reference"])):
        problems.append("the final ablation holds a value that is not finite")
    return problems


def order_problems(run: Run, others: Sequence[Run]) -> list[str]:
    """Differences from the training images that other runs of the seed saw, each named by its index."""
    order = run["data_order"]
    if len(order) != run["config"]["epochs"] or len(set(order)) != len(order):
        return ["data order: not one digest per epoch"]
    return [f"data order: not that of index {other['config']['followup_index']}"
            for other in others if other["data_order"] != order]


def fixed_problems(run: Run, control: Run, expected: Sequence[int], others: Sequence[Run]) -> list[str]:
    """Everything wrong with a fixed-width run's record."""
    return (option_problems(run, control) + width_problems(run, expected) + epoch_problems(run, control)
            + ablation_problems(run) + order_problems(run, others))


def expected_widths(run: Run, control: Run) -> list[int]:
    """The planned widths of a run, from the control's record alone."""
    grown = analysis.grown_widths(control)
    return analysis.spread(grown) if analysis.arm_of(run) == "spread" else grown


def run_problems(run: Run, log: str | None, control: Run, others: Sequence[Run]) -> list[str]:
    """Everything wrong with a run. A record that cannot be read as planned is a problem of that run.

    ``others`` holds the other new runs of the same seed.
    """
    problems = ["no log"] if log is None else sorted(set(SUSPICIOUS.findall(log)))
    if run.get("status") != "done":
        return [*problems, f"status {run.get('status')}"]
    try:
        problems += hardware_problems(run)
        if run["config"]["followup_index"] == REPEAT_INDEX:
            return problems + repeat_problems(run, control)
        widths = expected_widths(run, control)
        if abs(analysis.parameters(widths) / control["final_parameters"] - 1) > SPREAD_TOLERANCE:
            problems.append("parameters far from the control's")
        problems += fixed_problems(run, control, widths, others)
    except (KeyError, TypeError, AttributeError, IndexError, ValueError) as error:
        problems.append(f"unreadable record ({type(error).__name__}: {error})")
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    """Check a folder of runs against their logs and stage PB.

    Returns
    -------
    int
        0 if exactly the expected runs are there and healthy, 1 if not, 2 if there is nothing to check
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", type=Path)
    parser.add_argument("logs", type=Path)
    parser.add_argument("stage_pb", type=Path)
    parser.add_argument("--expect", type=index_list, required=True, help="the submitted follow-up indices")
    arguments = parser.parse_args(argv)
    runs = sorted((json.loads(path.read_text()) for path in arguments.runs.glob("*.json")),
                  key=lambda run: run["config"]["followup_index"])
    if not runs:
        print("no runs")
        return 2
    logs = {int(path.stem.rsplit("_", 1)[-1]): path.read_text()
            for path in sorted(arguments.logs.rglob("bn-followup-*.err"))}
    failures, hours = 0, 0.0
    for run in runs:
        index, seed = run["config"]["followup_index"], run["config"]["seed"]
        control = json.loads((arguments.stage_pb / analysis.STAGE_PB_NAME.format(seed=seed)).read_text())
        others = [other for other in runs if other is not run and other["config"]["seed"] == seed
                  and other.get("status") == "done"]
        problems = run_problems(run, logs.get(index), control, others)
        failures += bool(problems)
        hours += run.get("seconds", 0) / 3600
        memory = max((epoch["peak_memory_gib"] or 0 for epoch in run["epochs"]), default=0)
        print(index, "repeat" if index == REPEAT_INDEX else analysis.arm_of(run), f"seed {seed}",
              run["environment"]["host"], "FAIL" if problems else "PASS",
              f"| {run.get('seconds', 0) / 60:.1f} min, {memory:.1f} GiB",
              f"| data order compared with {', '.join(str(o['config']['followup_index']) for o in others) or 'none'} |",
              "; ".join(problems[:6]))
    found = [run["config"]["followup_index"] for run in runs]
    wrong = [f"index {index}: {found.count(index)} runs, expected {arguments.expect.count(index)}"
             for index in sorted({*found, *arguments.expect}) if found.count(index) != arguments.expect.count(index)]
    print("\n".join(wrong) if wrong else "the expected runs are all there")
    variants = {tuple(run["environment"].get(key) for key in ("gromo_sha", "torch", "driver", "cudnn")) for run in runs}
    print(f"{len(runs)} runs, {failures} with problems, {hours:.1f} GPU-hours")
    print(f"commit, torch, driver, cuDNN: {sorted(variants, key=str)}")
    return 1 if failures or wrong or len(variants) != 1 else 0


if __name__ == "__main__":
    sys.exit(main())
