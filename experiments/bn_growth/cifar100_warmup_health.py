"""Health check of the warm-up runs on CIFAR-100 (follow-up indices 782-792). It prints no loss and no accuracy.

Usage::

    python cifar100_warmup_health.py RUNS LOGS CIFAR100_RUNS CONTROL_RUNS CIFAR100 --expect 782-792

The arguments are folders. ``CIFAR100_RUNS`` holds the finished runs 689-728, ``CONTROL_RUNS`` the finished runs
771-780, both of which passed their own checks, and ``CIFAR100`` holds ``cifar-100-python``. It is used on every record
before any readout is opened, and the last time on exactly the folders that ``cifar100_warmup_analysis.py`` reads, with
``--expect 782-792``.

``RW`` (782-791) is ``R`` (709-718) with a learning-rate warm-up over the first five epochs. Every run is compared with
the finished ``R`` of its seed:

1. Its options are R's, but for the warm-up.
2. It read the published files of CIFAR-100, and it has R's widths and number of parameters in every epoch. It has no
   trace of growth, closed channels, copied tensors or restarts.
3. It holds every epoch, with finite numbers and R's learning rates. The optimizer used the rates of the plan's formula
   at the first and last step of epochs 1-5, and exactly R's from the end of epoch 5 on.
4. It drew its training images in the order of R, and in that of no other seed.
5. It has R's loss and accuracy before training, and those of no other run. In no epoch does it have the training loss
   of another run in the same epoch: with R's own, the warm-up would have done nothing.
6. The final evaluation leaves the network as it was, and everything the analysis reads is there. The saved test
   outputs give the recorded loss and accuracy.
7. It has one log, without a sign of a broken GPU, and it did not run on margpu020. If a run is repeated, move the
   record, the outputs and the log of the discarded attempt away.

A run that ends at a test accuracy of 20% or less is healthy if nothing else is wrong: the plan keeps it, and the
analysis names it. The check does not mention it, because that would tell a result.

The analysis also reads finished runs, so their final numbers must still be plausible and be those of their saved
outputs. Index 792 must repeat the first nine epochs of the finished run 709, bit for bit. The plan says what follows if
it differs.

If the torch, driver or cuDNN version is not that of the finished runs, the check fails and the stage stops until that
is decided. The records do not hold the weights: ``checks/cifar100_warmup_compare.py`` compares every tensor, on the
CPU.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

import cifar100_analysis
import cifar100_control_analysis as control_analysis
import cifar100_control_health as control
import cifar100_health as stage
import cifar100_warmup_analysis as analysis
from branch_health import SUSPICIOUS, hardware_problems, index_list
from cifar100_control_health import Run, folder_report, read_folders
from early_widening_analysis import group_runs
from opening_health import collected
from procedure_health import option_problems
from width_health import ablation_problems, epoch_problems, width_problems

#: Epochs of the warm-up. Written here again, so that the check does not follow the harness.
WARMUP_EPOCHS = 5
#: Relative difference between two ways to compute the same learning rate.
RATE_TOLERANCE = 1e-12
#: What a run that did not learn has. The plan keeps such a run.
NOT_LEARNED = ("did not learn", "the training loss did not fall")


def planned_rates(rate: float, epoch: int, steps: int) -> tuple[float, float]:
    """The learning rates of the first and last step of an epoch (from 1) of ``steps`` steps, from R's rate in it."""
    first, last = (min(step / (WARMUP_EPOCHS * steps), 1.0) for step in ((epoch - 1) * steps + 1, epoch * steps))
    return rate * first, rate * last


def rate_problems(run: Run, even: Run) -> list[str]:
    """Epochs whose first or last step used another learning rate than the plan's."""
    limit, steps = run["config"]["limit_train_batches"], stage.TRAINING_IMAGES // run["config"]["batch_size"]
    steps = steps if limit is None else min(limit, steps)
    wrong = []
    for epoch, known in zip(run["epochs"], even["epochs"], strict=True):
        used, planned = epoch["lr_used"], planned_rates(known["lr"], known["epoch"], steps)
        if len(used) != 2 or any(
                one != other if other == known["lr"] else not math.isclose(one, other, rel_tol=RATE_TOLERANCE)
                for one, other in zip(used, planned, strict=True)):
            wrong.append(epoch["epoch"])
    return [f"other learning rates than the plan's in {len(wrong)} epochs, first {wrong[0]}"] if wrong else []


def start_problems(run: Run, even: Run, others: Sequence[Run]) -> list[str]:
    """Another test before training than R's, or the one of yet another run."""
    problems = [] if run["initial_test"] == even["initial_test"] else ["another first test than R's"]
    return problems + stage.first_test_problems(run, others) + stage.fixed_problems(run)


def warmup_problems(run: Run, finished: cifar100_analysis.Runs, new: Sequence[Run], folder: Path,
                    labels: np.ndarray) -> list[str]:
    """Everything wrong with the record of a warm-up run, against the finished runs and the other new ones."""
    even = finished["R"][run["config"]["seed"]]
    others = [*(other for arm in finished.values() for other in arm.values() if other is not even), *new]
    # The folder of the data set may be named otherwise: its files are identified by their digests.
    options = {"warmup_epochs": WARMUP_EPOCHS, "cifar100_root": run["config"].get("cifar100_root")}
    problems = collected({
        "dataset": lambda: [] if run["dataset"] == stage.DATASET else ["not the published CIFAR-100"],
        "options": lambda: option_problems(run, even, options),
        "widths": lambda: width_problems(stage.with_ten_outputs(run), even["hidden_widths"]),
        "epochs": lambda: epoch_problems(run, even),
        "learning rates": lambda: rate_problems(run, even),
        "other runs": lambda: control.shared_problems(run, [even, *others]),
        "data order": lambda: stage.seed_problems(run, even, others),
        "start": lambda: start_problems(run, even, others),
        "ablation": lambda: ablation_problems(run),
        "final numbers": lambda: stage.final_problems(run),
        "saved outputs": lambda: stage.output_problems(run, folder, labels),
    })
    if run["final_test"]["accuracy"] > stage.LEARNED:
        return problems
    return [problem for problem in problems if not any(known in problem for known in NOT_LEARNED)]


def run_problems(run: Run, log: str | None, finished: cifar100_analysis.Runs, new: Sequence[Run], folder: Path,
                 labels: np.ndarray) -> list[str]:
    """Everything wrong with a run. A record that cannot be read as planned is a problem of that run.

    ``finished`` holds the runs 689-728 and 771-780 by arm and seed, ``new`` the finished warm-up runs, and ``folder``
    their saved test outputs.
    """
    problems = ["no log"] if log is None else sorted(set(SUSPICIOUS.findall(log)))
    index = run["config"]["followup_index"]
    if run.get("status") != ("stopped" if index in analysis.REPEATS else "done"):
        return [*problems, f"status {run.get('status')}"]
    problems += collected({"environment": lambda: hardware_problems(run) + (
        [] if run["environment"].get("gromo_sha") else ["no commit in the record"])})
    if index in analysis.REPEATS:
        original = next(known for known in finished["R"].values()
                        if known["config"]["followup_index"] == analysis.REPEATS[index])
        return problems + collected({"repeat": lambda: control.repeat_problems(run, original)})
    if analysis.arm_of(run) is None:
        return [*problems, "not a warm-up run"]
    others = [other for other in new if other["config"]["followup_index"] != index]
    return problems + collected({"record": lambda: warmup_problems(run, finished, others, folder, labels)})


def main(argv: Sequence[str] | None = None) -> int:
    """Check a folder of runs against their logs and the finished runs.

    Returns
    -------
    int
        0 if exactly the expected runs are there, healthy, and made with one commit and with the versions of the
        finished runs, whose recorded test losses and accuracies are those of their saved outputs; 1 if not, 2 if
        there is nothing to check
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ("runs", "logs", "finished", "control", "cifar100"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--expect", type=index_list, required=True, help="the submitted follow-up indices")
    arguments = parser.parse_args(argv)
    runs, logs = read_folders(arguments.runs, arguments.logs)
    if not runs:
        print("no runs")
        return 2
    folders = {arguments.finished: group_runs(arguments.finished, cifar100_analysis.NEW),
               arguments.control: group_runs(arguments.control, control_analysis.NEW)}
    finished = {arm: by_seed for found in folders.values() for arm, by_seed in found.items()}
    if any(sorted(by_seed) != list(analysis.SEEDS) for by_seed in finished.values()):
        raise ValueError("the finished runs are those of seeds 0-9")
    labels = cifar100_analysis.label_file(arguments.cifar100)
    new = [run for run in runs if analysis.arm_of(run) is not None and run.get("status") == "done"]
    return folder_report(
        runs, logs, arguments.expect, analysis.arm_of,
        lambda run, log: run_problems(run, log, finished, new, arguments.runs, labels),
        [run for arm in finished.values() for run in arm.values()],
        [problem for folder, found in folders.items() for problem in control.finished_problems(found, folder, labels)])


if __name__ == "__main__":
    sys.exit(main())
