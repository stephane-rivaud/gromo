"""Health check of the control of the CIFAR-100 runs (follow-up indices 771-781). It prints no loss and no accuracy.

Usage::

    python cifar100_control_health.py RUNS LOGS CIFAR100_RUNS CIFAR100 --expect 771-781

The arguments are folders. ``CIFAR100_RUNS`` holds the finished runs 689-728, which passed ``cifar100_health.py``, and
``CIFAR100`` holds ``cifar-100-python``. It is used on every record before any readout is opened, and the last time on
exactly the folders that ``cifar100_control_analysis.py`` reads, with ``--expect 771-781``.

``RR`` (771-780) is ``RB`` (719-728) with every channel open from the start, so it has the starting weights of ``R``
(709-718) but for five copied tensors. Every run is compared with the finished ``R`` and ``RB`` of its seed:

1. Its options are RB's, but for the epochs of the openings, which are all 0.
2. It read the published files of CIFAR-100, and it has RB's widths and the exact number of parameters.
3. The groups of channels that RB opens are all opened before the first epoch, and all channels are open at the end.
4. It holds every epoch, at R's learning rates, with finite numbers, and it learned. In no epoch does it have the
   training loss of another run in the same epoch.
5. It drew its training images in the order of R and RB, and in that of no other seed.
6. It copied the tensors that RB copied. The channels of each group start with the median size of the outgoing weights
   that they have in RB, bit for bit, and with BatchNorm gain 1 and bias 0. No other run has the same loss and accuracy
   before training: also R and RB differ, by the copied tensors and by the closed channels.
7. Every group trained in the first epoch. Adam restarted after each of epochs 1-20.
8. The final ablation leaves the network as it was, and everything the analysis reads is there. The saved test outputs
   give the recorded loss and accuracy.
9. It has one log, without a sign of a broken GPU, and it did not run on margpu020. If a run is repeated, move the
   record, the outputs and the log of the discarded attempt away.

The analysis also reads finished runs, so their final numbers must still be plausible and be those of their saved
outputs.

Index 781 must repeat the first nine epochs of the finished run 719, bit for bit. ``RR`` shares no epoch with any run,
so this repeat alone shows that the new commit and the cluster still give the finished numbers. The plan says what
follows if it differs, or if a run of the control did not learn.

If the torch, driver or cuDNN version is not that of the finished runs, the check fails and the stage stops until that
is decided. The records do not hold the weights: ``checks/cifar100_control_compare.py`` compares every tensor, on the
CPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

import cifar100_analysis
import cifar100_control_analysis as analysis
import cifar100_health as stage
import tiny_widths_health as tiny
from branch_health import SUSPICIOUS, hardware_problems, index_list, without
from early_blocks_health import OWN_WEIGHTS, step_problems, training_problems, widening_problems
from early_widening_analysis import group_runs
from early_widening_health import RESTARTS
from opening_health import VERSIONS, Plan, collected, event_problems, opened_problems, reading_problems, versions
from procedure_health import ablation_problems, option_problems
from width_health import epoch_problems

Run = Mapping[str, Any]

#: What a run on CIFAR-100 records about its end, beside what every run does.
END_FIELDS = ("final_train", "test_outputs")


def planned(grown: Run) -> Plan:
    """RB's groups of channels, all of them open before the first epoch, and the options that are not RB's."""
    blocks, amounts = (tuple(event[name] for event in grown["growth"]) for name in ("layer_index", "added_neurons"))
    dates = (0,) * len(blocks)
    return Plan(blocks, amounts, dates, {"open_epochs": ",".join(map(str, dates))})


def shared_problems(run: Run, others: Sequence[Run]) -> list[str]:
    """Runs that have the same training loss in the same epoch: a record under a wrong name. The finished runs share no
    loss.
    """
    ours = {(epoch["epoch"], epoch["train_loss"]) for epoch in run["epochs"]}
    return [f"training losses of index {other['config']['followup_index']}" for other in others
            if any((epoch["epoch"], epoch["train_loss"]) in ours for epoch in other["epochs"])]


def start_problems(run: Run, grown: Run) -> list[str]:
    """Another start than RB's: other tensors copied, or groups of channels that start with other weights."""
    copied, expected = (record["started_from_growing"] for record in (run, grown))
    problems = [] if copied == expected else ["other copied tensors than RB's"]
    ours, theirs = ([[event["channels_installed"][name] for name in OWN_WEIGHTS] for event in record["growth"]]
                    for record in (run, grown))
    if ours != theirs:
        problems.append("channels that start with other weights than RB's")
    return problems + opened_problems(run, "default")


def control_problems(run: Run, finished: cifar100_analysis.Runs, new: Sequence[Run], folder: Path,
                     labels: np.ndarray) -> list[str]:
    """Everything wrong with the record of a control run, against the finished runs and the other new ones."""
    seed = run["config"]["seed"]
    even, grown = finished["R"][seed], finished["RB"][seed]
    others = [*(other for arm in finished.values() for other in arm.values()), *new]
    plan = planned(grown)
    # The folder of the data set may be named otherwise: its files are identified by their digests.
    options = plan.options | {"cifar100_root": run["config"].get("cifar100_root")}
    return collected({
        "dataset": lambda: [] if run["dataset"] == stage.DATASET else ["not the published CIFAR-100"],
        "options": lambda: option_problems(run, grown, options),
        "widths": lambda: [] if run["hidden_widths"] == grown["hidden_widths"] else ["widths"],
        "openings": lambda: event_problems(stage.with_ten_outputs(run), plan),
        "epochs": lambda: epoch_problems(run, even),
        "other runs": lambda: shared_problems(run, others),
        "data order": lambda: stage.seed_problems(run, even, others),
        "start": lambda: start_problems(run, grown),
        "first test": lambda: stage.first_test_problems(run, others),
        "training": lambda: training_problems(run),
        "restarts": lambda: step_problems(run, {"growth": [{"epoch": epoch} for epoch in RESTARTS]}),
        "ablation": lambda: ablation_problems(run),
        "later channels": lambda: widening_problems(run, plan),
        "readings": lambda: reading_problems(run),
        "final numbers": lambda: stage.final_problems(run),
        "saved outputs": lambda: stage.output_problems(run, folder, labels),
    })


def repeat_problems(run: Run, original: Run) -> list[str]:
    """Differences between index 781 and the first epochs of the finished run."""
    if run["dataset"] != original["dataset"]:
        return ["not the published CIFAR-100"]
    root = {"cifar100_root": run["config"].get("cifar100_root")}
    return tiny.repeat_problems(*(without(record, *END_FIELDS) for record in (run, original)),
                                tiny.NEUTRAL_OPTIONS | root)


def finished_problems(finished: cifar100_analysis.Runs, folder: Path, labels: np.ndarray) -> list[str]:
    """Finished runs whose final numbers are implausible or not those of their saved outputs, by index."""
    found = {run["config"]["followup_index"]: collected({
        "final numbers": lambda run=run: stage.final_problems(run),
        "saved outputs": lambda run=run: stage.output_problems(run, folder, labels),
    }) for by_seed in finished.values() for run in by_seed.values()}
    return [f"finished run {index}: {'; '.join(problems)}" for index, problems in sorted(found.items()) if problems]


def run_problems(run: Run, log: str | None, finished: cifar100_analysis.Runs, new: Sequence[Run], folder: Path,
                 labels: np.ndarray) -> list[str]:
    """Everything wrong with a run. A record that cannot be read as planned is a problem of that run.

    ``finished`` holds the runs 689-728 by arm and seed, ``new`` the finished control runs, and ``folder`` their saved
    test outputs.
    """
    problems = ["no log"] if log is None else sorted(set(SUSPICIOUS.findall(log)))
    index = run["config"]["followup_index"]
    if run.get("status") != ("stopped" if index in analysis.REPEATS else "done"):
        return [*problems, f"status {run.get('status')}"]
    problems += collected({"environment": lambda: hardware_problems(run) + (
        [] if run["environment"].get("gromo_sha") else ["no commit in the record"])})
    if index in analysis.REPEATS:
        original = next(known for by_seed in finished.values() for known in by_seed.values()
                        if known["config"]["followup_index"] == analysis.REPEATS[index])
        return problems + collected({"repeat": lambda: repeat_problems(run, original)})
    if analysis.arm_of(run) is None:
        return [*problems, "not a run of the control"]
    others = [other for other in new if other["config"]["followup_index"] != index]
    return problems + collected({"record": lambda: control_problems(run, finished, others, folder, labels)})


def read_folders(runs: Path, logs: Path) -> tuple[list[dict[str, Any]], dict[int, list[str]]]:
    """The records of a folder in the order of their indices, and the logs of each index."""
    records = sorted((json.loads(path.read_text()) for path in runs.glob("*.json")),
                     key=lambda run: run["config"]["followup_index"])
    found: dict[int, list[str]] = {}
    for path in sorted(logs.rglob("bn-followup-*.err")):
        found.setdefault(int(path.stem.rsplit("_", 1)[-1]), []).append(path.read_text())
    return records, found


def folder_report(runs: Sequence[Run], logs: Mapping[int, Sequence[str]], expected: Sequence[int],
                  arm_of: Callable[[Run], str | None], problems_of: Callable[[Run, str | None], list[str]],
                  finished: Sequence[Run], damaged: Sequence[str]) -> int:
    """Print what is wrong with each run and with the folder, without a loss or an accuracy.

    ``problems_of`` checks a run against its log, ``finished`` holds the finished runs that the new ones are compared
    with, and ``damaged`` says what is wrong with them.

    Returns
    -------
    int
        0 if nothing is wrong, else 1
    """
    failures, hours = 0, 0.0
    for run in runs:
        index = run["config"]["followup_index"]
        found = logs.get(index, [])
        problems = [f"{len(found)} logs, of which only one can be this run's"] if len(found) > 1 else []
        problems += problems_of(run, "\n".join(found) if found else None)
        failures += bool(problems)
        hours += run.get("seconds", 0) / 3600
        shown = problems[:6] + ([f"and {len(problems) - 6} more"] if len(problems) > 6 else [])
        memory = max((epoch["peak_memory_gib"] or 0 for epoch in run["epochs"]), default=0)
        print(index, arm_of(run) or "GPU check", f"seed {run['config']['seed']}", run["environment"]["host"],
              "FAIL" if problems else "PASS", f"| {run.get('seconds', 0) / 60:.1f} min, {memory:.1f} GiB |",
              "; ".join(shown))
    indices = [run["config"]["followup_index"] for run in runs]
    wrong = [f"index {index}: {indices.count(index)} runs, expected {expected.count(index)}"
             for index in sorted({*indices, *expected}) if indices.count(index) != expected.count(index)]
    print("\n".join(wrong) if wrong else "the expected runs are all there")
    print(f"{len(runs)} runs, {failures} with problems, {hours:.1f} GPU-hours")
    print(f"commit, torch, driver, cuDNN: {versions(runs, VERSIONS)}")
    commits = versions(runs, VERSIONS[:1])
    if len(commits) > 1:
        print("the new runs do not share one commit")
    known = versions(finished, VERSIONS[1:])
    print("\n".join(damaged) if damaged else "the finished runs have the results of their saved outputs")
    changed = versions(runs, VERSIONS[1:]) != known
    if changed:
        print(f"stop and decide: the finished runs have other versions, {known}")
    return 1 if failures or wrong or damaged or changed or len(commits) > 1 else 0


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
    for name in ("runs", "logs", "finished", "cifar100"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--expect", type=index_list, required=True, help="the submitted follow-up indices")
    arguments = parser.parse_args(argv)
    runs, logs = read_folders(arguments.runs, arguments.logs)
    if not runs:
        print("no runs")
        return 2
    finished = group_runs(arguments.finished, cifar100_analysis.NEW)
    if cifar100_analysis.seeds_of(finished) != list(analysis.SEEDS):
        raise ValueError("the finished runs are those of seeds 0-9")
    labels = cifar100_analysis.label_file(arguments.cifar100)
    new = [run for run in runs if analysis.arm_of(run) is not None and run.get("status") == "done"]
    return folder_report(
        runs, logs, arguments.expect, analysis.arm_of,
        lambda run, log: run_problems(run, log, finished, new, arguments.runs, labels),
        [run for arm in finished.values() for run in arm.values()],
        finished_problems(finished, arguments.finished, labels))


if __name__ == "__main__":
    sys.exit(main())
