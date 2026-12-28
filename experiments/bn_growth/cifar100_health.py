"""Health check of the CIFAR-100 runs (follow-up indices 689-770). It prints no loss and no accuracy.

Usage::

    python cifar100_health.py RUNS LOGS FIXED_WIDTH_RUNS EARLY_WIDENING_RUNS TINY_WIDTH_RUNS CIFAR100 --expect 689-730

The arguments are folders; ``CIFAR100`` holds ``cifar-100-python``. It is used on every record before any readout is
opened, and the last time on exactly the folder that ``cifar100_analysis.py`` reads (``--expect 689-730``, or
``689-770`` with the added seeds), because commits and starts are compared within a folder.

Every run is compared with the finished CIFAR-10 run of its arm and widths (``E`` 508-517, ``BW`` 609-618, ``R``
643-652; ``RB`` with R's) and with the other new runs of its seed. Seeds 10-19 have the widths of seeds 0-9.

1. Its options are those of the CIFAR-10 run, but for the dataset, the seed, and the openings and restarts of ``RB``,
   which ``planned`` derives from the finished runs, without the harness's own list.
2. It read the published files of CIFAR-100, and it has the widths and the exact number of parameters of a network with
   100 outputs.
3. Its channels opened when, where and in the numbers planned, or it has all of them from the start and never grew.
4. It holds every epoch, at the CIFAR-10 run's learning rates, with finite numbers, and it learned: its training loss
   fell, and its accuracies at the end (test, recalibrated, plain training images) are above ``LEARNED``, far above
   the 1% of chance and far below what is expected. A repeat would not help, so such a run calls for a decision.
5. It drew its training images in the order of the other runs of its seed, and no other seed did (``data_order``, the
   state of the random generator before every epoch, which does not identify the images themselves). Both datasets have
   as many images, so for seeds 0-9 it is also the order of the CIFAR-10 run.
6. A grown run copied the tensors that the finished BW runs copied. Its channels open with BatchNorm gain 1 and bias 0,
   and outgoing weights of PyTorch's default size; the later ones have the median that they had while they were closed.
   In the first block of each stage, ``BW`` starts them like the CIFAR-10 run of its seed, bit for bit (seeds 0-9);
   the second blocks are drawn after the last layer, whose size depends on the dataset. No other new run has the same
   loss and accuracy before training.
7. An opening after an epoch changes the test loss, and the median size of its outgoing weights changes in the next
   epoch. Adam restarted after each of epochs 1-20, also those after which nothing opens.
8. The final ablation leaves the network as it was, and everything ``cifar100_analysis.py`` reads is there. The saved
   test outputs give the recorded loss and accuracy, with labels read without the harness.
9. It has one log, without a sign of a broken GPU, and it did not run on margpu020. If a run is repeated, move the
   record, the outputs and the log of the discarded attempt away.

Indices 729 and 730 must repeat the first nine epochs of the CIFAR-10 runs 508 and 609, bit for bit.

If the torch, driver or cuDNN version is not that of the finished runs, the check fails and the stage stops until that
is decided. The records do not hold the weights, so a wrong start that no other run has would pass in E and R. In RB,
in BW with seeds 10-19 and in the second blocks of BW it would pass if the channels have the right size.
``checks/cifar100_compare.py`` compares every tensor, on the CPU.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

import cifar100_analysis as analysis
import tiny_widths_analysis
import tiny_widths_health as tiny
import width_health
from branch_health import SUSPICIOUS, hardware_problems, index_list, not_finite
from early_blocks_health import OWN_WEIGHTS, step_problems, training_problems, widening_problems
from early_widening_health import RESTARTS, kept_problems
from opening_health import (VERSIONS, Plan, collected, event_problems, opened_problems, opening_problems,
                            reading_problems, versions)
from procedure_health import ablation_problems, option_problems, spread_amounts
from width_health import epoch_problems, order_problems, width_problems

Run = Mapping[str, Any]

BLOCKS = 8
#: Blocks whose weights are drawn before the last layer's: the first one of each stage.
FIRST_BLOCKS = range(4)
#: Arms that start thin and grow.
GROWN = ("BW", "RB")
#: What the harness must have read.
DATASET = {"name": "CIFAR-100", "classes": 100,
           "md5": {"train": "16019d7e3df5f24257cddd939b257f8d", "test": analysis.TEST_MD5}}
#: Parameters that 90 more outputs add: 512 weights and a bias each.
MORE_PARAMETERS = 90 * 513
OUTPUT_SHAPE = (10_000, 100)
TRAINING_IMAGES = 50_000
#: Accuracy that every run must exceed at the end. About 0.7 is expected on the test images; chance is 0.01.
LEARNED = 0.2
#: What only a run that grows, or that restarts Adam, records, and what it records in every epoch.
GROWN_FIELDS, GROWN_EPOCH_FIELD = ("open_channels", "started_from_growing"), "optimizer_steps"
#: Largest relative gap between the recorded test loss and that of the saved outputs, computed in double precision.
LOSS_TOLERANCE = 1e-5
#: Options of the repeats that the finished runs have not.
REPEAT_OPTIONS = tiny.NEUTRAL_OPTIONS | {"replicate_tag": 3}


# ---------------------------------------------------------------------------
# What the plan asks for
# ---------------------------------------------------------------------------


def planned(first: Sequence[int], widths: Sequence[int]) -> Plan:
    """The openings of a grown arm, and the options that are not those of its network from the start.

    The ``first`` channels of every block are open before the first epoch, and block ``b`` (from 0) opens all that it
    lacks after epoch ``b + 1``.
    """
    later = [block for block in range(BLOCKS) if widths[block] > first[block]]
    blocks = (*range(BLOCKS), *later)
    amounts = (*first, *(widths[block] - first[block] for block in later))
    dates = (*[0] * BLOCKS, *(block + 1 for block in later))
    return Plan(blocks, amounts, dates, {
        "open_layers": ",".join(map(str, blocks)), "open_amounts": ",".join(map(str, amounts)), "open_dates": None,
        "open_epochs": ",".join(map(str, dates)), "open_start": "default", "start_from_growing": True,
        "restart_dates": f"{RESTARTS[0]},{RESTARTS[-1]}",
    })


def with_ten_outputs(run: Run) -> dict[str, Any]:
    """The record with the parameters that the network would have with 10 outputs, which the earlier checks count."""
    counts = {name: run[name] - MORE_PARAMETERS for name in ("initial_parameters", "final_parameters")}
    epochs = [{**epoch, "parameters": epoch["parameters"] - MORE_PARAMETERS} for epoch in run["epochs"]]
    return {**run, **counts, "epochs": epochs}


# ---------------------------------------------------------------------------
# Runs on CIFAR-100
# ---------------------------------------------------------------------------


def seed_problems(run: Run, known: Run, others: Sequence[Run]) -> list[str]:
    """Other training images than the runs of the same seed, or those of another seed."""
    seed = run["config"]["seed"]
    same = [other for other in (known, *others) if other["config"]["seed"] == seed]
    problems = order_problems(run, same)
    problems += [f"data order: that of seed {other['config']['seed']}" for other in (known, *others)
                 if other["config"]["seed"] != seed and other["data_order"] == run["data_order"]]
    return problems


def first_test_problems(run: Run, others: Sequence[Run]) -> list[str]:
    """No test before training, or the one of another new run: every arm and seed starts from its own weights.

    Two right runs may agree by chance in loss and accuracy (below 1% for all 80 runs). Before a run is repeated because
    of this problem alone, compare the sizes of the two runs' weights.
    """
    first = run.get("initial_test")
    if not first or any(True for _path in not_finite([first["loss"], first["accuracy"]])):
        return ["no test before training"]
    return [f"the first test of index {other['config']['followup_index']}" for other in others
            if other.get("initial_test") == first]


def fixed_problems(run: Run) -> list[str]:
    """Traces of closed channels, of a copied start or of restarts in a run that has every channel from the start."""
    found = [name for name in GROWN_FIELDS if name in run]
    found += [GROWN_EPOCH_FIELD] if any(GROWN_EPOCH_FIELD in epoch for epoch in run["epochs"]) else []
    return [f"a run from the start that records {', '.join(found)}"] if found else []


def start_problems(run: Run, widened: Run) -> list[str]:
    """Another start than planned. ``widened`` is the finished BW run on CIFAR-10 with the widths of the seed."""
    problems = [] if run["started_from_growing"] == widened["started_from_growing"] else [
        "other copied tensors than the finished runs'"]
    problems += opened_problems(run, "default") + kept_problems(run)
    if analysis.arm_of(run) == "BW" and run["config"]["seed"] == widened["config"]["seed"]:
        ours, theirs = ([[event["channels_installed"][name] for name in OWN_WEIGHTS] for event in record["growth"]
                         if event["layer_index"] in FIRST_BLOCKS] for record in (run, widened))
        if ours != theirs:
            problems.append("hidden channels that start with other weights than on CIFAR-10")
    return problems


def output_problems(run: Run, folder: Path, labels: np.ndarray) -> list[str]:
    """Saved test outputs that are missing, or that do not give the recorded loss and accuracy."""
    path = folder / run["test_outputs"]
    if path.name != run["test_outputs"] or not path.is_file():
        return ["no saved test outputs"]
    try:
        outputs = np.load(path, allow_pickle=False)
    except Exception as error:  # noqa: BLE001 - numpy raises errors of many kinds for a damaged file
        return [f"saved test outputs that cannot be read ({type(error).__name__})"]
    if outputs.shape != OUTPUT_SHAPE or outputs.dtype != np.float32 or not np.isfinite(outputs).all():
        return [f"saved test outputs {outputs.shape}, {outputs.dtype}, or not finite"]
    problems = []
    if (outputs.argmax(axis=1) == labels).sum() / len(labels) != run["final_test"]["accuracy"]:
        problems.append("the saved test outputs do not give the recorded accuracy")
    if not math.isclose(analysis.output_losses(outputs, labels).mean(), run["final_test"]["loss"],
                        rel_tol=LOSS_TOLERANCE):
        problems.append("the saved test outputs do not give the recorded loss")
    return problems


def final_problems(run: Run) -> list[str]:
    """Final numbers that are missing, impossible or near chance, without naming one, or of too few training images."""
    train = run["final_train"]
    accuracies = {"test images": run["final_test"]["accuracy"], "plain training images": train["accuracy"],
                  "test images, recalibrated": run["final_ablation"]["reference"]["recalibrated_accuracy"]}
    seconds = [run["seconds"], *(epoch["seconds"] for epoch in run["epochs"])]
    if any(True for _path in not_finite([train["loss"], *seconds, *accuracies.values()])):
        return ["a final number that is missing or not finite"]
    problems = [] if train["images"] == TRAINING_IMAGES else ["not every plain training image"]
    if train["loss"] <= 0 or min(seconds) <= 0 or max(accuracies.values()) > 1:
        problems.append("impossible final numbers")
    return problems + [f"did not learn ({name}): stop and decide" for name, accuracy in accuracies.items()
                       if accuracy <= LEARNED]


def arm_problems(run: Run, arm: str, finished: analysis.Runs, others: Sequence[Run], folder: Path,
                 labels: np.ndarray) -> list[str]:
    """Everything wrong with the record of an arm, against the finished CIFAR-10 runs and the other new runs."""
    seed = run["config"]["seed"] % len(analysis.KNOWN_SEEDS)
    known, widened = finished["R" if arm == "RB" else arm][seed], finished["BW"][seed]
    widths = known["hidden_widths"]
    first = spread_amounts(finished["E"][seed]["hidden_widths"])[:BLOCKS]
    options = tiny.NEUTRAL_OPTIONS | {
        "cifar100": True, "cifar100_root": run["config"].get("cifar100_root"), "seed": run["config"]["seed"]}
    checks = {
        "dataset": lambda: [] if run["dataset"] == DATASET else ["not the published CIFAR-100"],
        "epochs": lambda: epoch_problems(run, known),
        "data order": lambda: seed_problems(run, known, others),
        "first test": lambda: first_test_problems(run, others),
        "final numbers": lambda: final_problems(run),
        "saved outputs": lambda: output_problems(run, folder, labels),
    }
    if arm not in GROWN:
        return collected(checks | {
            "options": lambda: option_problems(run, known, options),
            "widths": lambda: width_problems(with_ten_outputs(run), widths),
            "ablation": lambda: width_health.ablation_problems(run),
            "start": lambda: fixed_problems(run),
        })
    plan = planned(first, widths)
    after_an_epoch = {**run, "growth": [event for event in run["growth"] or () if event["epoch"] != 0]}
    return collected(checks | {
        "options": lambda: option_problems(run, known, options | plan.options),
        "widths": lambda: [] if run["hidden_widths"] == widths else ["widths"],
        "openings": lambda: event_problems(with_ten_outputs(run), plan),
        "start": lambda: start_problems(run, widened),
        "effect of the openings": lambda: opening_problems(after_an_epoch, "default"),
        "training": lambda: training_problems(run),
        "restarts": lambda: step_problems(run, {"growth": [{"epoch": epoch} for epoch in RESTARTS]}),
        "ablation": lambda: ablation_problems(run),
        "later channels": lambda: widening_problems(run, plan),
        "readings": lambda: reading_problems(run),
    })


# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------


def run_problems(run: Run, log: str | None, finished: analysis.Runs, new: Sequence[Run], folder: Path,
                 labels: np.ndarray) -> list[str]:
    """Everything wrong with a run. A record that cannot be read as planned is a problem of that run.

    ``finished`` holds E, BW and R on CIFAR-10 by arm and seed, ``new`` the finished new runs, and ``folder`` the saved
    test outputs.
    """
    problems = ["no log"] if log is None else sorted(set(SUSPICIOUS.findall(log)))
    index, arm = run["config"]["followup_index"], analysis.arm_of(run)
    if run.get("status") != ("stopped" if index in analysis.REPEATS else "done"):
        return [*problems, f"status {run.get('status')}"]
    problems += collected({"environment": lambda: hardware_problems(run) + (
        [] if run["environment"].get("gromo_sha") else ["no commit in the record"])})
    if index in analysis.REPEATS:
        original = finished["E" if index == min(analysis.REPEATS) else "BW"][0]
        return problems + collected({"repeat": lambda: tiny.repeat_problems(run, original, REPEAT_OPTIONS)})
    if arm is None:
        return [*problems, "not a run of this stage"]
    others = [other for other in new if other["config"]["followup_index"] != index]
    return problems + collected({"record": lambda: arm_problems(run, arm, finished, others, folder, labels)})


def finished_runs(fixed: Path, widening: Path, tiny_widths: Path) -> dict[str, dict[int, Run]]:
    """The finished CIFAR-10 runs of E, BW and R, by arm and seed.

    Raises
    ------
    ValueError
        if one is missing or did not finish
    """
    groups = tuple(group for group in tiny_widths_analysis.NEW if group.arm == "R")
    even = tiny_widths_analysis.group_runs(tiny_widths, groups)
    if sorted(even["R"]) != list(analysis.KNOWN_SEEDS):
        raise ValueError(f"R: seeds {sorted(even['R'])}")
    return tiny_widths_analysis.finished_runs(fixed_widths=fixed, early_widening=widening) | even


def main(argv: Sequence[str] | None = None) -> int:
    """Check a folder of runs against their logs and the finished runs.

    Returns
    -------
    int
        0 if exactly the expected runs are there, healthy, and made with one commit and with the versions of the
        finished runs, 1 if not, 2 if there is nothing to check
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ("runs", "logs", "fixed", "widening", "tiny_widths", "cifar100"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--expect", type=index_list, required=True, help="the submitted follow-up indices")
    arguments = parser.parse_args(argv)
    runs = sorted((json.loads(path.read_text()) for path in arguments.runs.glob("*.json")),
                  key=lambda run: run["config"]["followup_index"])
    if not runs:
        print("no runs")
        return 2
    logs: dict[int, list[str]] = {}
    for path in sorted(arguments.logs.rglob("bn-followup-*.err")):
        logs.setdefault(int(path.stem.rsplit("_", 1)[-1]), []).append(path.read_text())
    finished = finished_runs(arguments.fixed, arguments.widening, arguments.tiny_widths)
    labels = analysis.label_file(arguments.cifar100)
    new = [run for run in runs if analysis.arm_of(run) is not None and run.get("status") == "done"]
    failures, hours = 0, 0.0
    for run in runs:
        index = run["config"]["followup_index"]
        found = logs.get(index, [])
        problems = [f"{len(found)} logs, of which only one can be this run's"] if len(found) > 1 else []
        problems += run_problems(run, "\n".join(found) if found else None, finished, new, arguments.runs, labels)
        failures += bool(problems)
        hours += run.get("seconds", 0) / 3600
        shown = problems[:6] + ([f"and {len(problems) - 6} more"] if len(problems) > 6 else [])
        memory = max((epoch["peak_memory_gib"] or 0 for epoch in run["epochs"]), default=0)
        print(index, analysis.arm_of(run) or "GPU check", f"seed {run['config']['seed']}", run["environment"]["host"],
              "FAIL" if problems else "PASS", f"| {run.get('seconds', 0) / 60:.1f} min, {memory:.1f} GiB |",
              "; ".join(shown))
    indices = [run["config"]["followup_index"] for run in runs]
    wrong = [f"index {index}: {indices.count(index)} runs, expected {arguments.expect.count(index)}"
             for index in sorted({*indices, *arguments.expect})
             if indices.count(index) != arguments.expect.count(index)]
    print("\n".join(wrong) if wrong else "the expected runs are all there")
    print(f"{len(runs)} runs, {failures} with problems, {hours:.1f} GPU-hours")
    print(f"commit, torch, driver, cuDNN: {versions(runs, VERSIONS)}")
    commits = versions(runs, VERSIONS[:1])
    if len(commits) > 1:
        print("the new runs do not share one commit")
    known = versions([run for arm in finished.values() for run in arm.values()], VERSIONS[1:])
    changed = versions(runs, VERSIONS[1:]) != known
    if changed:
        print(f"stop and decide: the finished runs have other versions, {known}")
    return 1 if failures or wrong or changed or len(commits) > 1 else 0


if __name__ == "__main__":
    sys.exit(main())
