"""Health check of the runs on the cause of TINY's gain (follow-up indices 656-688). It prints no loss and no accuracy.

Usage::

    python cause_health.py RUNS LOGS FIXED_WIDTH_RUNS EARLY_WIDENING_RUNS TINY_WIDTH_RUNS --expect 656-688

The arguments are folders. It is used on every record before any readout is opened: on 686-688 alone, then on 656-665
alone, then on 656-685, with the records of all jobs in one folder, since the copies are compared with their sources.
The runs of one check must share one commit: submit 666-685 from the commit of 656-665. Seed ``10 + s`` is compared with
finished runs of seed ``s``, whose options it has: ``TG`` (623-632), ``E`` (508-517) and ``BW`` (609, seed 0 only).

A run that TINY grows (``TG2``, 656-665):

1. Its options are those of TG but for the seed and the logged scores.
2. It starts with as many channels as TG and the same copied tensors, but from another start and with other images, and
   it grew as ``tiny_widths_health`` asks of TG. No two of these runs saw the same images.
3. At every step it logged the scores with refreshed BatchNorm statistics, for the same numbers of channels. They follow
   from their singular values, and they are not the step's own.
4. It holds every epoch, at TG's learning rates, with finite numbers; Adam restarted after each of epochs 1-20; the new
   channels trained.

Its copy with random channels (``Q``, 666-675) has E's options but for what ``copy_options`` lists. Its openings are the
start and the growth steps of the healthy TG2 run of the seed, block by block, step by step. It has that run's test loss
before training, and saw its images in its order. The first channels have the default start of E's widths, the later
ones that of the final widths. Every opening changed the network, and starts from what the last one left. It passes
check 4.

``P2`` (676-685) has E's options but for the seed and its widths, the final ones of the TG2 run, whose images it saw in
its order. It never grew.

The GPU check: 686 and 687 hold the first nine epochs of TG and BW of seed 0, bit for bit, but for the logged scores of
686. 688 is a copy of TG of seed 0, checked as Q is over its nine epochs, but for the final ablation, which it lacks.

Every log is free of the signs of a broken GPU or solver. The remedies are those of ``tiny_widths_health.py``. If the
torch, driver or cuDNN version is not that of the finished runs, the check fails and the stage stops until that is
decided.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cause_analysis as analysis
import tiny_widths_analysis
import tiny_widths_health as tiny
import width_health
from branch_health import SUSPICIOUS, hardware_problems, index_list, not_finite, without
from early_blocks_health import step_problems, training_problems
from opening_health import (VERSIONS, Plan, collected, event_problems, installed_problems, reading_problems, versions)
from procedure_health import ablation_problems, option_problems
from width_health import epoch_problems, order_problems, width_problems

Run = Mapping[str, Any]

BLOCKS = tiny.BLOCKS
#: Training batches that refresh the BatchNorm statistics before the logged scores.
REFRESH_BATCHES = 50
#: Seeds of the finished runs: seed ``10 + s`` has the options of seed ``s``.
KNOWN_SEEDS = 10
#: What stands for a run whose Adam restarts after each of the planned epochs.
RESTARTED = {"growth": [{"epoch": epoch} for epoch in tiny.RESTARTS]}
#: Options of a copy that its source run also has.
SHARED_OPTIONS = ("start_widths", "target_widths", "restart_dates")
#: What stands for the final ablation of a run that stopped before it.
NO_ABLATION = {"reference": {"recalibrated_accuracy": 0.0}, "events": []}
#: Losses of a growth step that the analysis reads.
STEP_LOSSES = tuple(f"loss_{when}_{mode}" for when in ("before", "installed") for mode in ("train", "eval"))


# ---------------------------------------------------------------------------
# The network that TINY grows
# ---------------------------------------------------------------------------


def parsed(widths: str) -> list[int]:
    """The widths that an option holds."""
    return [int(width) for width in widths.split(",")]


def own_folders(run: Run) -> dict[str, Any]:
    """Where a run looked for its source: its own business. An array job gives the folder to all of its runs."""
    return {name: run["config"].get(name) for name in tiny.FILE_OPTIONS}


def refreshed_problems(event: Mapping[str, Any]) -> list[str]:
    """Logged scores that are missing, not of the step's own channels, or that do not fit their singular values."""
    found, own, problems = event.get("refreshed"), event["equal_cost"], []
    if found is None:
        return ["no refreshed scores"]
    neurons, whole, amounts = found["neurons"], found["score"], found["amounts"]
    if (found["rule"], amounts, found["batches"]) != (own["rule"], own["amounts"], REFRESH_BATCHES):
        problems.append("refreshed scores of other channels, or after another refresh")
    best = {"neurons": neurons.index(max(neurons)), "score": whole.index(max(whole))}
    if (found["choices"], found["index"]) != (best, best["neurons"]):
        problems.append("the block that the refreshed scores choose")
    summed = [sum(value**2 for value in values[:amount])
              for values, amount in zip(found["singular_values"], amounts, strict=True)]
    if not all(math.isclose(score, other, rel_tol=tiny.SPECTRUM_ROUNDING) for score, other in zip(neurons, summed)):
        problems.append("refreshed scores that do not follow from the singular values")
    if neurons == own["neurons"] or found["loss_before_eval"] == event["loss_before_eval"]:
        problems.append("refreshed scores that are the step's own")
    if any(True for _path in not_finite(without(found, "peak_memory_gib"))):
        problems.append("a refreshed score that is not finite")
    return problems


def logged_problems(run: Run) -> list[str]:
    """What is wrong with the logged scores of every growth step, and with the losses that they are compared with."""
    problems = []
    for number, event in enumerate(run["growth"], 1):
        found = refreshed_problems(event)
        if any(True for _path in not_finite([event[name] for name in STEP_LOSSES])):
            found.append("a loss that is not finite")
        problems += [f"step {number}: {problem}" for problem in found]
    return problems


def start_problems(run: Run, known: Run) -> list[str]:
    """Another thin start than that of the known TG run, but for its random weights."""
    problems = [] if run["started_from_growing"] == known["started_from_growing"] else ["other copied tensors"]
    if run["initial_parameters"] != known["initial_parameters"]:
        problems.append("parameters at the start")
    if run["initial_test"] == known["initial_test"]:
        problems.append("the start of another seed")
    return problems


def grown_problems(run: Run, known: Run) -> list[str]:
    """Everything wrong with the record of a TG2 run, against the TG run whose options it has."""
    start, target = (parsed(known["config"][name]) for name in ("start_widths", "target_widths"))
    options = own_folders(run) | {
        "seed": run["config"]["seed"], "refreshed_scores": REFRESH_BATCHES, "split_statistics": None}
    if run["config"].get("split_statistics") == tiny.SPLIT_STATISTICS:
        options["split_statistics"] = tiny.SPLIT_STATISTICS
    return collected({
        "options": lambda: option_problems(run, known, options),
        "start": lambda: start_problems(run, known),
        "growth": lambda: tiny.growth_problems(run, start, target),
        "refreshed scores": lambda: logged_problems(run),
        "epochs": lambda: epoch_problems(run, known),
        "data order": lambda: order_problems(run, []) + (
            ["the images of another seed"] if run["data_order"] == known["data_order"] else []),
        "restarts": lambda: step_problems(run, RESTARTED),
        "new channels": lambda: training_problems(run),
        "ablation": lambda: ablation_problems(run),
    })


# ---------------------------------------------------------------------------
# Its copy with random channels, and its final widths
# ---------------------------------------------------------------------------


def copy_plan(source: Run) -> Plan:
    """The openings of a copy: the start of the source run, then its growth steps."""
    start = parsed(source["config"]["start_widths"])
    events = [*((block, width, 0) for block, width in enumerate(start)),
              *((event["layer_index"], event["added_neurons"], event["epoch"]) for event in source["growth"])]
    blocks, amounts, dates = zip(*events, strict=True)
    openings = {name: ",".join(map(str, numbers)) for name, numbers in (
        ("open_layers", blocks), ("open_amounts", amounts), ("open_epochs", dates))}
    return Plan(blocks, amounts, dates, openings)


def copy_options(run: Run, source: Run, plan: Plan) -> dict[str, Any]:
    """The options of a copy that are not E's."""
    return tiny.NEUTRAL_OPTIONS | dict(plan.options) | {
        "seed": source["config"]["seed"], "hidden_widths": tiny.as_text(source["final_widths"]),
        "widths_from_index": source["config"]["followup_index"], "openings_from_source": True, "open_start": "default",
        **{name: source["config"][name] for name in SHARED_OPTIONS}, **own_folders(run)}


def copied_start_problems(run: Run, source: Run) -> list[str]:
    """Another function before training than the source run's, or other copied tensors."""
    problems = [] if run["started_from_growing"] == source["started_from_growing"] else ["other copied tensors"]
    if not abs(run["initial_test"]["loss"] - source["initial_test"]["loss"]) <= tiny.START_TOLERANCE:
        problems.append("another test loss before training than the source run's")
    return problems


def channel_problems(run: Run, source: Run) -> list[str]:
    """Channels that open with other weights than the default ones of the network that they come from."""
    first, final = parsed(source["config"]["target_widths"]), source["final_widths"]
    found = {problem for number, event in enumerate(run["growth"]) for problem in installed_problems(
        event, (first if number < BLOCKS else final)[event["layer_index"]], "default")}
    return sorted(found)


def chain_problems(run: Run) -> list[str]:
    """Openings after an epoch that changed nothing, or that do not start from what came before them."""
    problems, ends = set(), {epoch["epoch"]: [epoch["test_loss"], epoch["test_accuracy"]] for epoch in run["epochs"]}
    for event in run["growth"]:
        if event["epoch"] == 0:
            continue
        before, after = ([event[f"test_{name}_{when}"] for name in ("loss", "accuracy")]
                         for when in ("before", "after"))
        if before != ends[event["epoch"]]:
            problems.add("an opening does not start from what came before it")
        if after[0] == before[0]:
            problems.add("an opening changed nothing")
        if any(True for _path in not_finite([before, after])):
            problems.add("an opening holds a value that is not finite")
        ends[event["epoch"]] = after
    return sorted(problems)


def copied_problems(run: Run, fixed: Run, source: Run) -> list[str]:
    """Everything wrong with a copy of ``source`` with random channels, against E's run ``fixed``.

    A run that stopped is checked over the epochs that it has.
    """
    options, plan = {}, copy_plan(source)
    if run["status"] == "stopped":
        options, epochs = {"stop_after_epoch": tiny.REPEATED_EPOCHS}, tiny.REPEATED_EPOCHS
        if run["stopped_after_epoch"] != epochs:
            return [f"stopped after epoch {run['stopped_after_epoch']}"]
        whole = {"epochs": epochs}
        fixed = {**fixed, "epochs": fixed["epochs"][:epochs]}
        source = {**source, "data_order": source["data_order"][:epochs]}
        shown = {**run, "config": {**run["config"], **whole}}
    else:
        shown = run
    checks = {
        "options": lambda: option_problems(run, fixed, copy_options(run, source, plan) | options),
        "source": lambda: tiny.source_problems(run, source),
        "widths": lambda: [] if run["hidden_widths"] == source["final_widths"] else ["other widths than the source's"],
        "openings": lambda: event_problems(run, plan),
        "start": lambda: copied_start_problems(run, source),
        "opened channels": lambda: channel_problems(run, source),
        "effect of the openings": lambda: chain_problems(run),
        "epochs": lambda: epoch_problems(shown, fixed),
        "data order": lambda: order_problems(shown, [source]),
        "restarts": lambda: step_problems(run, RESTARTED),
        "training": lambda: training_problems(run),
        # A run that stopped has channel states, but no ablation.
        "readings": lambda: reading_problems({**run, "final_ablation": NO_ABLATION} if options else run),
    }
    if not options:
        checks["ablation"] = lambda: ablation_problems(run)
    return collected(checks)


def fixed_problems(run: Run, fixed: Run, source: Run) -> list[str]:
    """Everything wrong with a P2 run, whose widths are the final ones of ``source``, against E's run ``fixed``."""
    options = tiny.NEUTRAL_OPTIONS | {
        "seed": source["config"]["seed"], "hidden_widths": tiny.as_text(source["final_widths"]),
        "widths_from_index": source["config"]["followup_index"], **own_folders(run)}
    return collected({
        "options": lambda: option_problems(run, fixed, options),
        "widths": lambda: width_problems(run, source["final_widths"]),
        "source": lambda: tiny.source_problems(run, source),
        "epochs": lambda: epoch_problems(run, fixed),
        "data order": lambda: order_problems(run, [source]),
        "ablation": lambda: width_health.ablation_problems(run),
    })


def repeat_problems(run: Run, original: Run) -> list[str]:
    """Differences between a run of the GPU check and the first epochs of the finished run, but for logged scores."""
    if "equal_cost" not in original["growth"][0]:
        return tiny.repeat_problems(run, original, tiny.NEUTRAL_OPTIONS | own_folders(run) | {"replicate_tag": 2})
    plain = {**run, "growth": [without(event, "refreshed") for event in run["growth"]]}
    options = own_folders(run) | {"refreshed_scores": REFRESH_BATCHES}
    return tiny.repeat_problems(plain, original, options) + logged_problems(run)


# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------


def run_problems(run: Run, log: str | None, finished: analysis.Runs, new: Mapping[int, Run]) -> list[str]:
    """Everything wrong with a run. A record that cannot be read as planned is a problem of that run.

    ``finished`` holds TG, E and BW by arm and seed, and ``new`` the finished TG2 runs by seed.
    """
    problems = ["no log"] if log is None else sorted(set(SUSPICIOUS.findall(log)))
    index, seed, arm = run["config"]["followup_index"], run["config"]["seed"], analysis.arm_of(run)
    if run.get("status") != ("stopped" if index in (*analysis.REPEATS, analysis.COPY_CHECK[0]) else "done"):
        return [*problems, f"status {run.get('status')}"]
    problems += collected({"environment": lambda: hardware_problems(run) + (
        [] if run["environment"].get("gromo_sha") else ["no commit in the record"])})
    if index in analysis.REPEATS:
        known = {run["config"]["followup_index"]: run for run in (finished["TG"][0], finished["BW"][0])}
        return problems + collected({"repeat": lambda: repeat_problems(run, known[analysis.REPEATS[index]])})
    if index == analysis.COPY_CHECK[0]:
        return problems + copied_problems(run, finished["E"][0], finished["TG"][0])
    if arm is None:
        return [*problems, "not a run of this stage"]
    grown, fixed = finished["TG"][seed - KNOWN_SEEDS], finished["E"][seed - KNOWN_SEEDS]
    if arm == "TG2":
        return problems + grown_problems(run, grown)
    source = new.get(seed)
    if source is None:
        return [*problems, "no finished TG2 run of the seed to compare with"]
    if grown_problems(source, grown):
        problems.append("the TG2 run that it copies is not healthy")
    return problems + (copied_problems if arm == "Q" else fixed_problems)(run, fixed, source)


def shared_images(new: Mapping[int, Run]) -> list[str]:
    """Pairs of TG2 runs, by seed, that saw the same images in the same order."""
    return [f"seeds {one} and {other} saw the same images" for one, other in itertools.combinations(sorted(new), 2)
            if new[one]["data_order"] == new[other]["data_order"]]


def finished_runs(fixed: Path, widening: Path, tiny_widths: Path) -> dict[str, dict[int, Run]]:
    """The finished runs that the new ones are compared with, by arm and seed.

    Raises
    ------
    ValueError
        if a TG run is missing or did not finish
    """
    groups = (tiny_widths_analysis.Group(tiny_widths_analysis.NEW[0].first_index, "TG", range(KNOWN_SEEDS)),)
    grown = tiny_widths_analysis.group_runs(tiny_widths, groups)
    if sorted(grown["TG"]) != list(range(KNOWN_SEEDS)):
        raise ValueError(f"TG: seeds {sorted(grown['TG'])}")
    return tiny_widths_analysis.finished_runs(fixed_widths=fixed, early_widening=widening) | grown


def main(argv: Sequence[str] | None = None) -> int:
    """Check a folder of runs against their logs and the finished runs.

    Returns
    -------
    int
        0 if exactly the expected runs are there, healthy, and made with one commit and with the versions of the
        finished runs, 1 if not, 2 if there is nothing to check
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ("runs", "logs", "fixed", "widening", "tiny_widths"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--expect", type=index_list, required=True, help="the submitted follow-up indices")
    parser.add_argument("--show-widths", action="store_true", help="also print the final widths of the TG2 runs")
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
    new = {run["config"]["seed"]: run for run in runs if analysis.arm_of(run) == "TG2" and run.get("status") == "done"}
    failures, hours = 0, 0.0
    for run in runs:
        index = run["config"]["followup_index"]
        found = logs.get(index, [])
        problems = [f"{len(found)} logs, of which only one can be this run's"] if len(found) > 1 else []
        problems += run_problems(run, "\n".join(found) if found else None, finished, new)
        failures += bool(problems)
        hours += run.get("seconds", 0) / 3600
        print(index, analysis.arm_of(run) or "GPU check", f"seed {run['config']['seed']}", run["environment"]["host"],
              "FAIL" if problems else "PASS", f"| {run.get('seconds', 0) / 60:.1f} min, {peak_memory(run)} |",
              *(["statistics in smaller batches;"] if run["config"].get("split_statistics") else []),
              "; ".join(problems[:6] + ([f"and {len(problems) - 6} more"] if len(problems) > 6 else [])))
        if arguments.show_widths and analysis.arm_of(run) == "TG2":
            print("  final widths", run.get("final_widths"), "| blocks of the steps",
                  "".join(str(event["layer_index"]) for event in run["growth"]))
    indices = [run["config"]["followup_index"] for run in runs]
    wrong = [f"index {index}: {indices.count(index)} runs, expected {arguments.expect.count(index)}"
             for index in sorted({*indices, *arguments.expect})
             if indices.count(index) != arguments.expect.count(index)]
    print("\n".join(wrong) if wrong else "the expected runs are all there")
    shared = shared_images(new)
    print("\n".join(shared), end="\n" if shared else "")
    print(f"{len(runs)} runs, {failures} with problems, {hours:.1f} GPU-hours")
    print(f"commit, torch, driver, cuDNN: {versions(runs, VERSIONS)}")
    commits = versions(runs, VERSIONS[:1])
    if len(commits) > 1:
        print("the new runs do not share one commit")
    known = versions([run for arm in finished.values() for run in arm.values()], VERSIONS[1:])
    changed = versions(runs, VERSIONS[1:]) != known
    if changed:
        print(f"stop and decide: the finished runs have other versions, {known}")
    return 1 if failures or wrong or shared or changed or len(commits) > 1 else 0


def peak_memory(run: Run) -> str:
    """The most memory that an epoch or a growth step needed, and that the logged scores needed.

    A scored copy that stays in memory would raise the first number above that of the finished TG runs, 3.1 GiB.
    """
    steps = [event for event in run["growth"] if event.get("peak_memory_gib")]
    logged = [event["refreshed"] for event in run["growth"] if event.get("refreshed")]
    most, scores = (max((record.get("peak_memory_gib") or 0 for record in records), default=0)
                    for records in ([*run["epochs"], *steps], logged))
    return f"{most:.1f} GiB" + (f" (logged scores {scores:.1f})" if logged else "")


if __name__ == "__main__":
    sys.exit(main())
