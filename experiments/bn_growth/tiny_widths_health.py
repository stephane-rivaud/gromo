"""Health check of the runs with TINY's widths (follow-up indices 623-655). It prints no loss and no accuracy.

Usage::

    python tiny_widths_health.py RUNS LOGS FIXED_WIDTH_RUNS EARLY_WIDENING_RUNS PROCEDURE_RUNS --expect 623-655

The arguments are folders. It is used on every record before any readout is opened. Every run is compared with finished
runs of its seed: ``E`` (508-517), and ``BW`` (609-618), whose first channels are the start of ``TG``.

A run that TINY grows (``TG``, 623-632):

1. Its options are those of TINY's early run 537, but for the seed and what ``grown_options`` lists.
2. It starts with BW's first channels: their numbers, the copied tensors, and BW's test loss before training.
3. It grew four times after each of epochs 3-8. At every step each block's number of channels is what the step's
   parameters buy (``step_amounts``, computed here without the harness), the block that grew has the best score of its
   new channels, the scores follow from the recorded singular values, every channel asked for was installed, and the
   installed loss is the one that the line search found.
4. Its widths account for its parameters after every step and at the end, less than one channel below E's.
5. It holds every epoch, at E's learning rates, on E's training images in E's order, with finite numbers; Adam
   restarted after each of epochs 1-20; the new channels trained.

A fixed-width run (``P``, 633-642, and ``R``, 643-652) has E's options but for its widths, which are the final ones of
the healthy TG run of its seed, or the even split (``even_split``, computed here). It never grew, and passes check 5
but for the restarts, which it has not.

A repeat (653-655) holds the first nine epochs, the growth events and the openings of a finished run, bit for bit.
Times, what is measured at the end, and what TINY's ninth event logs in the tenth epoch are not compared.

Every log is free of the signs of a broken GPU or solver. A run that fails is repeated with the same options on another
node, and a run of 623-632 that had too little memory with ``--split-statistics 64``, which no other run may have: move
its record and the log of the discarded attempt away. If the torch, driver or cuDNN version is not that of
the finished runs, the check fails and the stage stops until that is decided.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import tiny_widths_analysis as analysis
import width_analysis
import width_health
from branch_health import (GAP_TOLERANCE, SUSPICIOUS, VOLATILE, differences, hardware_problems, index_list, not_finite,
                           summary, without)
from early_blocks_health import step_problems, training_problems
from opening_health import VERSIONS, collected, versions
from procedure_health import ablation_problems, option_problems
from width_health import epoch_problems, order_problems, width_problems

Run = Mapping[str, Any]

BLOCKS = analysis.BLOCKS
#: Parameters of one hidden channel of each block.
CHANNEL_PARAMETERS = tuple(
    width_analysis.parameters([int(block == other) for other in range(BLOCKS)]) - width_analysis.EMPTY_PARAMETERS
    for block in range(BLOCKS))
#: Epochs after which TG grows, its growth steps after each of them, and the epochs after which Adam restarts.
DATES, STEPS_PER_DATE, RESTARTS = range(3, 9), 4, range(1, 21)
STEPS = len(DATES) * STEPS_PER_DATE
#: Steps that the even split gives to every block.
EVEN_STEPS = STEPS // BLOCKS
#: Largest difference between the test losses of TG and BW before training: the same function, computed in other sizes.
START_TOLERANCE = 1e-5
#: Relative rounding of a score that is summed again, and of one from singular values with five digits.
SCORE_ROUNDING, SPECTRUM_ROUNDING = 1e-5, 1e-3
#: Epochs of the repeats.
REPEATED_EPOCHS = 9
#: What a run records about its end, or about itself, and a shorter run cannot repeat.
END_FIELDS = ("run", "config", "environment", "status", "stopped_after_epoch", "epochs", "growth", "data_order",
              "seconds", "final_test", "final_parameters", "final_ablation", "rejected_events", "force_source",
              "open_channels")
#: Options that say where a run finds its files.
FILE_OPTIONS = ("widths_source_dir",)
#: Batch size of ``--split-statistics`` for a repeat of a TG run that had too little memory.
SPLIT_STATISTICS = 64
#: Options that the finished runs have not, at the values that change nothing. The others are off if they are empty.
NEUTRAL_OPTIONS = {"first_growth_epoch": 1, "growths_per_date": 1}


# ---------------------------------------------------------------------------
# What the plan asks for
# ---------------------------------------------------------------------------


def hidden(widths: Sequence[int]) -> int:
    """Parameters of the hidden channels."""
    return width_analysis.parameters(widths) - width_analysis.EMPTY_PARAMETERS


def start_widths(widened: Run) -> list[int]:
    """The channels that BW's run opens in every block before the first epoch."""
    first = [event for event in widened["growth"] if event["epoch"] == 0]
    if [event["layer_index"] for event in first] != list(range(BLOCKS)):
        raise ValueError("BW does not start with one opening in every block")
    return [event["added_neurons"] for event in first]


def step_amounts(start: Sequence[int], target: Sequence[int], step: int, widths: Sequence[int]) -> list[int]:
    """Whole channels that growth step ``step`` (from 1) can add to each block of a network with these widths.

    After ``step`` steps, ``step / STEPS`` of the parameters between the start and the target may be spent.
    """
    left = Fraction(step * (hidden(target) - hidden(start)), STEPS) - (hidden(widths) - hidden(start))
    return [math.floor(left / parameters) for parameters in CHANNEL_PARAMETERS]


def even_split(start: Sequence[int], target: Sequence[int]) -> list[int]:
    """The start with ``EVEN_STEPS`` steps in every block, to the nearest channel."""
    share = Fraction(EVEN_STEPS * (hidden(target) - hidden(start)), STEPS)
    return [width + round(share / parameters) for width, parameters in zip(start, CHANNEL_PARAMETERS, strict=True)]


def as_text(widths: Sequence[int]) -> str:
    """Widths as an option holds them."""
    return ",".join(map(str, widths))


def grown_options(seed: int, start: Sequence[int], target: Sequence[int]) -> dict[str, Any]:
    """The options of TG that are not those of TINY's early run of seed 0."""
    return {
        "seed": seed, "force_layers": None, "growth_amounts": None, "pair_records": False,
        "first_growth_epoch": DATES[0], "last_growth_epoch": DATES[-1], "growths_per_date": STEPS_PER_DATE,
        "restart_dates": f"{RESTARTS[0]},{RESTARTS[-1]}", "select_by": "neurons-equal-cost",
        "start_widths": as_text(start), "target_widths": as_text(target),
    }


# ---------------------------------------------------------------------------
# The network that TINY grows
# ---------------------------------------------------------------------------


def start_problems(run: Run, widened: Run) -> list[str]:
    """Another start than BW's first channels."""
    problems = [] if run["started_from_growing"] == widened["started_from_growing"] else ["other copied tensors"]
    if run["initial_parameters"] != width_analysis.parameters(start_widths(widened)):
        problems.append("parameters at the start")
    if not abs(run["initial_test"]["loss"] - widened["initial_test"]["loss"]) <= START_TOLERANCE:
        problems.append("another test loss before training than BW's")
    return problems


def choice_problems(event: Mapping[str, Any], amounts: Sequence[int]) -> list[str]:
    """A step whose block is not the one with the best new channels, or whose scores do not fit its other records."""
    found, block = event["equal_cost"], event["layer_index"]
    neurons, whole, problems = found["neurons"], found["score"], []
    if found["amounts"] != list(amounts) or min(amounts) < 1:
        problems.append("the numbers of channels")
    best = {"neurons": neurons.index(max(neurons)), "score": whole.index(max(whole))}
    if (found["rule"], found["choices"], found["index"], block) != (
            "neurons-equal-cost", best, best["neurons"], best["neurons"]):
        problems.append("the choice of the block")
    if any(len(values) < amount for values, amount in zip(found["singular_values"], amounts, strict=True)):
        return [*problems, "too few singular values"]
    summed = [sum(value**2 for value in values[:amount])
              for values, amount in zip(found["singular_values"], amounts, strict=True)]
    if not all(math.isclose(score, other, rel_tol=SPECTRUM_ROUNDING) for score, other in zip(neurons, summed)):
        problems.append("scores that do not follow from the singular values")
    parts = zip(neurons, event["parameter_update_decreases"], strict=True)
    pairs = [(neurons[block], event["new_neuron_improvements"][block]),
             (whole[block], event["first_order_improvements"][block]),
             *zip(whole, map(sum, parts), strict=True)]
    if not all(math.isclose(one, other, rel_tol=SCORE_ROUNDING) for one, other in pairs):
        problems.append("scores that are not those of the installed proposal")
    return problems


def growth_problems(run: Run, start: Sequence[int], target: Sequence[int]) -> list[str]:
    """Growth steps, widths or parameters that are not the planned ones."""
    events, problems = run["growth"], []
    if [event["epoch"] for event in events] != [date for date in DATES for _step in range(STEPS_PER_DATE)]:
        return ["the dates of the growth steps"]
    widths = list(start)
    for number, event in enumerate(events, 1):
        amounts, block = step_amounts(start, target, number, widths), event["layer_index"]
        found = choice_problems(event, amounts)
        if event["rejected"] or event["forced"] or not event["amplitude"] > 0 or not event["identity_init"]:
            found.append("it installed nothing, or not by TINY's choice")
        if not event["added_neurons"] == event["requested_neurons"] == amounts[block]:
            found.append("the channels that it installed")
        if event["channel_range"] != [widths[block], widths[block] + amounts[block]]:
            found.append("the place of the new channels")
        widths[block] += amounts[block]
        if event["parameters"] != width_analysis.parameters(widths):
            found.append("the parameters after it")
        gaps = [event["gap_eval"], event["gap_train"]]
        if any(gap is None or not abs(gap) <= GAP_TOLERANCE for gap in gaps):
            found.append("an installed loss is not the searched one")
        if any(True for _path in not_finite([event["equal_cost"], event["line_search"], event["channels_installed"]])):
            found.append("a value that is not finite")
        problems += [f"step {number}: {problem}" for problem in found]
    if run["final_widths"] != widths or run["final_parameters"] != width_analysis.parameters(widths):
        problems.append("the final widths or parameters")
    if not 0 <= hidden(target) - hidden(widths) < max(CHANNEL_PARAMETERS):
        problems.append("a final size that is not the target's")
    return problems


def grown_problems(run: Run, fixed: Run, widened: Run, early: Run) -> list[str]:
    """Everything wrong with the record of a TG run, against E, BW and TINY's early run of seed 0."""
    start, target = start_widths(widened), fixed["hidden_widths"]
    restarts = {"growth": [{"epoch": epoch} for epoch in RESTARTS]}
    options = grown_options(run["config"]["seed"], start, target)
    if run["config"].get("split_statistics") == SPLIT_STATISTICS:
        options["split_statistics"] = SPLIT_STATISTICS
    return collected({
        "options": lambda: option_problems(run, early, options),
        "start": lambda: start_problems(run, widened),
        "growth": lambda: growth_problems(run, start, target),
        "epochs": lambda: epoch_problems(run, fixed),
        "data order": lambda: order_problems(run, [fixed]),
        "restarts": lambda: step_problems(run, restarts),
        "new channels": lambda: training_problems(run),
        "ablation": lambda: ablation_problems(run),
    })


# ---------------------------------------------------------------------------
# Fixed widths and repeats
# ---------------------------------------------------------------------------


def source_problems(run: Run, grown: Run) -> list[str]:
    """A record of where the widths come from that does not name the TG run of the seed."""
    source, environment = run["widths_source"], grown["environment"]
    found = [source[name] for name in ("run", "host", "gromo_sha", "final_parameters")]
    expected = [grown["run"], environment["host"], environment["gromo_sha"], grown["final_parameters"]]
    return [] if found == expected else ["the widths come from another run than the seed's TG"]


def fixed_problems(run: Run, fixed: Run, widths: Sequence[int], grown: Run | None) -> list[str]:
    """Everything wrong with the record of a fixed-width run of these widths, against E. ``grown`` is P's source."""
    changed = NEUTRAL_OPTIONS | {"hidden_widths": as_text(widths)}
    if grown is not None:
        changed |= {"widths_from_index": grown["config"]["followup_index"]}
        changed |= {name: run["config"][name] for name in FILE_OPTIONS}
    return collected({
        "options": lambda: option_problems(run, fixed, changed),
        "widths": lambda: width_problems(run, widths),
        "source": lambda: [] if grown is None else source_problems(run, grown),
        "epochs": lambda: epoch_problems(run, fixed),
        "data order": lambda: order_problems(run, [fixed]),
        "ablation": lambda: width_health.ablation_problems(run),
    })


def repeat_problems(run: Run, original: Run, changed: Mapping[str, Any] = NEUTRAL_OPTIONS) -> list[str]:
    """Differences between a repeat and the first epochs of the finished run, whose options it has but for some."""
    def first(record: Run) -> dict[str, Any]:
        events = [event for event in record["growth"] if event["epoch"] <= REPEATED_EPOCHS]
        # The last event of TINY's run logs its new channels during the next epoch.
        events = [without(event, "neuron_steps") if event["epoch"] == REPEATED_EPOCHS else event for event in events]
        return {"epochs": record["epochs"][:REPEATED_EPOCHS], "growth": events,
                "data_order": record["data_order"][:REPEATED_EPOCHS]}

    def repeated() -> list[str]:
        counts = [len(run["epochs"]), len(run["data_order"]), run["stopped_after_epoch"]]
        problems = [] if counts == [REPEATED_EPOCHS] * 3 else [f"{counts[0]} epochs"]
        problems += summary("repeat", differences(first(run), first(original), "", VOLATILE))
        return problems + summary("repeat, the start", differences(
            without(run, *END_FIELDS), without(original, *END_FIELDS), "", VOLATILE))

    return collected({
        "options": lambda: option_problems(
            run, original, {**changed, "stop_after_epoch": REPEATED_EPOCHS}),
        "repeat": repeated,
    })


# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------


def run_problems(run: Run, log: str | None, finished: analysis.Runs, originals: Mapping[int, Run],
                 new: Mapping[tuple[str, int], Run]) -> list[str]:
    """Everything wrong with a run. A record that cannot be read as planned is a problem of that run.

    ``finished`` holds E and BW by arm and seed, ``originals`` the finished runs that are repeated by index, and
    ``new`` the finished new runs by arm and seed.
    """
    problems = ["no log"] if log is None else sorted(set(SUSPICIOUS.findall(log)))
    index, seed = run["config"]["followup_index"], run["config"]["seed"]
    original = originals.get(analysis.REPEATS.get(index, -1))
    if run.get("status") != ("done" if original is None else "stopped"):
        return [*problems, f"status {run.get('status')}"]
    problems += collected({"environment": lambda: hardware_problems(run) + (
        [] if run["environment"].get("gromo_sha") else ["no commit in the record"])})
    if original is not None:
        return problems + repeat_problems(run, original)
    arm = analysis.arm_of(run)
    if arm is None:
        return [*problems, "not a run of this stage"]
    fixed, widened, early = finished["E"][seed], finished["BW"][seed], originals[analysis.REPEATS[653]]
    if arm == "TG":
        return problems + grown_problems(run, fixed, widened, early)
    if arm == "R":
        return problems + fixed_problems(run, fixed, even_split(start_widths(widened), fixed["hidden_widths"]), None)
    grown = new.get(("TG", seed))
    if grown is None:
        return [*problems, "no finished TG run of the seed to compare with"]
    if grown_problems(grown, fixed, widened, early):
        problems.append("the TG run that gave the widths is not healthy")
    return problems + fixed_problems(run, fixed, grown["final_widths"], grown)


def main(argv: Sequence[str] | None = None) -> int:
    """Check a folder of runs against their logs and the finished runs.

    Returns
    -------
    int
        0 if exactly the expected runs are there, healthy, and made with one commit and with the versions of the
        finished runs, 1 if not, 2 if there is nothing to check
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ("runs", "logs", "fixed", "widening", "procedure"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--expect", type=index_list, required=True, help="the submitted follow-up indices")
    parser.add_argument("--show-widths", action="store_true", help="also print the final widths of the TG runs")
    arguments = parser.parse_args(argv)
    runs = sorted((json.loads(path.read_text()) for path in arguments.runs.glob("*.json")),
                  key=lambda run: run["config"]["followup_index"])
    if not runs:
        print("no runs")
        return 2
    logs: dict[int, list[str]] = {}
    for path in sorted(arguments.logs.rglob("bn-followup-*.err")):
        logs.setdefault(int(path.stem.rsplit("_", 1)[-1]), []).append(path.read_text())
    finished = analysis.finished_runs(fixed_widths=arguments.fixed, early_widening=arguments.widening)
    early = [run for run in map(json.loads, (path.read_text() for path in sorted(arguments.procedure.glob("*.json"))))
             if run["config"]["followup_index"] == analysis.REPEATS[653]]
    originals = {run["config"]["followup_index"]: run for run in (*early, finished["E"][0], finished["BW"][0])}
    if len(early) != 1 or set(originals) != set(analysis.REPEATS.values()):
        raise ValueError(f"{len(early)} finished runs of index {analysis.REPEATS[653]} in {arguments.procedure}")
    new = {(analysis.arm_of(run), run["config"]["seed"]): run for run in runs if run.get("status") == "done"}
    failures, hours = 0, 0.0
    for run in runs:
        index = run["config"]["followup_index"]
        found = logs.get(index, [])
        problems = [f"{len(found)} logs, of which only one can be this run's"] if len(found) > 1 else []
        problems += run_problems(run, "\n".join(found) if found else None, finished, originals, new)
        failures += bool(problems)
        hours += run.get("seconds", 0) / 3600
        shown = problems[:6] + ([f"and {len(problems) - 6} more"] if len(problems) > 6 else [])
        records = (*run["epochs"], *(event for event in run["growth"] if event.get("peak_memory_gib")))
        memory = max((record["peak_memory_gib"] or 0 for record in records), default=0)
        arm = analysis.arm_of(run) or f"repeat of {analysis.REPEATS.get(index)}"
        print(index, arm, f"seed {run['config']['seed']}", run["environment"]["host"],
              "FAIL" if problems else "PASS", f"| {run.get('seconds', 0) / 60:.1f} min, {memory:.1f} GiB |",
              *(["statistics in smaller batches;"] if run["config"].get("split_statistics") else []),
              "; ".join(shown))
        if arguments.show_widths and arm == "TG":
            print("  final widths", run.get("final_widths"), "| blocks of the steps",
                  "".join(str(event["layer_index"]) for event in run["growth"]))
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
    known = versions([run for arm in ("E", "BW") for run in finished[arm].values()] + early, VERSIONS[1:])
    changed = versions(runs, VERSIONS[1:]) != known
    if changed:
        print(f"stop and decide: the finished runs have other versions, {known}")
    return 1 if failures or wrong or changed or len(commits) > 1 else 0


if __name__ == "__main__":
    sys.exit(main())
