"""Health check of the late-channel runs (follow-up indices 562-580). It prints no loss and no accuracy.

Usage::

    python opening_health.py RUNS LOGS FIXED_WIDTH_RUNS PROCEDURE_RUNS --expect 562-580

The arguments are folders. It is used on every record before any readout is opened. For every run of an arm
(``opening_analysis.ARMS``), against TINY's early run and the fixed-width run of its seed and sequence:

1. its options are the fixed-width run's, but for the openings;
2. its channels opened after the epochs, in the blocks and in the numbers of TINY's run, and at the end the open ones
   fill the widths, which are the fixed-width run's;
3. it holds every epoch, at the fixed-width run's learning rates, with finite numbers, and it learned;
4. it saw the images of both runs, in the same order (``data_order``);
5. before its first opening it is TINY's run, bit for bit: the first test, then the training and test loss and
   accuracy of the first epoch;
6. its channels open with BatchNorm gain 1 and bias 0, and outgoing weights that are 0 (zero start) or of PyTorch's
   default size. An opening with outgoing weights 0 leaves the test loss and accuracy as they were, bit for bit, and one
   with default weights changes the loss. After it, the channels train: their outgoing weights are not 0;
7. the final ablation covers every event and leaves the network as it was, and everything ``opening_analysis.py`` reads
   is there;
8. it has one log, without a sign of a broken GPU, and it did not run on margpu020. If a run is repeated, move the
   record and the log of the discarded attempt away.

Index 580 must repeat the fixed-width run 508 bit for bit, over every epoch, the final test and the intact network of
the ablation.

The records cannot show that Adam restarted, nor the incoming weights: ``checks/opening_compare.py`` checks both.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import opening_analysis as analysis
import width_analysis
from branch_health import SUSPICIOUS, differences, hardware_problems, index_list, not_finite, summary, without
from opening_analysis import REPEAT_INDEX
from procedure_health import ablation_problems, option_problems
from width_health import EPOCH_NUMBERS, epoch_problems, order_problems

Run = Mapping[str, Any]


#: Largest relative gap between the outgoing weights of channels that open with default weights and PyTorch's default
#: size, medians over the channels of an event (one channel deviates by about 2%).
DEFAULT_TOLERANCE = 0.1
#: What the analysis reads from the state of an event's channels.
CHANNEL_NUMBERS = ("fan_out_new", "gain_new", "eval_gain_new", "dead_fraction_new")
#: Versions that must be equal in the new runs, and that are compared with those of the runs they are read against.
VERSIONS = ("gromo_sha", "torch", "driver", "cudnn")


class Plan(NamedTuple):
    """The openings of a run."""

    blocks: tuple[int, ...]
    amounts: tuple[int, ...]
    #: Epochs (from 1) after which they happen; 0 for all of them if they happen before the first one.
    dates: tuple[int, ...]
    #: Options that differ from the fixed-width run's.
    options: Mapping[str, Any]

    def ranges(self) -> list[list[int]]:
        """First and last-plus-one channel of every event."""
        opened, found = {}, []
        for block, amount in zip(self.blocks, self.amounts, strict=True):
            first = opened.get(block, 0)
            opened[block] = first + amount
            found.append([first, first + amount])
        return found

    def widths(self) -> list[int]:
        """Channels of every block that are open in the end."""
        return [sum(amount for grown, amount in zip(self.blocks, self.amounts, strict=True) if grown == block)
                for block in range(len(width_analysis.OUTPUTS))]


def planned(grown: Run, start: str | None) -> Plan:
    """The openings that follow the growth events of TINY's run.

    ``start`` is ``zero`` or ``default``; None opens every channel before the first epoch, on the fixed-width
    network's own starting weights.
    """
    blocks, amounts, dates = (tuple(event[name] for event in grown["growth"])
                              for name in ("layer_index", "added_neurons", "epoch"))
    late = start is not None
    options = {
        "open_layers": ",".join(map(str, blocks)), "open_amounts": ",".join(map(str, amounts)),
        "open_dates": f"{dates[0]},{dates[-1]}" if late else None, "open_start": start, "start_from_growing": late,
    }
    return Plan(blocks, amounts, dates if late else (0,) * len(dates), options)


def event_problems(run: Run, plan: Plan) -> list[str]:
    """Openings that are not the planned ones, or that leave other channels open than planned."""
    problems = []
    found = [(event["event"], event["epoch"], event["layer_index"], event["added_neurons"], event["channel_range"],
              event["rejected"]) for event in run["growth"]]
    expected = list(zip(range(len(plan.blocks)), plan.dates, plan.blocks, plan.amounts, plan.ranges(),
                        [False] * len(plan.blocks), strict=True))
    if found != expected:
        problems.append("dates, blocks or amounts of the openings")
    if run["open_channels"] != plan.widths():
        problems.append("the channels that are open at the end")
    counts = {run["initial_parameters"], run["final_parameters"], *(epoch["parameters"] for epoch in run["epochs"])}
    if counts != {width_analysis.parameters(run["hidden_widths"])}:
        problems.append("parameters")
    for epoch in run["epochs"]:
        opened = [[state["event"], state.get("start"), state.get("end")] for state in epoch["channels"]]
        if opened != [[event, *channels] for event, (date, channels) in enumerate(zip(plan.dates, plan.ranges()))
                      if date < epoch["epoch"]]:
            problems.append("the channels recorded after an epoch")
            break
    return problems


def start_problems(run: Run, grown: Run) -> list[str]:
    """Differences from TINY's run before the first event."""
    ours, theirs = ({name: record["epochs"][0][name] for name in EPOCH_NUMBERS} for record in (run, grown))
    return (summary("before the first opening, first test", differences(run["initial_test"], grown["initial_test"]))
            + summary("before the first opening, epoch 1", differences(ours, theirs)))


def installed_problems(event: Mapping[str, Any], width: int, start: str) -> list[str]:
    """What is wrong with the channels of an event right after its opening, in a block of ``width`` channels.

    PyTorch draws a weight of a convolution with variance 1 / (3 x inputs x kernel size), which gives the norm of the
    weights that leave a channel.
    """
    state = event["channels_installed"]
    default = math.sqrt(width_analysis.OUTPUTS[event["layer_index"]] / (3 * width))
    problems = []
    if (state["gain_new"], state["bias_new"]) != (1, 0):
        problems.append("channels that open with another gain or bias")
    if (state["fan_out_new"] != 0 if start == "zero" else
            not abs(state["fan_out_new"] / default - 1) < DEFAULT_TOLERANCE):
        problems.append(f"channels that open with other outgoing weights than {start}")
    return problems


def opened_problems(run: Run, start: str) -> list[str]:
    """What is wrong with the channels of any event right after its opening."""
    return sorted({problem for event in run["growth"] for problem in installed_problems(
        event, run["hidden_widths"][event["layer_index"]], start)})


def opening_problems(run: Run, start: str) -> list[str]:
    """Openings that did not do to the network what their outgoing weights imply."""
    problems, by_epoch = [], {epoch["epoch"]: epoch for epoch in run["epochs"]}
    for event in run["growth"]:
        before, after = ([event[f"test_{name}_{when}"] for name in ("loss", "accuracy")]
                         for when in ("before", "after"))
        epoch = by_epoch[event["epoch"]]
        if before != [epoch["test_loss"], epoch["test_accuracy"]]:
            problems.append("the test before an opening is not the epoch's")
        if start == "zero" and after != before:
            problems.append("an opening with outgoing weights 0 changed the network")
        if start == "default" and after[0] == before[0]:
            problems.append("an opening with default weights changed nothing")
        if any(True for _path in not_finite([before, after])):
            problems.append("an opening holds a value that is not finite")
    return sorted(set(problems))


def reading_problems(run: Run) -> list[str]:
    """Numbers that the analysis reads and that are missing or not finite, and open channels that do not train."""
    problems = []
    states = [state for epoch in run["epochs"] for state in epoch["channels"]]
    if any(True for _path in not_finite([[state.get(name) for name in CHANNEL_NUMBERS] for state in states])):
        problems.append("a channel state that is missing or not finite")
    if any(state.get("fan_out_new") == 0 for state in states):
        problems.append("open channels whose outgoing weights stayed 0")
    record = run["final_ablation"]
    if any(True for _path in not_finite([entry.get("recalibrated_accuracy")
                                         for entry in (record["reference"], *record["events"])])):
        problems.append("the final ablation lacks an accuracy")
    return problems


def collected(checks: Mapping[str, Callable[[], list[str]]]) -> list[str]:
    """The problems that every check finds. A record that a check cannot read is one, and does not hide the others."""
    problems = []
    for name, find in checks.items():
        try:
            problems += find()
        except (KeyError, TypeError, AttributeError, IndexError, ValueError, ArithmeticError) as error:
            problems.append(f"{name}: unreadable record ({type(error).__name__}: {error})")
    return problems


def arm_problems(run: Run, grown: Run, fixed: Run, plan: Plan, start: str) -> list[str]:
    """Everything wrong with the record of an arm, against TINY's run and the fixed-width run."""
    return collected({
        "options": lambda: option_problems(run, fixed, plan.options),
        "widths": lambda: (
            [] if run["hidden_widths"] == fixed["hidden_widths"] else ["not the fixed-width run's widths"]),
        "openings": lambda: event_problems(run, plan),
        "epochs": lambda: epoch_problems(run, fixed),
        "data order": lambda: order_problems(run, [fixed, grown]),
        "start": lambda: start_problems(run, grown),
        "opened channels": lambda: opened_problems(run, start),
        "effect of the openings": lambda: opening_problems(run, start),
        "ablation": lambda: ablation_problems(run),
        "readings": lambda: reading_problems(run),
    })


def repeated_problems(run: Run, fixed: Run) -> list[str]:
    """Differences between two records that must be equal but for the openings, and the first epoch with one."""
    left_out = ("run", "config", "environment", "growth", "open_channels", "epochs", "final_ablation")
    ours, theirs = (
        without(record, *left_out)
        | {"epochs": [without(epoch, "channels") for epoch in record["epochs"]],
           "final_ablation": without(record["final_ablation"], "events", "groups")}
        for record in (run, fixed))
    problems = summary("repeat", differences(ours, theirs))
    first = next((epoch["epoch"] for epoch, other in zip(ours["epochs"], theirs["epochs"])
                  if any(True for _difference in differences(epoch, other))), None)
    return problems + ([f"repeat: the first epoch that differs is {first}"] if first is not None else [])


def repeat_problems(run: Run, fixed: Run, plan: Plan) -> list[str]:
    """Everything wrong with the repeat of a fixed-width run with every channel open from the start."""
    return collected({
        "repeat": lambda: repeated_problems(run, fixed),
        "options": lambda: option_problems(run, fixed, plan.options),
        "openings": lambda: event_problems(run, plan),
        "opened channels": lambda: opened_problems(run, "default"),
        "ablation": lambda: ablation_problems(run),
        "readings": lambda: reading_problems(run),
    })


def run_problems(run: Run, log: str | None, references: Mapping[str, Mapping[int, Run]]) -> list[str]:
    """Everything wrong with a run. A record that cannot be read as planned is a problem of that run.

    ``references`` holds TINY's early runs and the fixed-width runs by arm and seed.
    """
    problems = ["no log"] if log is None else sorted(set(SUSPICIOUS.findall(log)))
    if run.get("status") != "done":
        return [*problems, f"status {run.get('status')}"]
    problems += collected({"environment": lambda: hardware_problems(run) + (
        [] if run["environment"].get("gromo_sha") else ["no commit in the record"])})
    seed, arm = run["config"]["seed"], analysis.arm_of(run)
    if run["config"]["followup_index"] == REPEAT_INDEX and seed == 0:
        return problems + repeat_problems(run, references["E"][0], planned(references["GT"][0], None))
    if arm is None:
        return [*problems, "neither an arm nor the repeat"]
    partners = analysis.ARMS[arm]
    grown, fixed = references[partners.grown][seed], references[partners.fixed][seed]
    plan = planned(grown, partners.start)
    if plan.widths() != fixed["hidden_widths"]:
        problems.append("TINY's run did not end at the fixed-width run's widths")
    return problems + arm_problems(run, grown, fixed, plan, partners.start)


def versions(runs: Sequence[Run], names: Sequence[str]) -> list[tuple[Any, ...]]:
    """The different sets of versions with which some runs were made."""
    return sorted({tuple(run["environment"].get(name) for name in names) for run in runs}, key=str)


def main(argv: Sequence[str] | None = None) -> int:
    """Check a folder of runs against their logs, TINY's early runs and the fixed-width runs.

    Returns
    -------
    int
        0 if exactly the expected runs are there, healthy and made with the same commit and versions, 1 if not, 2 if
        there is nothing to check
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ("runs", "logs", "fixed", "procedure"):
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
    references = analysis.load_references(arguments.fixed, arguments.procedure)
    failures, hours = 0, 0.0
    for run in runs:
        index = run["config"]["followup_index"]
        found = logs.get(index, [])
        problems = [f"{len(found)} logs, of which only one can be this run's"] if len(found) > 1 else []
        problems += run_problems(run, "\n".join(found) if found else None, references)
        failures += bool(problems)
        hours += run.get("seconds", 0) / 3600
        shown = problems[:6] + ([f"and {len(problems) - 6} more"] if len(problems) > 6 else [])
        memory = max((epoch["peak_memory_gib"] or 0 for epoch in run["epochs"]), default=0)
        print(index, "repeat" if index == REPEAT_INDEX else analysis.arm_of(run), f"seed {run['config']['seed']}",
              run["environment"]["host"], "FAIL" if problems else "PASS",
              f"| {run.get('seconds', 0) / 60:.1f} min, {memory:.1f} GiB |", "; ".join(shown))
    found = [run["config"]["followup_index"] for run in runs]
    wrong = [f"index {index}: {found.count(index)} runs, expected {arguments.expect.count(index)}"
             for index in sorted({*found, *arguments.expect}) if found.count(index) != arguments.expect.count(index)]
    print("\n".join(wrong) if wrong else "the expected runs are all there")
    print(f"{len(runs)} runs, {failures} with problems, {hours:.1f} GPU-hours")
    variants = versions(runs, VERSIONS)
    print(f"commit, torch, driver, cuDNN: {variants}")
    if len(variants) > 1:
        print("the new runs do not share one commit and one set of versions")
    others = versions([run for arm in references.values() for run in arm.values()], VERSIONS[1:])
    if versions(runs, VERSIONS[1:]) != others:
        print(f"warning: the runs they are compared with have other versions: {others}")
    return 1 if failures or wrong or len(variants) > 1 else 0


if __name__ == "__main__":
    sys.exit(main())
