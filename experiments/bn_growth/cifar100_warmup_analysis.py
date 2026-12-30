"""Analysis of the warm-up runs on CIFAR-100 (follow-up indices 782-791), fixed before any of them ran.

Usage::

    python cifar100_warmup_analysis.py WARMUP_RUNS CIFAR100_RUNS CONTROL_RUNS --cifar100 FOLDER [--output FILE.json]

``WARMUP_RUNS`` holds the records and saved test outputs of the new runs, ``CIFAR100_RUNS`` those of 689-728,
``CONTROL_RUNS`` those of 771-780, and ``FOLDER`` holds ``cifar-100-python``. Apply it once, after
``cifar100_warmup_health.py`` passed on exactly these folders, with ``--expect 782-792``.

On CIFAR-100, the even split ends 1.63 points higher if it grows with random channels (``RB``) than if it is trained
from the start (``R``): the gain. ``RW`` is ``R`` with a learning-rate warm-up over the first five epochs, and nothing
else. The question is whether this ordinary gentle start does what growing does. The gain is the sum of two parts:

* ``RW - R``, what the warm-up brings;
* ``RB - RW``, what the grown network has beyond it.

The unit is the seed and the readout is the test accuracy after the last epoch, in points, with 95% intervals over ten
seeds. Both parts together have one verdict (``ROWS``, ``decide``). No seeds are added. Everything else that is printed
is descriptive and replaces no verdict.

"Growing" means the whole recipe of ``RB``, which also has five copied starting tensors and a fresh Adam after each of
epochs 1-20. ``RR`` is ``R`` with these two and without growing.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

import cifar100_analysis as main_analysis
import cifar100_control_analysis as control_analysis
import width_analysis
from branch_analysis import estimate
from early_widening_analysis import Group, Run, Runs, Values, differences, group_runs
from early_widening_analysis import arm_of as arm_in
from opening_analysis import plain
from procedure_analysis import described, shown

WARM = "RW"
SEEDS = main_analysis.KNOWN_SEEDS
NEW = (Group(782, WARM, SEEDS),)
#: The GPU check: the first epochs of a finished run, repeated (follow-up index, index of the finished run).
REPEATS = {792: 709}
#: Arms that are read: the finished ones that the new one is compared with, and the new one.
ARMS = ("E", "R", control_analysis.CONTROL, WARM, "RB")
#: The two parts of the gain, which have the verdict, the gain, and two descriptive contrasts.
BEYOND, BROUGHT, GAIN, AGAINST_EQUAL, AGAINST_CONTROL = CONTRASTS = (
    "RB - RW", "RW - R", "RB - R", "RW - E", "RW - RR")
#: Epochs after which the test accuracies are compared. The warm-up ends with the fifth.
EPOCHS = (1, 5, 10, 20, 30, 40, 50)
#: Points: half of the gain, and the limit of the last plan, below which growing is no longer worth testing.
HALF, SMALL = 0.8, main_analysis.WORTH_HAVING
#: Points: a run that ends no higher did not learn. It stays in, and it is named.
LEARNED = 20.0
NOT_REPLACED, PART, AT_LEAST_HALF, OPEN, BETTER, UNDECIDED = (
    "does not replace growing", "part of the gain", "at least half of the gain", "helps, open how much",
    "better than growing", "undecided")
#: How the plan reads each answer.
ROWS = {
    NOT_REPLACED: "this warm-up does not replace growing",
    PART: "the warm-up brings back part of the gain, the grown network has more",
    AT_LEAST_HALF: "the warm-up brings back at least half of the gain, and growing is not shown to add anything",
    OPEN: "the warm-up helps; how much of the gain it brings back is open",
    BETTER: "the warm-up does better than growing",
    UNDECIDED: "undecided",
}
WARM_EQUAL_SHARES = "recommended: the same warm-up on equal shares (10 runs, about 4.3 GPU-hours)"
STOP = "stop testing growing as a way to higher accuracy at the even split"
#: What the plan recommends after each answer.
NEXT = {
    NOT_REPLACED: "recommended: write up; another gentle start is the user's decision",
    PART: WARM_EQUAL_SHARES, AT_LEAST_HALF: WARM_EQUAL_SHARES, OPEN: f"{WARM_EQUAL_SHARES}; no advice to stop",
    BETTER: f"{WARM_EQUAL_SHARES}, and {STOP}",
    UNDECIDED: "the user decides",
}
COSTS = "this warm-up costs accuracy, so the case for growing does not get stronger"
HEALTH_NOTE = "health is not checked here: cifar100_warmup_health.py must have passed on exactly these files"


def arm_of(run: Run) -> str | None:
    """The arm of a new run, from its follow-up index and seed (None: not a warm-up run)."""
    return arm_in(run, NEW)


def contrasts(values: Values) -> dict[str, list[float]]:
    """The differences that are read, per seed."""
    return {name: differences(*(values[arm] for arm in name.split(" - "))) for name in CONTRASTS}


def decide(values: Values) -> dict[str, str]:
    """Apply the plan's table to the primary readout: the ``answer``, its ``reading`` and the ``next`` step.

    Raises
    ------
    ValueError
        if the warm-up is above growing without being above ``R``. The gain is above 0 in the finished runs, so this
        cannot happen with them.
    """
    per_seed = contrasts(values)
    beyond, brought = estimate(per_seed[BEYOND]), estimate(per_seed[BROUGHT])
    helps = brought.low95 > 0
    if beyond.high95 < 0 and not helps:
        raise ValueError(f"{BEYOND} is below 0 and {BROUGHT} is not above 0: these are not the finished runs")
    if beyond.low95 > 0:
        found = PART if helps else NOT_REPLACED
    elif beyond.high95 < 0:
        found = BETTER
    elif not helps:
        found = UNDECIDED
    else:
        found = AT_LEAST_HALF if beyond.high95 < HALF else OPEN
    reading, following = ROWS[found], NEXT[found]
    if brought.high95 < 0:
        reading += f"; {COSTS}"
    if found == AT_LEAST_HALF:
        following += (f", and {STOP}" if beyond.high95 < SMALL
                      else f"; no advice to stop: {SMALL} or more is not excluded")
    return {"answer": found, "reading": reading, "next": following}


def load(warm: Path, finished: Path, control: Path) -> dict[str, dict[int, Run]]:
    """The runs of ``ARMS``, by arm and seed.

    Raises
    ------
    ValueError
        if one of them is missing or did not finish
    """
    runs = (group_runs(finished, main_analysis.NEW) | group_runs(control, control_analysis.NEW)
            | group_runs(warm, NEW))
    wrong = {arm: sorted(runs[arm]) for arm in ARMS if sorted(runs[arm]) != list(SEEDS)}
    if wrong:
        raise ValueError(f"not seeds 0-9: {wrong}")
    return {arm: runs[arm] for arm in ARMS}


def analyse(runs: Runs, folders: Mapping[str, Path], labels: np.ndarray) -> dict[str, Any]:
    """Apply the rule and read what stands beside it. ``folders`` holds the saved test outputs of every arm."""
    found = {arm: [main_analysis.run_readouts(runs[arm][seed], folders[arm], labels) for seed in SEEDS]
             for arm in ARMS}
    values = {name.replace("the grown arms", "RB and RR"): {arm: [run[name] for run in found[arm]] for arm in ARMS}
              for name in found[WARM][0]}
    along = {epoch: {arm: [100 * runs[arm][seed]["epochs"][epoch - 1]["test_accuracy"] for seed in SEEDS]
                     for arm in ARMS} for epoch in EPOCHS}
    computation = {arm: statistics.fmean(width_analysis.multiply_adds(run["hidden_widths"])
                                         for run in runs[arm].values()) for arm in (WARM, "E")}
    primary = next(iter(values.values()))
    return decide(primary) | {
        "did not learn": [seed for seed, value in zip(SEEDS, primary[WARM], strict=True) if value <= LEARNED],
        "values": values, "contrasts": {name: read(by_arm) for name, by_arm in values.items()},
        "values along the run": {str(epoch): by_arm for epoch, by_arm in along.items()},
        "along the run": {str(epoch): read(by_arm) for epoch, by_arm in along.items()},
        "computation of the hidden layers, RW over E": computation[WARM] / computation["E"],
    }


def read(by_arm: Values) -> dict[str, dict[str, Any]]:
    """The estimate and the standard deviation of every contrast."""
    return {contrast: described(per_seed) for contrast, per_seed in contrasts(by_arm).items()}


def section(title: str, by_contrast: Mapping[str, Mapping[str, Any]], by_arm: Values) -> list[str]:
    """The lines on one readout: every contrast, then the mean of every arm."""
    return ["", title, *(f"  {contrast}: {shown(entry)}" for contrast, entry in by_contrast.items()),
            "  means: " + ", ".join(f"{arm} {statistics.fmean(values):.4f}" for arm, values in by_arm.items())]


def report(result: Mapping[str, Any]) -> str:
    """The analysis as text."""
    name, primary = next(iter(result["contrasts"].items()))
    unlearned = ", ".join(map(str, result["did not learn"])) or "none"
    lines = [HEALTH_NOTE, f"seeds {SEEDS[0]}-{SEEDS[-1]}, {name}", "",
             f"the warm-up: {result['answer']}", f"  what it brings, {BROUGHT}: {shown(primary[BROUGHT])}",
             f"  what the grown network has beyond it, {BEYOND}: {shown(primary[BEYOND])}",
             f"  reading: {result['reading']}", f"  next: {result['next']}",
             f"  seeds of RW that ended at {LEARNED:.0f} points or less, and stay in: {unlearned}", "", "limits:",
             "  growing is RB's whole recipe: it also restarts Adam and has copied tensors, and RW does not",
             "  one warm-up, not tuned; RB's opening rule was chosen in earlier runs",
             "  if the warm-up helps, the reason stays open: smaller first steps, or 10% less learning rate in total",
             f"  {AGAINST_EQUAL} is no fair comparison of widths: E has no warm-up, and RW's hidden layers compute "
             f"{result['computation of the hidden layers, RW over E']:.1f} times as much as E's",
             "  one network, one dataset, one optimizer, 50 epochs"]
    for readout, by_contrast in result["contrasts"].items():
        lines += section(readout, by_contrast, result["values"][readout])
    for epoch, by_contrast in result["along the run"].items():
        lines += section(f"test accuracy after epoch {epoch}, points", by_contrast,
                         result["values along the run"][epoch])
    lines += ["", f"{name}, by seed"]
    return "\n".join(lines + [f"  {arm}: " + " ".join(f"{value:.2f}" for value in found)
                              for arm, found in result["values"][name].items()])


def main(argv: Sequence[str] | None = None) -> int:
    """Print the analysis, and write it if asked to."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("warm", type=Path, help="the runs 782-791")
    parser.add_argument("finished", type=Path, help="the runs 689-728")
    parser.add_argument("control", type=Path, help="the runs 771-780")
    parser.add_argument("--cifar100", type=Path, required=True, help="the folder that holds cifar-100-python")
    parser.add_argument("--output", type=Path, default=None)
    arguments = parser.parse_args(argv)
    runs = load(arguments.warm, arguments.finished, arguments.control)
    folders = dict.fromkeys(ARMS, arguments.finished) | {
        WARM: arguments.warm, control_analysis.CONTROL: arguments.control}
    result = analyse(runs, folders, main_analysis.label_file(arguments.cifar100))
    print(report(result))
    if arguments.output is not None:
        arguments.output.write_text(json.dumps(plain(result), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
