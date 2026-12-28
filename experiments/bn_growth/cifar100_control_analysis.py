"""Analysis of the control of the CIFAR-100 runs (follow-up indices 771-780), fixed before any of them ran.

Usage::

    python cifar100_control_analysis.py CONTROL_RUNS CIFAR100_RUNS --cifar100 FOLDER [--output FILE.json]

``CONTROL_RUNS`` holds the records and saved test outputs of the new runs, ``CIFAR100_RUNS`` those of the finished ones
(689-728), and ``FOLDER`` holds ``cifar-100-python``. Apply it once, after ``cifar100_control_health.py`` passed on
exactly these folders, with ``--expect 771-781``.

On CIFAR-100, the even split ends 1.63 points higher if it grows with random channels (``RB``) than if it is trained
from the start (``R``). ``RB`` differs from ``R`` by its thin start and openings, and by five copied starting tensors
and a fresh Adam after each of epochs 1-20. ``RR`` has the copied tensors and the restarts, and every channel from the
start. So ``RB - R`` is the sum of two shares:

* ``RB - RR``, that of the thin start with its openings, which is growing itself. It alone has a verdict;
* ``RR - R``, that of the restarts and copied tensors.

The unit is the seed and the readout is the test accuracy after the last epoch, in points, with 95% intervals over ten
seeds. Growing itself helps if the whole interval of ``RB - RR`` is above 0. Otherwise the gain is not shown to come
from growing, and the text adds what the interval excludes (``ROWS``). No seeds are added. Everything else that is
printed is descriptive and replaces no verdict. None of it says whether growing beats equal shares from the start
(``E``): that is ``RB - E``, which these runs leave as it was.

No arm grows without restarts. If restarts act otherwise on a network that grows than on one that is fully open, that
difference is a part of ``RB - RR``.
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
import width_analysis
from branch_analysis import estimate
from cifar100_analysis import ABOVE, BELOW, SMALL, UNDECIDED, answer
from early_widening_analysis import Group, Run, Runs, Values, differences, group_runs
from early_widening_analysis import arm_of as arm_in
from opening_analysis import plain
from procedure_analysis import described, shown

CONTROL = "RR"
SEEDS = main_analysis.KNOWN_SEEDS
NEW = (Group(771, CONTROL, SEEDS),)
#: The GPU check: the first epochs of a finished run, repeated (follow-up index, index of the finished run).
REPEATS = {781: 719}
#: Arms that are read: the finished ones that the control is compared with, and the control.
ARMS = ("E", "R", CONTROL, "RB")
#: The contrast with a verdict, the other share of the gain, the gain, and the control against the best network that was
#: trained from the start.
GROWING, RESTARTS, GAIN, AGAINST_EQUAL = CONTRASTS = ("RB - RR", "RR - R", "RB - R", "RR - E")
#: Epochs after which the test accuracies are compared. The first restart and the first opening come after the first.
EPOCHS = (1, 10, 20, 30, 40, 50)
HELPS = "growing itself, the thin start with its openings, helps at the even split on CIFAR-100"
NOT_SHOWN = "the gain is not shown to come from growing"
#: How the plan reads each answer of ``RB - RR``.
ROWS = {ABOVE: HELPS, BELOW: f"{NOT_SHOWN}: growing itself costs accuracy",
        SMALL: f"{NOT_SHOWN}: growing itself does not gain {main_analysis.WORTH_HAVING} or more",
        UNDECIDED: f"{NOT_SHOWN}, but a gain of {main_analysis.WORTH_HAVING} or more from growing itself is not "
                   "excluded"}
NEXT = "no seeds are added; the user decides"
HEALTH_NOTE = "health is not checked here: cifar100_control_health.py must have passed on exactly these files"


def arm_of(run: Run) -> str | None:
    """The arm of a new run, from its follow-up index and seed (None: not a run of the control)."""
    return arm_in(run, NEW)


def contrasts(values: Values) -> dict[str, list[float]]:
    """The differences that are read, per seed."""
    return {name: differences(*(values[arm] for arm in name.split(" - "))) for name in CONTRASTS}


def decide(values: Values) -> dict[str, str]:
    """Apply the rule to the primary readout: the ``answer`` of ``RB - RR``, its ``reading`` and the ``next`` step.

    If growing helps, the reading gives both sizes, so that the whole gain is not read into it.
    """
    per_seed = contrasts(values)
    found, (growing, gain) = answer(estimate(per_seed[GROWING])), (
        statistics.fmean(per_seed[name]) for name in (GROWING, GAIN))
    size = f"; {GROWING} is {growing:+.2f} points, {GAIN} is {gain:+.2f}" if found == ABOVE else ""
    return {"answer": found, "reading": ROWS[found] + size, "next": NEXT}


def load(control: Path, finished: Path) -> dict[str, dict[int, Run]]:
    """The runs of ``ARMS``, by arm and seed.

    Raises
    ------
    ValueError
        if one of them is missing or did not finish
    """
    runs = group_runs(finished, main_analysis.NEW) | group_runs(control, NEW)
    wrong = {arm: sorted(runs[arm]) for arm in ARMS if sorted(runs[arm]) != list(SEEDS)}
    if wrong:
        raise ValueError(f"not seeds 0-9: {wrong}")
    return {arm: runs[arm] for arm in ARMS}


def analyse(runs: Runs, folders: Mapping[str, Path], labels: np.ndarray) -> dict[str, Any]:
    """Apply the rule and read what stands beside it. ``folders`` holds the saved test outputs of every arm."""
    found = {arm: [main_analysis.run_readouts(runs[arm][seed], folders[arm], labels) for seed in SEEDS]
             for arm in ARMS}
    # The control has as many openings as RB, all before the first epoch, and is measured without each of them.
    values = {name.replace("the grown arms", "RB and RR"): {arm: [run[name] for run in found[arm]] for arm in ARMS}
              for name in found[CONTROL][0]}
    along = {epoch: {arm: [100 * runs[arm][seed]["epochs"][epoch - 1]["test_accuracy"] for seed in SEEDS]
                     for arm in ARMS} for epoch in EPOCHS}
    computation = {arm: statistics.fmean(width_analysis.multiply_adds(run["hidden_widths"])
                                         for run in runs[arm].values()) for arm in (CONTROL, "E")}
    return decide(next(iter(values.values()))) | {
        "values": values, "contrasts": {name: read(by_arm) for name, by_arm in values.items()},
        "along the run": {str(epoch): read(by_arm) for epoch, by_arm in along.items()},
        "computation of the hidden layers, RR over E": computation[CONTROL] / computation["E"],
    }


def read(by_arm: Values) -> dict[str, dict[str, Any]]:
    """The estimate and the standard deviation of every contrast."""
    return {contrast: described(per_seed) for contrast, per_seed in contrasts(by_arm).items()}


def report(result: Mapping[str, Any]) -> str:
    """The analysis as text."""
    name, primary = next(iter(result["contrasts"].items()))
    lines = [HEALTH_NOTE, f"seeds {SEEDS[0]}-{SEEDS[-1]}, {name}", "",
             f"{GROWING}: {result['answer']} ({shown(primary[GROWING])})", f"  reading: {result['reading']}",
             f"  next: {result['next']}", "",
             f"the two shares of {GAIN}, {primary[GAIN]['estimate'].mean:+.4f}:"]
    lines += [f"  {share}, {contrast}: {primary[contrast]['estimate'].mean:+.4f}" for share, contrast in (
        ("growing itself", GROWING), ("restarts and copied tensors, no verdict", RESTARTS))]
    lines += ["limits:",
              "  growing itself is few open channels, their weaker branches and the openings together",
              "  no arm grows without restarts: if the two act on each other, that part counts as growing",
              "  whether growing beats equal shares from the start is RB - E, which the control leaves as it was",
              f"  {AGAINST_EQUAL} mixes the widths with the restarts and copied tensors, and RR's hidden layers "
              f"compute {result['computation of the hidden layers, RR over E']:.1f} times as much as E's",
              "  one network, one optimizer, 50 epochs"]
    for readout, by_contrast in result["contrasts"].items():
        lines += ["", readout] + [f"  {contrast}: {shown(entry)}" for contrast, entry in by_contrast.items()]
        lines.append("  means: " + ", ".join(
            f"{arm} {statistics.fmean(values):.4f}" for arm, values in result["values"][readout].items()))
    for epoch, by_contrast in result["along the run"].items():
        lines += ["", f"test accuracy after epoch {epoch}, points"]
        lines += [f"  {contrast}: {shown(entry)}" for contrast, entry in by_contrast.items()]
    lines += ["", f"{name}, by seed"]
    return "\n".join(lines + [f"  {arm}: " + " ".join(f"{value:.2f}" for value in found)
                              for arm, found in result["values"][name].items()])


def main(argv: Sequence[str] | None = None) -> int:
    """Print the analysis, and write it if asked to."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("control", type=Path, help="the runs 771-780")
    parser.add_argument("finished", type=Path, help="the runs 689-728")
    parser.add_argument("--cifar100", type=Path, required=True, help="the folder that holds cifar-100-python")
    parser.add_argument("--output", type=Path, default=None)
    arguments = parser.parse_args(argv)
    runs = load(arguments.control, arguments.finished)
    folders = dict.fromkeys(ARMS, arguments.finished) | {CONTROL: arguments.control}
    result = analyse(runs, folders, main_analysis.label_file(arguments.cifar100))
    print(report(result))
    if arguments.output is not None:
        arguments.output.write_text(json.dumps(plain(result), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
