"""Analysis of the CIFAR-100 runs (follow-up indices 689-728 and 731-770), fixed before any of them ran.

Usage::

    python cifar100_analysis.py RUNS --spread-only
    python cifar100_analysis.py RUNS --cifar100 FOLDER [--ten-seeds] [--output FILE.json]

``RUNS`` is a folder of records and saved test outputs, and ``FOLDER`` holds ``cifar-100-python``. Apply both once,
after ``cifar100_health.py`` passed on exactly this folder. The first prints two standard deviations and nothing else;
it must come before the second, because seeds 10-19 may only be added while no accuracy is known. If one deviation is
too large with ten seeds, both end with exit code 3, and the second opens nothing until the user was asked:

* the user goes on with ten: give the second command ``--ten-seeds``;
* the user adds seeds 10-19: put the runs 731-770 into the same folder and check its health again. With twenty seeds
  nobody is asked.

Four networks per seed, with the same number of parameters to within 0.3%:

* ``E`` and ``R``: two choices of widths, equal shares and the even split, trained from the start;
* ``BW`` and ``RB``: the same two networks, with a thin start and random channels that open by epoch 8.

The unit is the seed and the readout is the test accuracy after the last epoch, in points, with 95% intervals over all
seeds that ran (10, or 20). A contrast is *above 0* or *below 0* if its whole interval is.

* ``R - E`` answers whether the widths matter (``WIDTHS_ROWS``). ``RB - BW`` stands beside it, without a verdict.
* ``BW - E``, ``RB - R`` and their mean for each seed answer whether growing helps (``growing_row``): it does if any of
  the three is above 0.

Everything else that is printed is descriptive and replaces no verdict.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

import width_analysis
from branch_analysis import Estimate, estimate
from early_widening_analysis import Group, Run, Runs, Values, differences, group_runs
from early_widening_analysis import arm_of as arm_in
from opening_analysis import plain
from procedure_analysis import described, shown

ARMS = ("E", "BW", "R", "RB")
KNOWN_SEEDS, ADDED_SEEDS = range(10), range(10, 20)
NEW = (*(Group(689 + 10 * place, arm, KNOWN_SEEDS) for place, arm in enumerate(ARMS)),
       *(Group(731 + 10 * place, arm, ADDED_SEEDS) for place, arm in enumerate(ARMS)))
#: The GPU check: the first epochs of finished CIFAR-10 runs, repeated (follow-up index, index of the finished run).
REPEATS = {729: 508, 730: 609}
#: Differences, in points, that a verdict must exclude to say that an effect is small.
WORTH_HAVING = 0.4
#: Standard deviation between seeds, in points, above which the user is asked about seeds 10-19.
SPREAD_LIMIT = 0.42
#: Exit code if the user must be asked about seeds 10-19 first.
ASK = 3
#: ``SMALL`` is the plan's word for an upper end below ``WORTH_HAVING``. It does not exclude a loss, so the text says
#: what it excludes.
ABOVE, BELOW, SMALL, UNDECIDED = "above 0", "below 0", "no gain of 0.4 or more", "undecided"
SMALL_MEAN = f"{SMALL} on average"
HEALTH_NOTE = "health is not checked here: cifar100_health.py must have passed on exactly these files"
WIDTHS, WIDTHS_GROWN = "R - E", "RB - BW"
EQUAL, EVEN, MEAN = GROWING = ("BW - E", "RB - R", "mean of BW - E and RB - R")
#: The arm that has the starting values and the restarts of a grown one, but every channel from the start.
CONTROLS = {EQUAL: "ER", EVEN: "RR"}
PLACES = {EQUAL: "at equal shares", EVEN: "at the even split"}
#: Published MD5 of the test file.
TEST_MD5 = "f0ef6b0ae62326f3e7ffdfab6717acfc"
#: Range in which the factor on the outputs is looked for, and halvings of it.
FACTORS, HALVINGS = (0.01, 10.0), 40


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def contrasts(values: Values) -> dict[str, list[float]]:
    """The differences that the rules read, and the one beside them, per seed."""
    found = {name: differences(*(values[arm] for arm in name.split(" - ")))
             for name in (WIDTHS, WIDTHS_GROWN, EQUAL, EVEN)}
    return found | {MEAN: [(one + other) / 2 for one, other in zip(found[EQUAL], found[EVEN], strict=True)]}


def answer(found: Estimate) -> str:
    """What the interval of a contrast says: ``ABOVE``, ``BELOW``, ``SMALL`` or ``UNDECIDED``."""
    if found.low95 > 0:
        return ABOVE
    if found.high95 < 0:
        return BELOW
    return SMALL if found.high95 < WORTH_HAVING else UNDECIDED


#: How the plan reads each answer of ``R - E``, and what it does next.
WIDTHS_ROWS = {
    ABOVE: ("the even split is better from the start, on both datasets",
            "the user decides whether it is worth the extra computation, and whether better widths deserve a plan"),
    BELOW: ("the gain of CIFAR-10 does not carry over", "equal shares stay the default"),
    SMALL: ("the even split is not better by 0.4 or more", "equal shares stay the default"),
    UNDECIDED: ("undecided", "no seeds are added; the user decides"),
}


def growing_row(answers: Mapping[str, str]) -> dict[str, Any]:
    """The first row of the plan's table on growing that applies.

    Returns
    -------
    dict[str, Any]
        ``answer`` (``ABOVE``, ``SMALL_MEAN`` or ``UNDECIDED``), its ``reading`` and the ``next`` step. An interval
        of the mean that lies below 0 excludes a gain, and is read as small. The reading names every difference that is
        entirely below 0, which changes no row
    """
    costs = [place for name, place in (*PLACES.items(), (MEAN, "on average")) if answers[name] == BELOW]
    harm = f"; it costs accuracy {' and '.join(costs)}" if costs else ""
    if ABOVE in (answers[name] for name in GROWING):
        led = [name for name in CONTROLS if answers[name] == ABOVE]
        where = " and ".join(f"{PLACES[name]}, {name}" for name in led) if led else (
            "only the mean over both widths is above 0")
        controls = " and ".join(CONTROLS[name] for name in led or CONTROLS)
        return {"answer": ABOVE, "reading": f"growing with random channels helps on CIFAR-100 ({where}){harm}",
                "next": f"the control {controls}, 10 runs each: is it growing, or the restarts and starting values?"}
    if answers[MEAN] in (SMALL, BELOW):
        missed = "" if all(answers[name] == BELOW for name in CONTROLS) else (
            "; a gain at one of the widths can be missed, see both differences")
        return {"answer": SMALL_MEAN, "reading": f"this way of growing does not gain 0.4 or more on average{harm}",
                "next": "stopping is recommended: no more tests of growing as a way to higher accuracy in this "
                        f"setting{missed}"}
    return {"answer": UNDECIDED, "reading": f"undecided{harm}", "next": "no seeds are added; the user decides"}


def decide(values: Values) -> dict[str, Any]:
    """Apply both rules to the primary readout: the ``answers`` by contrast, and the rows ``widths`` and ``growing``."""
    answers = {name: answer(estimate(per_seed)) for name, per_seed in contrasts(values).items()}
    reading, following = WIDTHS_ROWS[answers[WIDTHS]]
    return {"answers": answers, "growing": growing_row(answers),
            "widths": {"answer": answers[WIDTHS], "reading": reading, "next": following}}


def spreads(values: Values) -> dict[str, float]:
    """Standard deviations between seeds of the two contrasts that the check of the spread reads."""
    found = contrasts(values)
    return {name: statistics.stdev(found[name]) for name in (WIDTHS, MEAN)}


def too_wide(values: Values) -> list[str]:
    """The contrasts because of which the user is asked about seeds 10-19: none if these seeds are there already."""
    if len(values[ARMS[0]]) > len(KNOWN_SEEDS):
        return []
    return [name for name, spread in spreads(values).items() if spread > SPREAD_LIMIT]


def spread_report(values: Values) -> str:
    """The check of the spread as text: no accuracy, no difference and no sign of one."""
    lines = [f"standard deviation between seeds, {name}: {spread:.3f} points"
             for name, spread in spreads(values).items()]
    if len(values[ARMS[0]]) > len(KNOWN_SEEDS):
        return "\n".join([*lines, "seeds 10-19 are in: go on with the analysis"])
    wide = too_wide(values)
    return "\n".join([*lines, f"standard deviation above {SPREAD_LIMIT}: {', '.join(wide)}: ask the user once about "
                              "seeds 10-19" if wide else f"none above {SPREAD_LIMIT}: go on with these seeds"])


# ---------------------------------------------------------------------------
# Saved outputs
# ---------------------------------------------------------------------------


def label_file(root: Path) -> np.ndarray:
    """The fine labels of the test images, read without the harness.

    Raises
    ------
    ValueError
        if the file is not the published one
    """
    content = (root / "cifar-100-python" / "test").read_bytes()
    if hashlib.md5(content).hexdigest() != TEST_MD5:
        raise ValueError(f"{root}: not the published test file of CIFAR-100")
    return np.asarray(pickle.loads(content, encoding="bytes")[b"fine_labels"])


def output_losses(outputs: np.ndarray, labels: np.ndarray, factor: float = 1.0) -> np.ndarray:
    """Cross-entropy of every image, from the outputs times ``factor``."""
    scaled = factor * outputs.astype(np.float64)
    scaled -= scaled.max(axis=1, keepdims=True)
    return np.log(np.exp(scaled).sum(axis=1)) - scaled[np.arange(len(labels)), labels]


def best_factor(outputs: np.ndarray, labels: np.ndarray) -> float:
    """The factor on the outputs (1 over the temperature) that gives the lowest mean cross-entropy.

    The loss is convex in the factor, so its slope, the mean output under the network's own probabilities minus that of
    the right class, changes sign once.
    """
    values = outputs.astype(np.float64)
    right = values[np.arange(len(labels)), labels].mean()
    low, high = FACTORS
    for _halving in range(HALVINGS):
        middle = (low + high) / 2
        scaled = middle * values
        weights = np.exp(scaled - scaled.max(axis=1, keepdims=True))
        slope = ((weights * values).sum(axis=1) / weights.sum(axis=1)).mean() - right
        low, high = (low, middle) if slope > 0 else (middle, high)
    return (low + high) / 2


def corrected_loss(outputs: np.ndarray, labels: np.ndarray) -> float:
    """Test loss after a correction for overconfidence: one factor on the outputs, fitted on every other image and read
    on the images between them, then the reverse.
    """
    halves = (slice(0, None, 2), slice(1, None, 2))
    return statistics.fmean(
        float(output_losses(outputs[read], labels[read], best_factor(outputs[fit], labels[fit])).mean())
        for fit, read in (halves, halves[::-1]))


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def arm_of(run: Run) -> str | None:
    """The arm of a new run, from its follow-up index and seed (None: in none of them)."""
    return arm_in(run, NEW)


def seeds_of(runs: Runs) -> list[int]:
    """The seeds that every arm has: the first ten, or all twenty.

    Raises
    ------
    ValueError
        if the arms have other seeds
    """
    found = {arm: sorted(runs[arm]) for arm in ARMS}
    seeds = found[ARMS[0]]
    if any(other != seeds for other in found.values()) or seeds not in (
            list(KNOWN_SEEDS), [*KNOWN_SEEDS, *ADDED_SEEDS]):
        raise ValueError(f"the arms do not have seeds 0-9, or 0-19: {found}")
    return seeds


def accuracies(runs: Runs) -> dict[str, list[float]]:
    """Final test accuracy, in points, by arm and in the order of the seeds."""
    return {arm: [100 * runs[arm][seed]["final_test"]["accuracy"] for seed in seeds_of(runs)] for arm in ARMS}


def run_readouts(run: Run, folder: Path, labels: np.ndarray) -> dict[str, float]:
    """Everything that is read from a run whose saved test outputs are in ``folder``, by name. The first is primary."""
    outputs = np.load(folder / run["test_outputs"], allow_pickle=False)
    return {
        "final test accuracy, points": 100 * run["final_test"]["accuracy"],
        "final test accuracy with recalibrated BatchNorm, points":
            100 * run["final_ablation"]["reference"]["recalibrated_accuracy"],
        "accuracy on the plain training images, points": 100 * run["final_train"]["accuracy"],
        "final test loss": run["final_test"]["loss"],
        "final test loss, corrected for overconfidence": corrected_loss(outputs, labels),
        "minutes of training per run": sum(epoch["seconds"] for epoch in run["epochs"]) / 60,
        "minutes per run, with the measurements at the end (more of them for the grown arms)": run["seconds"] / 60,
    }


def readouts(runs: Runs, folder: Path, labels: np.ndarray) -> dict[str, dict[str, list[float]]]:
    """Everything that is read from the runs, by name, then by arm and in the order of the seeds."""
    seeds = seeds_of(runs)
    found = {arm: [run_readouts(runs[arm][seed], folder, labels) for seed in seeds] for arm in ARMS}
    return {name: {arm: [run[name] for run in found[arm]] for arm in ARMS} for name in found[ARMS[0]][0]}


def analyse(runs: Runs, folder: Path, labels: np.ndarray) -> dict[str, Any]:
    """Apply the rules and read what stands beside them. ``folder`` holds the saved test outputs."""
    values = readouts(runs, folder, labels)
    primary = next(iter(values.values()))
    computation = {arm: statistics.fmean(width_analysis.multiply_adds(run["hidden_widths"]) for run in
                                         runs[arm].values()) / 1e6 for arm in (ARMS[0], ARMS[2])}
    return decide(primary) | {
        "seeds": seeds_of(runs), "spreads": spreads(primary), "values": values,
        "contrasts": {name: {contrast: described(found) for contrast, found in contrasts(by_arm).items()}
                      for name, by_arm in values.items()},
        "million multiply-adds of the hidden layers": computation,
    }


def report(result: Mapping[str, Any]) -> str:
    """The analysis as text."""
    primary, answers = next(iter(result["contrasts"].values())), result["answers"]
    wide = [name for name, spread in result["spreads"].items() if spread > SPREAD_LIMIT]
    lines = [HEALTH_NOTE, f"seeds {result['seeds'][0]}-{result['seeds'][-1]}, final test accuracy, points"]
    for question, names in (("widths", (WIDTHS,)), ("growing", GROWING)):
        row = result[question]
        lines += ["", f"{question}: {row['answer']}", f"  reading: {row['reading']}", f"  next: {row['next']}"]
        lines += [f"  {name}: {answers[name]} ({shown(primary[name])})" for name in names]
    lines += ["", f"beside the widths, no verdict: {WIDTHS_GROWN} {shown(primary[WIDTHS_GROWN])}"]
    lines += [f"standard deviation above {SPREAD_LIMIT}: {', '.join(wide)}"] if wide else []
    computation = result["million multiply-adds of the hidden layers"]
    lines += ["limits:",
              f"  R's hidden layers compute {computation['R'] / computation['E']:.1f} times as much as E's",
              "  growing includes its restarts of Adam and its starting values",
              "  one network, one optimizer, 50 epochs"]
    for name, by_contrast in result["contrasts"].items():
        lines += ["", name] + [f"  {contrast}: {shown(entry)}" for contrast, entry in by_contrast.items()]
        lines.append("  means: " + ", ".join(
            f"{arm} {statistics.fmean(values):.4f}" for arm, values in result["values"][name].items()))
    name, values = next(iter(result["values"].items()))
    lines += ["", f"{name}, by seed"]
    return "\n".join(lines + [f"  {arm}: " + " ".join(f"{value:.2f}" for value in found)
                              for arm, found in values.items()])


def main(argv: Sequence[str] | None = None) -> int:
    """Print the check of the spread, or the analysis, and write the latter if asked to.

    Returns
    -------
    int
        ``ASK`` if the user must be asked about seeds 10-19 before any result is opened, else 0
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", type=Path)
    parser.add_argument("--spread-only", action="store_true", help="print two standard deviations and no accuracy")
    parser.add_argument("--cifar100", type=Path, default=None, help="the folder that holds cifar-100-python")
    parser.add_argument("--ten-seeds", action="store_true",
                        help="the user was asked about seeds 10-19 and goes on with ten")
    parser.add_argument("--output", type=Path, default=None)
    arguments = parser.parse_args(argv)
    if arguments.spread_only and (arguments.cifar100, arguments.output, arguments.ten_seeds) != (None, None, False):
        parser.error("--spread-only reads and writes nothing else")
    if not arguments.spread_only and arguments.cifar100 is None:
        parser.error("the analysis needs --cifar100")
    runs = group_runs(arguments.runs, NEW)
    if arguments.ten_seeds and len(seeds_of(runs)) > len(KNOWN_SEEDS):
        parser.error("--ten-seeds, but seeds 10-19 are in the folder")
    ask = bool(too_wide(accuracies(runs))) and not arguments.ten_seeds
    if arguments.spread_only or ask:
        print(f"{HEALTH_NOTE}\n{spread_report(accuracies(runs))}")
        return ASK if ask else 0
    result = analyse(runs, arguments.runs, label_file(arguments.cifar100))
    print(report(result))
    if arguments.output is not None:
        arguments.output.write_text(json.dumps(plain(result), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
