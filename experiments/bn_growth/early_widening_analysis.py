"""Analysis of the early-widening runs (follow-up indices 599-622), fixed before any of them ran.

Usage::

    python early_widening_analysis.py RUNS EARLY_BLOCK_RUNS FIXED_WIDTH_RUNS LATE_CHANNEL_RUNS [--output FILE.json]

The arguments are folders. Apply it once, after ``early_widening_health.py`` passed on every record. ``B`` starts with
the first channels of every block and widens after epochs 9-20; it ends below ``E``, the same network with every
channel from the start and without restarts of Adam. The new arms have B's start and restarts (seeds 0-9 each):

* ``ER``: every channel from the start, so it differs from E by the restarts (and by another draw of five tensors);
* ``BW``: the later channels of a block all at once, after epochs 3, 4, 7 and 8.

B is known for seeds 0-5 (581-586) and new for seeds 6-9 (619-622). The unit is the seed and the readout is the test
accuracy after the last epoch, in points. Each contrast of ``RULED`` is *above 0* if its whole 95% interval is, *small*
if it is not and its upper end is below ``WORTH_HAVING``, and *unclear* otherwise. An interval entirely below 0 is
small, and is reported as such. The first row that applies (``row_of``) says how to read them.

In every row, later growth experiments open all blocks from the start and take the dates of BW or of B, whichever has
the higher mean. The restarts are read separately, from ``E - ER``. Everything else that is printed is descriptive and
replaces no verdict.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import procedure_analysis
from branch_analysis import Estimate, estimate
from early_blocks_analysis import by_seed, lost_without_later
from opening_analysis import lost_without, plain, sequences
from procedure_analysis import described, shown

Run = Mapping[str, Any]
#: Runs by arm, then by seed.
Runs = Mapping[str, Mapping[int, Run]]
#: Values of one readout: arm, then one number per seed.
Values = Mapping[str, Sequence[float]]


class Group(NamedTuple):
    """Runs of one arm with consecutive follow-up indices and seeds."""

    first_index: int
    arm: str
    seeds: range


NEW = (Group(599, "ER", range(10)), Group(609, "BW", range(10)), Group(619, "B", range(6, 10)))
#: The finished runs that are read, by the folder that holds them.
FINISHED = {
    "early blocks": (Group(581, "B", range(6)), Group(587, "W", range(6))),
    "fixed widths": (Group(508, "E", range(10)),),
    "late channels": (Group(574, "GD", range(6)),),
}
SEEDS = tuple(range(10))
#: The arms that the rules compare, on every seed.
ARMS = ("E", "ER", "BW", "B")
#: Finished arms of the seeds ``KNOWN_SEEDS`` only, which no rule reads.
CONTEXT = ("W", "GD")
KNOWN_SEEDS, NEW_SEEDS = tuple(range(6)), tuple(range(6, 10))
#: Smallest difference, in points, that is worth having.
WORTH_HAVING = 0.3
ABOVE, SMALL, UNCLEAR = "above 0", "small", "unclear"
#: The contrasts that the rules read.
COST, GAIN, REST, RESTARTS = "ER - B", "BW - B", "ER - BW", "E - ER"
RULED = (COST, GAIN, REST, RESTARTS)
#: Whether the gains of early blocks and of early widening add up: far too noisy for a test.
ADDITIVITY = "BW - (B + W - GD)"
#: Numbers of last epochs whose mean accuracy is read.
LAST = (3, 5)


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def differences(first: Sequence[float], second: Sequence[float]) -> list[float]:
    """The differences between two arms, seed by seed."""
    return [one - other for one, other in zip(first, second, strict=True)]


def contrasts(values: Values) -> dict[str, list[float]]:
    """Every difference between the arms of the rules, per seed. The first four are those that the rules read."""
    pairs = (("ER", "B"), ("BW", "B"), ("ER", "BW"), ("E", "ER"), ("E", "B"), ("E", "BW"))
    return {f"{first} - {second}": differences(values[first], values[second]) for first, second in pairs}


def answer(found: Estimate) -> str:
    """What the interval of a contrast says: ``ABOVE``, ``SMALL`` or ``UNCLEAR``."""
    if found.low95 > 0:
        return ABOVE
    return SMALL if found.high95 < WORTH_HAVING else UNCLEAR


def row_of(answers: Mapping[str, str]) -> int:
    """The first row of the plan's table that applies, from the answers of the contrasts."""
    if answers[GAIN] == ABOVE:
        return 1 if answers[REST] == SMALL else 2
    if answers[REST] == ABOVE:
        return 3
    if answers[COST] == SMALL:
        return 4
    return 5 if answers[COST] == ABOVE else 6


def reading(row: int, gain: str) -> str:
    """How the plan reads a row. ``gain`` is the answer of ``BW - B``."""
    return {
        1: "early widening helps, and less than 0.3 points of the cost of late widening remain",
        2: "early widening helps; how much of the cost remains is read from ER - BW",
        3: "channels that come after the start cost accuracy even by epoch 8; " + (
            "widening by epoch 8 instead of 20 gains less than 0.3 points" if gain == SMALL else
            "what widening by epoch 8 instead of 20 gains stays open"),
        4: "with early blocks, late widening costs less than 0.3 points",
        5: "late widening costs accuracy; " + (
            "early widening saves less than 0.3 points of it" if gain == SMALL else
            "how much of it early widening saves stays open"),
        6: "undecided",
    }[row]


def dates_to_use(values: Values, gain: Estimate) -> dict[str, Any]:
    """The arm whose dates later growth experiments take, and whether ``BW - B`` proves the choice."""
    chosen = "BW" if statistics.fmean(values["BW"]) > statistics.fmean(values["B"]) else "B"
    return {"dates of": chosen, "proven": gain.low95 > 0 if chosen == "BW" else gain.high95 < 0}


def decide(values: Values) -> dict[str, Any]:
    """Apply the rules to the primary readout.

    Returns
    -------
    dict[str, Any]
        ``answers`` and ``entirely below 0`` by contrast, ``row`` (of the plan's table), its ``reading``, the dates
        to use (``dates_to_use``) and whether later runs ``keep Adam's state``
    """
    found = {name: estimate(per_seed) for name, per_seed in contrasts(values).items() if name in RULED}
    answers = {name: answer(found[name]) for name in RULED}
    row = row_of(answers)
    return {
        "answers": answers, "entirely below 0": {name: found[name].high95 < 0 for name in RULED}, "row": row,
        "reading": reading(row, answers[GAIN]), "later experiments": dates_to_use(values, found[GAIN]),
        "keep Adam's state": answers[RESTARTS] == ABOVE,
    }


# ---------------------------------------------------------------------------
# Descriptions
# ---------------------------------------------------------------------------


def readouts() -> dict[str, Callable[[Run], float]]:
    """What is read from a run, by name. The first one is primary."""
    def mean_of_last(count: int) -> Callable[[Run], float]:
        return lambda run: statistics.fmean(100 * epoch["test_accuracy"] for epoch in run["epochs"][-count:])

    return procedure_analysis.readouts() | {
        f"mean test accuracy of the last {count} epochs, points": mean_of_last(count) for count in LAST}


def analyse(runs: Runs) -> dict[str, Any]:
    """Apply the rules to the runs of each arm by seed (``ARMS`` and ``CONTEXT``).

    Raises
    ------
    ValueError
        if an arm does not hold exactly the planned seeds
    """
    for arm in (*ARMS, *CONTEXT):
        planned = SEEDS if arm in ARMS else KNOWN_SEEDS
        if sorted(runs[arm]) != list(planned):
            raise ValueError(f"arm {arm}: seeds {sorted(runs[arm])}, planned {list(planned)}")
    result: dict[str, Any] = {"values": {}, "contrasts": {}}
    for name, read in readouts().items():
        values = {arm: [read(run) for _seed, run in sorted(runs[arm].items())] for arm in (*ARMS, *CONTEXT)}
        result["values"][name] = values
        result["contrasts"][name] = {contrast: described(found) for contrast, found in contrasts(values).items()}
    primary = next(iter(result["values"].values()))
    result |= decide(primary)
    result["contrasts by seeds"] = {
        f"seeds {seeds[0]}-{seeds[-1]}": {
            contrast: described([found[seed] for seed in seeds]) for contrast, found in contrasts(primary).items()}
        for seeds in (KNOWN_SEEDS, NEW_SEEDS)}
    known = {arm: [primary[arm][seed] for seed in KNOWN_SEEDS] for arm in ("BW", "B", *CONTEXT)}
    sums = [early + whole - late for early, whole, late in zip(known["B"], known["W"], known["GD"], strict=True)]
    result["additivity"] = described(differences(known["BW"], sums))
    result["lost without an event's channels"] = {arm: lost_without(runs[arm]) for arm in ("ER", "BW", "B")}
    result["lost without the later channels"] = {arm: lost_without_later(runs[arm]) for arm in ("ER", "BW", "B")}
    result["blocks"] = {arm: sequences(runs[arm]) for arm in ("ER", "BW", "B")}
    return result


def report(result: Mapping[str, Any]) -> str:
    """The analysis as text."""
    later, primary_contrasts = result["later experiments"], next(iter(result["contrasts"].values()))
    beside = {name: f"{name}: {shown(primary_contrasts[name])}" for name in (GAIN, RESTARTS)}
    lines = [f"{name}: {found}" + (", entirely below 0" if result["entirely below 0"][name] else "")
             for name, found in result["answers"].items()]
    lines += [
        f"row {result['row']}: {result['reading']}",
        f"later growth experiments: all blocks from the start, the dates of {later['dates of']} "
        f"({'proven' if later['proven'] else 'unproven'}; {beside[GAIN]})",
        "restarts of Adam: " + ("they cost accuracy in a network that is wide from the start; TINY's later runs keep "
                                "Adam's state, unproven for grown networks" if result["keep Adam's state"] else
                                "they stay") + f" ({beside[RESTARTS]})",
        "'small' is not zero: it only means less than 0.3 points, and the loss of B on seeds 0-5 was 0.35",
    ]
    for name, by_contrast in result["contrasts"].items():
        lines += ["", name]
        lines += [f"  {contrast}: {shown(entry)}" for contrast, entry in by_contrast.items()]
        lines.append("  means: " + ", ".join(
            f"{arm} {statistics.fmean(values):.4f}" for arm, values in result["values"][name].items()))
    primary, values = next(iter(result["values"].items()))
    lines += ["", f"{primary}, by seed (W and GD: seeds 0-5 only, also in the means above)"]
    lines += [f"  {arm}: " + " ".join(f"{value:.2f}" for value in values[arm]) for arm in values]
    for seeds, by_contrast in result["contrasts by seeds"].items():
        lines += ["", f"{primary}, {seeds} only"]
        lines += [f"  {contrast}: {shown(entry)}" for contrast, entry in by_contrast.items()]
    lines += ["", "do the gains of early blocks and of early widening add up? Seeds 0-5, too noisy for a test",
              f"  {ADDITIVITY}: {shown(result['additivity'])}"]
    lines += ["", "blocks of the events"]
    lines += [f"  {arm}, {seeds}: " + " ".join(blocks) for arm, found in result["blocks"].items()
              for seeds, blocks in found.items()]
    lines += ["", "accuracy lost at the end without the channels of each event, points, means over seeds (each of the "
              "last four of BW is all the later channels of a block)"]
    lines += [f"  {arm}: " + " ".join(f"{value:+.2f}" for value in lost)
              for arm, lost in result["lost without an event's channels"].items()]
    lines += ["", "accuracy lost at the end without all the later channels, points, means over seeds"]
    lines += [f"  {arm}: {lost:+.2f}" for arm, lost in result["lost without the later channels"].items()]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def arm_of(run: Run, groups: Sequence[Group] = NEW) -> str | None:
    """The arm of a run, from its follow-up index and seed (None: in none of the groups)."""
    index, seed = run["config"]["followup_index"], run["config"]["seed"]
    return next((group.arm for group in groups
                 if seed in group.seeds and index == group.first_index + seed - group.seeds[0]), None)


def group_runs(folder: Path, groups: Sequence[Group]) -> dict[str, dict[int, Run]]:
    """The runs of some groups in a folder, by arm and seed.

    Raises
    ------
    ValueError
        if one of them did not finish, or two have the same arm and seed
    """
    return by_seed(folder, tuple(dict.fromkeys(group.arm for group in groups)), lambda run: arm_of(run, groups))


def finished_runs(early_blocks: Path, fixed: Path, late: Path | None = None) -> dict[str, dict[int, Run]]:
    """The finished runs that the new ones are compared with, by arm and seed. Without ``late``, GD is left out.

    Raises
    ------
    ValueError
        if one of them is missing or did not finish
    """
    folders = {"early blocks": early_blocks, "fixed widths": fixed} | ({} if late is None else {"late channels": late})
    result: dict[str, dict[int, Run]] = {}
    for name, folder in folders.items():
        found = group_runs(folder, FINISHED[name])
        missing = [f"{group.arm} seed {seed}" for group in FINISHED[name] for seed in group.seeds
                   if seed not in found[group.arm]]
        if missing:
            raise ValueError(f"missing: {', '.join(missing)}")
        result |= found
    return result


def load(folder: Path, early_blocks: Path, fixed: Path, late: Path) -> dict[str, dict[int, Run]]:
    """The runs of every arm, by arm and seed: B's finished runs and its new ones together."""
    new, finished = group_runs(folder, NEW), finished_runs(early_blocks, fixed, late)
    return finished | new | {"B": finished["B"] | new["B"]}


def main(argv: Sequence[str] | None = None) -> int:
    """Print the analysis, and write it if asked to.

    Returns
    -------
    int
        exit code
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ("runs", "early_blocks", "fixed", "late"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--output", type=Path, default=None)
    arguments = parser.parse_args(argv)
    result = analyse(load(arguments.runs, arguments.early_blocks, arguments.fixed, arguments.late))
    print(report(result))
    if arguments.output is not None:
        arguments.output.write_text(json.dumps(plain(result), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
