"""Analysis of the runs with TINY's widths (follow-up indices 623-652), fixed before any of them ran.

Usage::

    python tiny_widths_analysis.py RUNS FIXED_WIDTH_RUNS EARLY_WIDENING_RUNS EARLY_BLOCK_RUNS [--output FILE.json]

The arguments are folders. Apply it once, after ``tiny_widths_health.py`` passed on every record. All networks end with
the hidden parameters of ``E``, the network of equal shares, to within one channel or its rounding (seeds 0-9):

* ``TG``: TINY grows it from the first channels of ``BW``, by epoch 8, and chooses the blocks;
* ``P``: TG's final widths, trained from the start;
* ``R``: the same growth steps shared evenly over the blocks, trained from the start.

``BW`` grows random channels at the same dates to E's widths. ``N`` keeps the first channels only (seeds 0-5). The unit
is the seed and the readout is the test accuracy after the last epoch, in points. A contrast of ``RULED`` is *above 0*
or *below 0* if its whole 95% interval is, *small* if it is neither and its upper end is below ``WORTH_HAVING``, and
*unclear* otherwise. The first row that applies (``row_of``) says how to read the first two; ``P - R`` and ``R - E``
are read whatever the row. Everything else that is printed is descriptive and replaces no verdict.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import width_analysis
from branch_analysis import Estimate, estimate
from early_widening_analysis import Group, Run, Runs, Values, differences, group_runs, readouts
from opening_analysis import plain
from procedure_analysis import described, shown

SEEDS, KNOWN_SEEDS = tuple(range(10)), tuple(range(6))
NEW = (Group(623, "TG", range(10)), Group(633, "P", range(10)), Group(643, "R", range(10)))
#: The first epochs of finished runs, repeated: follow-up index, and the index of the finished run.
REPEATS = {653: 537, 654: 508, 655: 609}
#: The finished runs that are read, by the folder that holds them.
FINISHED = {
    "fixed widths": Group(508, "E", range(10)), "early widening": Group(609, "BW", range(10)),
    "early blocks": Group(593, "N", range(6)),
}
#: The arms of every seed, and the one of ``KNOWN_SEEDS`` only, which no rule reads.
ARMS, CONTEXT = ("TG", "P", "R", "E", "BW"), "N"
#: Smallest difference, in points, that is worth having.
WORTH_HAVING = 0.3
#: Ratio of the computation of P to that of R above which a gain of P may come from it.
MORE_COMPUTATION = 1.2
ABOVE, BELOW, SMALL, UNCLEAR = "above 0", "below 0", "small", "unclear"
#: The contrasts that the rules read.
GROWN, WIDTHS, CHOICE, SPLIT = "TG - BW", "P - E", "P - R", "R - E"
RULED = (GROWN, WIDTHS, CHOICE, SPLIT)
#: What growing costs, for TINY's channels and for random ones, and the gains over the start that never widens.
COST, RANDOM_COST = "TG - P", "BW - E"
OVER_START = ("TG - N", "P - N")
#: Epochs after the last growth and restart, whose training time is read.
TIMED_EPOCHS = slice(20, 50)
#: Residual blocks.
BLOCKS = 8


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def contrasts(values: Values) -> dict[str, list[float]]:
    """Every difference between two arms, per seed. The first four are those that the rules read."""
    result = {}
    for name in (*RULED, COST, RANDOM_COST, *OVER_START):
        first, second = (values[arm] for arm in name.split(" - "))
        count = min(len(first), len(second))
        result[name] = differences(first[:count], second[:count])
    return result


def answer(found: Estimate) -> str:
    """What the interval of a contrast says: ``ABOVE``, ``BELOW``, ``SMALL`` or ``UNCLEAR``."""
    if found.low95 > 0:
        return ABOVE
    if found.high95 < 0:
        return BELOW
    return SMALL if found.high95 < WORTH_HAVING else UNCLEAR


def row_of(answers: Mapping[str, str]) -> int:
    """The first row of the plan's table that applies, from the answers of the contrasts."""
    if answers[GROWN] == ABOVE:
        return 1
    if answers[WIDTHS] == ABOVE:
        return 2
    return 3 if {answers[GROWN], answers[WIDTHS]} <= {SMALL, BELOW} else 4


def reading(row: int, answers: Mapping[str, str]) -> str:
    """How the plan reads a row, with what the other answers add to it."""
    if row == 1:
        reason = {ABOVE: "the widths are a reason", UNCLEAR: "whether the widths are a reason stays open"}.get(
            answers[WIDTHS], "the gain comes from TINY's growth step, not from the widths")
        return f"TINY's grown network beats BW; {reason}"
    if row == 2:
        lost = "growing loses the gain" if answers[COST] == BELOW else "it is not shown that growing loses the gain"
        return f"the widths are better, but the grown network is not shown to keep the gain; {lost}"
    return "widths chosen this way are not worth having" if row == 3 else "undecided"


def next_step(row: int, answers: Mapping[str, str]) -> str:
    """What the plan does next."""
    even = answers[CHOICE] in (SMALL, BELOW)
    if row == 1:
        return "keep TINY's step; " + (
            "do not keep its choice of blocks: the next plan grows the even split" if even else
            "keep its choice of blocks")
    if row == 2:
        return ("the next plan grows the even split with random channels at BW's dates" if even else
                "the next plan is about TINY's growth step")
    stay = split_reading(ABOVE) if answers[SPLIT] == ABOVE else "equal shares stay"
    return f"stop choosing blocks by this rule; {stay}" if row == 3 else f"{stay}; no seeds are added"


def choice_reading(found: str, computation: float) -> str:
    """What ``P - R`` says of TINY's choice. ``computation`` is that of P, over that of R."""
    if found == ABOVE:
        return "TINY's choice is better than an even split" + (
            f"; P computes {computation:.2f} times as much, so the gain may come from that, and the user decides on "
            "one more control" if computation > MORE_COMPUTATION else "")
    return "not decided" if found == UNCLEAR else "the score adds nothing worth having to an even split"


def split_reading(found: str) -> str:
    """What ``R - E`` says of equal shares, whatever the row."""
    return ("equal shares are not the best widths; the user decides whether the gain is worth the computation"
            if found == ABOVE else "it is not shown to beat equal shares")


def decide(values: Values, computation: float) -> dict[str, Any]:
    """Apply the rules to the primary readout.

    ``computation`` is the mean over seeds of P's multiply-adds over R's.

    Returns
    -------
    dict[str, Any]
        ``answers`` by contrast, ``row`` (of the plan's table), its ``reading``, the ``next`` step, what ``P - R`` says
        of TINY's ``choice of blocks``, and what ``R - E`` says of the ``even split``
    """
    per_seed = contrasts(values)
    answers = {name: answer(estimate(per_seed[name])) for name in (*RULED, COST)}
    row = row_of(answers)
    return {"answers": answers, "row": row, "reading": reading(row, answers), "next": next_step(row, answers),
            "choice of blocks": choice_reading(answers[CHOICE], computation),
            "even split": split_reading(answers[SPLIT])}


# ---------------------------------------------------------------------------
# Descriptions
# ---------------------------------------------------------------------------


def widths_of(run: Run) -> list[int]:
    """The hidden widths at the end of a run, whether it grew or not."""
    return list(run["final_widths"] if "final_widths" in run else run["open_channels"] if "open_channels" in run
                else run["hidden_widths"])


def choices(runs: Mapping[int, Run]) -> dict[str, Any]:
    """Which blocks TINY's steps chose, and how often the whole score would have chosen another one."""
    found = [event["equal_cost"] for run in runs.values() for event in run["growth"]]
    def per_block(score: str) -> list[int]:
        counts = Counter(choice["choices"][score] for choice in found)
        return [counts[block] for block in range(BLOCKS)]

    return {
        "steps per block": per_block("neurons"), "steps per block by the whole score": per_block("score"),
        "steps": len(found), "both agree": sum(len(set(choice["choices"].values())) == 1 for choice in found),
        "sequences": {seed: "".join(str(event["layer_index"]) for event in run["growth"])
                      for seed, run in sorted(runs.items())},
    }


def analyse(runs: Runs) -> dict[str, Any]:
    """Apply the rules to the runs of each arm by seed (``ARMS`` and ``CONTEXT``).

    Raises
    ------
    ValueError
        if an arm does not hold exactly the planned seeds
    """
    for arm in (*ARMS, CONTEXT):
        planned = SEEDS if arm in ARMS else KNOWN_SEEDS
        if sorted(runs[arm]) != list(planned):
            raise ValueError(f"arm {arm}: seeds {sorted(runs[arm])}, planned {list(planned)}")
    ordered = {arm: [run for _seed, run in sorted(runs[arm].items())] for arm in (*ARMS, CONTEXT)}
    result: dict[str, Any] = {"values": {}, "contrasts": {}}
    for name, read in readouts().items():
        values = {arm: [read(run) for run in found] for arm, found in ordered.items()}
        result["values"][name] = values
        result["contrasts"][name] = {contrast: described(found) for contrast, found in contrasts(values).items()}
    work = {arm: [width_analysis.multiply_adds(widths_of(run)) / 1e6 for run in found]
            for arm, found in ordered.items()}
    ratio = statistics.fmean(ours / theirs for ours, theirs in zip(work["P"], work["R"], strict=True))
    result |= decide(next(iter(result["values"].values())), ratio)
    result["computation of P over R"] = ratio
    result["million multiply-adds"] = work
    result["hidden parameters"] = {arm: [width_analysis.parameters(widths_of(run)) - width_analysis.EMPTY_PARAMETERS
                                         for run in found] for arm, found in ordered.items()}
    result["seconds per epoch"] = {
        arm: statistics.fmean(statistics.median(epoch["seconds"] for epoch in run["epochs"][TIMED_EPOCHS])
                              for run in found) for arm, found in ordered.items()}
    result["widths"] = {arm: [widths_of(run) for run in ordered[arm]] for arm in ("TG", "R", "E")}
    result["choices"] = choices(runs["TG"])
    return result


def report(result: Mapping[str, Any]) -> str:
    """The analysis as text."""
    primary = next(iter(result["contrasts"].values()))
    lines = [f"{name}: {result['answers'][name]} ({shown(primary[name])})" for name in RULED]
    lines += [f"row {result['row']}: {result['reading']}", f"next: {result['next']}",
              f"TINY's choice of blocks: {result['choice of blocks']}", f"the even split: {result['even split']}",
              f"what growing costs: {COST} {shown(primary[COST])}, next to {RANDOM_COST} {shown(primary[RANDOM_COST])}",
              "'small' is not zero: it only means less than 0.3 points"]
    for name, by_contrast in result["contrasts"].items():
        lines += ["", name + f" ({', '.join(OVER_START)}: seeds 0-5 only)"]
        lines += [f"  {contrast}: {shown(entry)}" for contrast, entry in by_contrast.items()]
        lines.append("  means: " + ", ".join(
            f"{arm} {statistics.fmean(values):.4f}" for arm, values in result["values"][name].items()))
    name, values = next(iter(result["values"].items()))
    lines += ["", f"{name}, by seed (N: seeds 0-5 only, also in the means above)"]
    lines += [f"  {arm}: " + " ".join(f"{value:.2f}" for value in found) for arm, found in values.items()]
    lines += ["", "means over seeds: million hidden parameters, million multiply-adds of the hidden layers per image, "
              "seconds per epoch (runs on several nodes; N trains E's full widths with closed channels, so its seconds "
              "are not those of a thin network)"]
    lines += [f"  {arm}: {statistics.fmean(result['hidden parameters'][arm]) / 1e6:.3f}, "
              f"{statistics.fmean(result['million multiply-adds'][arm]):.0f}, {result['seconds per epoch'][arm]:.1f}"
              for arm in values]
    lines.append(f"  P computes {result['computation of P over R']:.2f} times as much as R")
    lines += ["", "final widths by seed (blocks 0 of the stages, then blocks 1)"]
    lines += [f"  {arm}: " + "  ".join(",".join(map(str, widths)) for widths in found)
              for arm, found in result["widths"].items()]
    chosen = result["choices"]
    lines += ["", f"TINY's {chosen['steps']} growth steps, by block",
              f"  chosen (new channels): {chosen['steps per block']}",
              f"  what the whole score would choose: {chosen['steps per block by the whole score']}; "
              f"both agree at {chosen['both agree']} steps"]
    lines += [f"  seed {seed}: {sequence}" for seed, sequence in chosen["sequences"].items()]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def arm_of(run: Run) -> str | None:
    """The arm of a new run, from its follow-up index and seed (None: in none of them)."""
    index, seed = run["config"]["followup_index"], run["config"]["seed"]
    return next((group.arm for group in NEW if seed in group.seeds and index == group.first_index + seed), None)


def finished_runs(**folders: Path) -> dict[str, dict[int, Run]]:
    """The finished runs in some folders of ``FINISHED`` (named with underscores), by arm and seed.

    Raises
    ------
    ValueError
        if one of them is missing or did not finish
    """
    result: dict[str, dict[int, Run]] = {}
    for name, folder in folders.items():
        group = FINISHED[name.replace("_", " ")]
        found = group_runs(folder, (group,))
        missing = [seed for seed in group.seeds if seed not in found[group.arm]]
        if missing:
            raise ValueError(f"missing: {group.arm} of seeds {missing}")
        result |= found
    return result


def load(folder: Path, fixed: Path, widening: Path, blocks: Path) -> dict[str, dict[int, Run]]:
    """The runs of every arm, by arm and seed."""
    return finished_runs(fixed_widths=fixed, early_widening=widening, early_blocks=blocks) | group_runs(folder, NEW)


def main(argv: Sequence[str] | None = None) -> int:
    """Print the analysis, and write it if asked to.

    Returns
    -------
    int
        exit code
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ("runs", "fixed", "widening", "blocks"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--output", type=Path, default=None)
    arguments = parser.parse_args(argv)
    result = analyse(load(arguments.runs, arguments.fixed, arguments.widening, arguments.blocks))
    print(report(result))
    if arguments.output is not None:
        arguments.output.write_text(json.dumps(plain(result), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
