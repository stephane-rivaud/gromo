"""Analysis of the runs on the cause of TINY's gain (follow-up indices 656-685), fixed before any of them ran.

Usage::

    python cause_analysis.py RUNS [--output FILE.json]

``RUNS`` is a folder. Apply it once, after ``cause_health.py`` passed on every record. The three arms of a seed (10-19)
end with the same widths:

* ``TG2``: TINY grows the network from a thin start, by epoch 8, and chooses the blocks;
* ``Q``: a copy of that run with random channels: the same start, blocks, numbers of channels and dates;
* ``P2``: these final widths, trained from the start.

The unit is the seed and the readout is the test accuracy after the last epoch, in points. A contrast is *above 0* or
*below 0* if its whole 95% interval is, *small* if it is neither and its upper end is below ``WORTH_HAVING``, and
*unclear* otherwise. The first row that applies (``row_of``) says how to read them. Everything else that is printed is
descriptive and replaces no verdict. One more question is fixed here: does the refreshed score follow the loss drop of
the step in train mode (``followed``)? Growing with refreshed statistics is worth a test only if it does; that it does
is not enough.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import statistics
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import tiny_widths_analysis
import width_analysis
from branch_analysis import Estimate, estimate
from early_widening_analysis import Group, Run, Runs, Values, differences, group_runs, readouts
from early_widening_analysis import arm_of as arm_in
from opening_analysis import plain
from procedure_analysis import described, shown

SEEDS = tuple(range(10, 20))
NEW = (Group(656, "TG2", range(10, 20)), Group(666, "Q", range(10, 20)), Group(676, "P2", range(10, 20)))
ARMS = tuple(group.arm for group in NEW)
#: The GPU check: the first epochs of finished runs, repeated (follow-up index, and the index of the finished run), and
#: the copy of a finished run, with random channels.
REPEATS, COPY_CHECK = {686: 623, 687: 609}, (688, 623)
#: Smallest difference, in points, that a verdict must exclude to be "small". The effect to explain is 0.16 to 0.21.
WORTH_HAVING = 0.2
ABOVE, BELOW, SMALL, UNCLEAR = "above 0", "below 0", "small", "unclear"
#: TINY's step against random channels, and each way of growing against the same widths from the start.
STEP, LEAD, RANDOM = CONTRASTS = ("TG2 - Q", "TG2 - P2", "Q - P2")
#: How far below the best block, in relative score, the block that grew must be to count as clearly another choice.
CLEARLY_WORSE = 0.1
#: The scores that TINY's steps record: of the new channels alone, by which the block is chosen, and the whole one.
SCORES = {"new channels": "neurons", "whole": "score"}
#: The records that hold them: computed with the BatchNorm statistics of the run, and with refreshed ones.
STATISTICS = {"as in the run": "equal_cost", "refreshed": "refreshed"}
#: How a score is compared with a loss drop: over all growth steps, or between seeds at the same step.
ALL_STEPS, BETWEEN_SEEDS = VIEWS = ("all steps", "between seeds")
#: Resamples of the seeds for the interval of a correlation.
RESAMPLES = 2000


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def contrasts(values: Values) -> dict[str, list[float]]:
    """The differences between the arms, per seed."""
    return {name: differences(*(values[arm] for arm in name.split(" - "))) for name in CONTRASTS}


def answer(found: Estimate) -> str:
    """What the interval of a contrast says: ``ABOVE``, ``BELOW``, ``SMALL`` or ``UNCLEAR``."""
    if found.low95 > 0:
        return ABOVE
    if found.high95 < 0:
        return BELOW
    return SMALL if found.high95 < WORTH_HAVING else UNCLEAR


def row_of(answers: Mapping[str, str]) -> str:
    """The first row of the plan's table that applies, from the answers of the contrasts."""
    if answers[STEP] == ABOVE:
        return "1a" if answers[LEAD] == ABOVE else "1b"
    if answers[STEP] == UNCLEAR:
        return "4"
    return "2" if ABOVE in (answers[RANDOM], answers[LEAD]) else "3"


#: How the plan reads each row, and what it does next.
ROWS = {
    "1a": ("TINY's step makes the network better than its widths from the start",
           "10 runs with random channels that start at zero, then CIFAR-100"),
    "1b": ("TINY's step beats random growing; growing is not shown to beat the start", "CIFAR-100 with all three arms"),
    "2": ("growing from a thin start helps; TINY's step adds less than 0.2",
          "drop TINY's step; CIFAR-100 with random channels"),
    "3": ("no effect of 0.2 from TINY's step, and no gain from growing shown",
          "drop TINY's step; CIFAR-100 with the widths from the start"),
    "4": ("undecided", "no seeds are added; CIFAR-100 with all three arms, as an open question"),
}


def decide(values: Values) -> dict[str, Any]:
    """Apply the rules to the primary readout.

    Returns
    -------
    dict[str, Any]
        ``answers`` by contrast, ``row`` (of the plan's table), its ``reading`` and the ``next`` step
    """
    answers = {name: answer(estimate(per_seed)) for name, per_seed in contrasts(values).items()}
    row = row_of(answers)
    return {"answers": answers, "row": row, "reading": ROWS[row][0], "next": ROWS[row][1]}


# ---------------------------------------------------------------------------
# Descriptions
# ---------------------------------------------------------------------------


def centred(values: Sequence[float], groups: Sequence[int]) -> list[float]:
    """The values without the mean of their group."""
    members: dict[int, list[float]] = {}
    for value, group in zip(values, groups, strict=True):
        members.setdefault(group, []).append(value)
    means = {group: statistics.fmean(found) for group, found in members.items()}
    return [value - means[group] for value, group in zip(values, groups, strict=True)]


def correlation(first: Sequence[float], second: Sequence[float]) -> float | None:
    """Pearson's correlation, None if one of them is constant."""
    return None if min(map(len, map(set, (first, second)))) < 2 else statistics.correlation(first, second)


def drop_of(event: Run, mode: str) -> float:
    """How much a growth step lowered the loss on its scoring images, in train or eval mode."""
    return event[f"loss_before_{mode}"] - event[f"loss_installed_{mode}"]


def score_of(event: Run, statistic: str, kind: str) -> float:
    """A score of the block that grew."""
    return event[STATISTICS[statistic]][SCORES[kind]][event["layer_index"]]


def related(pairs: Sequence[Sequence[tuple[float, float]]], view: str) -> float | None:
    """The correlation of the pairs of some seeds, one list of steps per seed.

    ``view`` is one of ``VIEWS``: over all steps, or between seeds at the same step, where the pairs lose the mean of
    their step number, so that a trend over the steps counts for nothing.
    """
    first, second = zip(*itertools.chain.from_iterable(pairs), strict=True)
    if view == BETWEEN_SEEDS:
        numbers = [number for steps in pairs for number in range(len(steps))]
        first, second = centred(first, numbers), centred(second, numbers)
    return correlation(first, second)


def followed(event_lists: Sequence[Sequence[Run]], statistic: str) -> dict[str, Any]:
    """Whether the whole score follows the loss drop in train mode. This is fixed before any run.

    A score *follows* the drop if the 95% intervals of two correlations are above 0: the one over all steps, and the one
    between seeds at the same step. The first alone could come from a trend over the steps, which cannot help to choose
    a block. The intervals are percentile bootstraps over the seeds, whose steps stay together.

    Returns
    -------
    dict[str, Any]
        for each of ``VIEWS`` its ``correlation``, ``low95`` and ``high95``, and ``follows``; all None where a
        correlation is undefined, as for constant scores
    """
    pairs = [[(score_of(event, statistic, "whole"), drop_of(event, "train")) for event in events]
             for events in event_lists]
    found: dict[str, Any] = {}
    for view in VIEWS:
        generator = random.Random(0)
        drawn = [related(generator.choices(pairs, k=len(pairs)), view) for _resample in range(RESAMPLES)]
        defined = sorted(value for value in drawn if value is not None)
        whole = related(pairs, view)
        low, high = (None, None) if whole is None else (
            defined[round(0.025 * len(defined))], defined[round(0.975 * len(defined)) - 1])
        found[view] = {"correlation": whole, "low95": low, "high95": high}
    lows = [found[view]["low95"] for view in VIEWS]
    return found | {"follows": None if None in lows else min(lows) > 0}


def step_reading(events: Sequence[Run]) -> dict[str, Any]:
    """What refreshed statistics change at some growth steps.

    Returns
    -------
    dict[str, Any]
        the number of ``steps``; ``other choices``, those at which the refreshed scores choose another block; ``clearly
        others``, those at which the block that grew scores over ``CLEARLY_WORSE`` below the best one; and by
        statistics, the mean ``lag``, the loss before growth in eval mode minus that in train mode, and the
        ``correlation`` of the whole score with the loss drop in train mode
    """
    refreshed = [(event["layer_index"], event["refreshed"]["neurons"]) for event in events]
    before = {"as in the run": [event["loss_before_eval"] for event in events],
              "refreshed": [event["refreshed"]["loss_before_eval"] for event in events]}
    train = [event["loss_before_train"] for event in events]
    return {
        "steps": len(events),
        "other choices": sum(event["refreshed"]["index"] != event["equal_cost"]["index"] for event in events),
        "clearly others": sum(scores[block] < (1 - CLEARLY_WORSE) * max(scores) for block, scores in refreshed),
        "lag": {statistic: statistics.fmean(differences(losses, train)) for statistic, losses in before.items()},
        "correlation": {statistic: correlation([score_of(event, statistic, "whole") for event in events],
                                               [drop_of(event, "train") for event in events])
                        for statistic in STATISTICS},
    }


def score_reading(runs: Mapping[int, Run]) -> dict[str, Any]:
    """Whether refreshed BatchNorm statistics make TINY's score a better guide.

    Every step was computed and scaled with the statistics as in the run, so its loss drop is that of the run's own
    step, for the refreshed scores too.

    Returns
    -------
    dict[str, Any]
        ``followed``, by statistics (as in the run, refreshed); ``correlations`` of each score of the block that grew
        with the loss drop of its step, by statistics, kind of score and mode of the loss: over all steps, and between
        seeds at the same step; ``step_reading`` of ``all steps``, of the ``first of a date`` and of the ``later of a
        date``, before which the network has not trained; and the ``refreshed steps per block``, by the block that the
        refreshed scores choose
    """
    steps = [(number, event) for run in runs.values() for number, event in enumerate(run["growth"])]
    numbers, events = [number for number, _event in steps], [event for _number, event in steps]
    found: dict[str, Any] = {}
    for statistic, kind, mode in itertools.product(STATISTICS, SCORES, ("train", "eval")):
        scores = [score_of(event, statistic, kind) for event in events]
        drops = [drop_of(event, mode) for event in events]
        found[f"{statistic}, {kind}, {mode} mode"] = {
            ALL_STEPS: correlation(scores, drops),
            BETWEEN_SEEDS: correlation(centred(scores, numbers), centred(drops, numbers))}
    first, later = [], []
    for run in runs.values():
        dates = [None, *(event["epoch"] for event in run["growth"])]
        for before, event in zip(dates, run["growth"]):
            (later if event["epoch"] == before else first).append(event)
    chosen = Counter(event["refreshed"]["index"] for event in events)
    return {
        "followed": {statistic: followed([run["growth"] for run in runs.values()], statistic)
                     for statistic in STATISTICS},
        "correlations": found,
        "by place": {name: step_reading(some) for name, some in (
            (ALL_STEPS, events), ("first of a date", first), ("later of a date", later)) if some},
        "refreshed steps per block": [chosen[block] for block in range(tiny_widths_analysis.BLOCKS)],
    }


def minutes(run: Run) -> dict[str, float]:
    """The time of a run that TINY grows, of its growth steps, and of the scores that are only logged."""
    return {"whole run": run["seconds"] / 60, "growth steps": sum(event["seconds"] for event in run["growth"]) / 60,
            "refreshed scores": sum(event["refreshed"]["seconds"] for event in run["growth"]) / 60}


def analyse(runs: Runs) -> dict[str, Any]:
    """Apply the rules to the runs of each arm by seed.

    Raises
    ------
    ValueError
        if an arm does not hold exactly the planned seeds, or the arms of a seed end with other widths
    """
    for arm in ARMS:
        if sorted(runs[arm]) != list(SEEDS):
            raise ValueError(f"arm {arm}: seeds {sorted(runs[arm])}, planned {list(SEEDS)}")
    for seed in SEEDS:
        if len({tuple(tiny_widths_analysis.widths_of(runs[arm][seed])) for arm in ARMS}) != 1:
            raise ValueError(f"seed {seed}: the arms end with other widths")
    ordered = {arm: [runs[arm][seed] for seed in SEEDS] for arm in ARMS}
    result: dict[str, Any] = {"values": {}, "contrasts": {}}
    for name, read in readouts().items():
        values = {arm: [read(run) for run in found] for arm, found in ordered.items()}
        result["values"][name] = values
        result["contrasts"][name] = {contrast: described(found) for contrast, found in contrasts(values).items()}
    result |= decide(next(iter(result["values"].values())))
    widths = [tiny_widths_analysis.widths_of(run) for run in ordered["TG2"]]
    times = [minutes(run) for run in ordered["TG2"]]
    result["widths"] = widths
    result["million multiply-adds"] = [width_analysis.multiply_adds(found) / 1e6 for found in widths]
    result["minutes of a TG2 run"] = {name: statistics.fmean(time[name] for time in times) for name in times[0]}
    result["choices"] = tiny_widths_analysis.choices(runs["TG2"])
    result["scores"] = score_reading(runs["TG2"])
    return result


def number(value: float | None) -> str:
    """A correlation as text."""
    return "none" if value is None else f"{value:+.2f}"


def with_interval(entry: Mapping[str, float | None]) -> str:
    """A correlation and its 95% interval as text."""
    return f"{number(entry['correlation'])} [{number(entry['low95'])}, {number(entry['high95'])}]"


def report(result: Mapping[str, Any]) -> str:
    """The analysis as text."""
    primary = next(iter(result["contrasts"].values()))
    lines = [f"{name}: {result['answers'][name]} ({shown(primary[name])})" for name in CONTRASTS]
    lines += [f"row {result['row']}: {result['reading']}", f"next: {result['next']}",
              "is the lead over the same widths from the start real? " + {
                  ABOVE: "a grown network beats its own widths a second time",
                  BELOW: "below 0: here the grown network is worse than its own widths",
              }.get(result["answers"][LEAD], "not above 0: it stays open, it is not refuted"),
              "limits:",
              "  one network, one dataset, one optimizer, 50 epochs; the ten new seeds reuse ten known start widths",
              "  'small' excludes a difference of 0.2 points, not one of 0.1",
              "  the readings are about TINY's step as it is now, with BatchNorm statistics that lag",
              "  TG2 - Q tests this step as a whole, and it sees about two epochs of extra images",
              "  P2 has neither the starting values nor the Adam restarts of the two grown arms"]
    for name, by_contrast in result["contrasts"].items():
        lines += ["", name] + [f"  {contrast}: {shown(entry)}" for contrast, entry in by_contrast.items()]
        lines.append("  means: " + ", ".join(
            f"{arm} {statistics.fmean(values):.4f}" for arm, values in result["values"][name].items()))
    name, values = next(iter(result["values"].items()))
    lines += ["", f"{name}, by seed (10-19)"]
    lines += [f"  {arm}: " + " ".join(f"{value:.2f}" for value in found) for arm, found in values.items()]
    chosen, scores = result["choices"], result["scores"]
    lines += ["", f"TINY's {chosen['steps']} growth steps, by block: {chosen['steps per block']}"]
    lines += [f"  seed {seed}: {sequence}, final widths {','.join(map(str, widths))}"
              for (seed, sequence), widths in zip(chosen["sequences"].items(), result["widths"], strict=True)]
    lines += ["", "does TINY's whole score of the block that grew follow the loss drop of its step in train mode? "
              "(correlation over all steps, and between seeds at the same step; 95% intervals over seeds; every step "
              "was computed and scaled with the statistics as in the run)"]
    words = {True: "it follows", False: "not shown", None: "cannot be computed"}
    lines += [f"  scores {name}: {with_interval(entry[ALL_STEPS])}, {with_interval(entry[BETWEEN_SEEDS])}: "
              f"{words[entry['follows']]}" for name, entry in scores["followed"].items()]
    met = {True: "is met (it is necessary, not sufficient)", False: "is not met", None: "cannot be judged"}
    lines += [f"  the condition for a test of growing with refreshed statistics "
              f"{met[scores['followed']['refreshed']['follows']]}",
              "every correlation of a score with the loss drop of its step (over all steps, between seeds at the same "
              "step)"]
    lines += [f"  {name}: " + ", ".join(map(number, entry.values())) for name, entry in scores["correlations"].items()]
    lines += [f"blocks that the refreshed scores choose: {scores['refreshed steps per block']}"]
    for name, entry in scores["by place"].items():
        lines += [f"  {name} ({entry['steps']}): another block at {entry['other choices']}; the block that grew scores "
                  f"over {CLEARLY_WORSE:.0%} below the best at {entry['clearly others']}"]
        lines += [f"    {statistic}: loss before growth, eval minus train mode {entry['lag'][statistic]:+.4f}; whole "
                  f"score with train-mode drop {number(entry['correlation'][statistic])}" for statistic in STATISTICS]
    lines += ["", "minutes of a TG2 run: " + ", ".join(
        f"{name} {value:.1f}" for name, value in result["minutes of a TG2 run"].items())]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def arm_of(run: Run) -> str | None:
    """The arm of a new run, from its follow-up index and seed (None: in none of them)."""
    return arm_in(run, NEW)


def main(argv: Sequence[str] | None = None) -> int:
    """Print the analysis, and write it if asked to.

    Returns
    -------
    int
        exit code
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    arguments = parser.parse_args(argv)
    result = analyse(group_runs(arguments.runs, NEW))
    print(report(result))
    if arguments.output is not None:
        arguments.output.write_text(json.dumps(plain(result), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
