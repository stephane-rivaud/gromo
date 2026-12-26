"""Analysis of the late-channel runs (follow-up indices 562-579), fixed before any of them ran.

Usage::

    python opening_analysis.py FOLDER_OF_RUNS FOLDER_OF_FIXED_WIDTH_RUNS FOLDER_OF_PROCEDURE_RUNS [--output FILE.json]

Apply it once, after ``opening_health.py`` passed on every record. The new runs have their full widths from the start,
but the channels open late, at the dates, in the blocks and in the numbers of an early growing run, as ordinary random
channels (seeds 0-5):

* ``Z``: on the control's sequence, opened with outgoing weights 0 (zero start);
* ``GZ``: on the spread sequence, with zero start;
* ``GD``: on the spread sequence, opened with PyTorch's default outgoing weights (default start).

``T`` and ``GT`` are the runs that TINY grew on the two sequences (indices 525-530 and 537-542), ``F`` and ``E`` the
same widths trained from the start (498-503 and 508-513). The unit is the seed and the readout is the test accuracy
after the last epoch, in points. Rows are read from top to bottom; the first that holds is the verdict (95% intervals).

``TINY or random``, TINY minus zero start, averaged over the two sequences:
    *better*: interval above 0; *worse*: interval below 0; *no difference worth having*: interval inside
    +-``MARGIN``; otherwise *unclear*. If the interval of the difference between the two sequences excludes 0, the
    answer is given for each sequence and replaces the average.
``late width``, the midpoint of GT and E, per seed, minus GZ and minus GD:
    *causes most of the gap*: both intervals above 0; *does not*: one of them below 0; otherwise *unclear*.

The next step follows from both answers (``next_step``), with the spread sequence's answer to the first question if
the sequences disagree. Everything else that is printed is descriptive and replaces no verdict. The repeat of ``E``
with every channel open from the start (index 580, seed 0) shows what a network that never grew loses without the same
channels.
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
import width_analysis
from branch_analysis import Estimate, estimate
from procedure_analysis import BLOCKS, described, readouts, shown

Run = Mapping[str, Any]
#: Values of one readout: arm, then one number per seed.
Values = Mapping[str, Sequence[float]]


class Arm(NamedTuple):
    """What a new arm is compared with, and the outgoing weights of its channels when they open."""

    grown: str
    fixed: str
    start: str


SEEDS = tuple(range(6))
ARMS = {"Z": Arm("T", "F", "zero"), "GZ": Arm("GT", "E", "zero"), "GD": Arm("GT", "E", "default")}
GROWN, FIXED = ("T", "GT"), ("F", "E")
FIRST_INDEX = 562
#: The follow-up index that repeats the fixed-width run ``E`` of seed 0 with every channel open from the start.
REPEAT_INDEX = 580
REPEAT = "E, open from the start (seed 0)"
#: Largest difference, in points, between TINY and random channels that is not worth having.
MARGIN = 0.3
NO_DIFFERENCE, MOST, NOT = "no difference worth having", "causes most of the gap", "does not cause most of the gap"
UNCLEAR = "unclear"
FINISH_EARLY = "test growth finished by epoch 10 (two events per epoch)"
#: The contrasts that answer the questions, and the one that decides whether the average answers the first.
AVERAGE = "TINY - zero start, average"
BY_SEQUENCE = {"control's sequence": "TINY - zero start, control's sequence (T - Z)",
               "spread sequence": "TINY - zero start, spread sequence (GT - GZ)"}
BETWEEN = "spread sequence - control's sequence, of TINY - zero start"
BELOW_MIDPOINT = ("midpoint of GT and E - GZ", "midpoint of GT and E - GD")
#: Epochs after an event at which its channels are described; the event itself and the last epoch are added.
AGES = (1, 5)
#: What is read from the state of an event's channels: medians over them, but for the share of dead ones. The size of
#: the first convolution's output, before BatchNorm, is what tells TINY's incoming weights from random ones.
QUANTITIES: dict[str, Callable[[Mapping[str, float]], float]] = {
    "outgoing weights": lambda state: state["fan_out_new"],
    "gain": lambda state: state["gain_new"],
    "dead": lambda state: state["dead_fraction_new"],
    "output before BatchNorm":
        lambda state: state["gain_new"] / state["eval_gain_new"] if state["eval_gain_new"] else 0.0,
}


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def difference_verdict(difference: Estimate) -> str:
    """Verdict on TINY minus zero start."""
    if difference.low95 > 0:
        return "better"
    if difference.high95 < 0:
        return "worse"
    return NO_DIFFERENCE if -MARGIN < difference.low95 and difference.high95 < MARGIN else UNCLEAR


def late_width_verdict(below_midpoint: Sequence[Estimate]) -> str:
    """Verdict on late width, from the midpoint of GT and E minus each random start on the spread sequence."""
    if all(distance.low95 > 0 for distance in below_midpoint):
        return MOST
    return NOT if any(distance.high95 < 0 for distance in below_midpoint) else UNCLEAR


def next_step(late_width: str, tiny: str) -> str:
    """The next step after the answers to both questions."""
    if late_width == MOST:
        return {
            "better": f"{FINISH_EARLY}, keeping TINY's step; work on installs stays open",
            "worse": f"{FINISH_EARLY}, with random channels",
        }.get(tiny, f"stop work on installs for this gap; {FINISH_EARLY}")
    if late_width == NOT:
        return ("separate the forced weak directions from TINY's directions in general" if tiny == "worse" else
                "test TINY's directions with outgoing weights of default size")
    return ("random channels in later runs; the share of late width stays open" if tiny == "worse" else
            "the user decides")


def contrasts(values: Values) -> dict[str, list[float]]:
    """Every difference that is reported, per seed."""
    def difference(first: Sequence[float], second: Sequence[float]) -> list[float]:
        return [one - other for one, other in zip(first, second, strict=True)]

    def mean(first: Sequence[float], second: Sequence[float]) -> list[float]:
        return [(one + other) / 2 for one, other in zip(first, second, strict=True)]

    control, spread = difference(values["T"], values["Z"]), difference(values["GT"], values["GZ"])
    midpoint = mean(values["GT"], values["E"])
    return {
        AVERAGE: mean(control, spread),
        **dict(zip(BY_SEQUENCE.values(), (control, spread), strict=True)),
        BETWEEN: difference(spread, control),
        **{name: difference(midpoint, values[arm]) for name, arm in zip(BELOW_MIDPOINT, ("GZ", "GD"), strict=True)},
        "default start - zero start (GD - GZ)": difference(values["GD"], values["GZ"]),
        **{f"{first} - {second}": difference(values[first], values[second])
           for first, second in (("E", "GZ"), ("E", "GD"), ("E", "GT"), ("F", "Z"), ("F", "T"))},
    }


def decide(values: Values) -> dict[str, Any]:
    """Apply the rules to the primary readout.

    Returns
    -------
    dict[str, Any]
        ``tiny`` (answers to the first question by sequence, or the average's alone), ``disagree`` (whether the two
        sequences do), ``average`` (the average's answer in both cases), ``late width`` and ``next``
    """
    found = {name: estimate(differences) for name, differences in contrasts(values).items()}
    average = difference_verdict(found[AVERAGE])
    disagree = found[BETWEEN].low95 > 0 or found[BETWEEN].high95 < 0
    answers = ({sequence: difference_verdict(found[name]) for sequence, name in BY_SEQUENCE.items()} if disagree
               else {"average": average})
    late_width = late_width_verdict([found[name] for name in BELOW_MIDPOINT])
    return {"tiny": answers, "disagree": disagree, "average": average, "late width": late_width,
            "next": next_step(late_width, answers["spread sequence" if disagree else "average"])}


# ---------------------------------------------------------------------------
# Descriptions
# ---------------------------------------------------------------------------


def lost_without(runs: Mapping[int, Run]) -> list[float]:
    """Accuracy (points, mean over seeds) lost at the end without the channels of each event.

    Test accuracy with recalibrated BatchNorm statistics, against the intact network recalibrated likewise.
    """
    lost = [[100 * (run["final_ablation"]["reference"]["recalibrated_accuracy"] - entry["recalibrated_accuracy"])
             for entry in run["final_ablation"]["events"]] for run in runs.values()]
    return [statistics.fmean(values) for values in zip(*lost, strict=True)]


def channel_history(runs: Mapping[int, Run]) -> dict[str, dict[str, dict[str, float]]]:
    """What ``QUANTITIES`` reads from the events' channels as they age.

    Means over events and seeds, for the first channels of a block and for later ones: at the event, ``AGES`` epochs
    after it, and at the end. They mix blocks (``event_histories`` does not).
    """
    found: dict[str, dict[str, list[Mapping[str, float]]]] = {}
    for run in runs.values():
        for number, event in enumerate(run["growth"]):
            states = {"at the event": event["channels_installed"]}
            for age in AGES:
                epoch = run["epochs"][event["epoch"] + age - 1]
                states[f"after {age} epoch{'s' * (age > 1)}"] = epoch["channels"][number]
            states["at the end"] = run["epochs"][-1]["channels"][number]
            kind = "first channels of a block" if event["channels_installed"]["start"] == 0 else "later channels"
            for when, state in states.items():
                found.setdefault(kind, {}).setdefault(when, []).append(state)
    return {kind: {when: {name: statistics.fmean(map(read, states)) for name, read in QUANTITIES.items()}
                   for when, states in by_age.items()} for kind, by_age in found.items()}


def event_histories(runs: Mapping[int, Run]) -> list[dict[str, Any]]:
    """What ``QUANTITIES`` reads from each event's channels: at the event, then after every later epoch.

    Returns
    -------
    list[dict[str, Any]]
        for each event its epoch, its block in every seed, and the means over seeds
    """
    histories = []
    for number, events in enumerate(zip(*(run["growth"] for run in runs.values()), strict=True)):
        (epoch,) = {event["epoch"] for event in events}
        states = [[event["channels_installed"], *(record["channels"][number] for record in run["epochs"][epoch:])]
                  for event, run in zip(events, runs.values(), strict=True)]
        histories.append({"epoch": epoch, "blocks": [BLOCKS[event["layer_index"]] for event in events]}
                         | {name: [statistics.fmean(map(read, at_epoch)) for at_epoch in zip(*states, strict=True)]
                            for name, read in QUANTITIES.items()})
    return histories


def event_losses(runs: Mapping[int, Run]) -> dict[str, list[float]]:
    """Test loss before and after each event, means over seeds.

    In eval mode, whose BatchNorm averages lag behind the event: not the disturbance or the gain that training sees.
    """
    return {when: [statistics.fmean(event[f"test_loss_{when}"] for event in events)
                   for events in zip(*(run["growth"] for run in runs.values()), strict=True)]
            for when in ("before", "after")}


def sequences(runs: Mapping[int, Run]) -> dict[str, list[str]]:
    """The different sequences of blocks in some runs, by the seeds that have them."""
    found: dict[tuple[str, ...], list[int]] = {}
    for seed, run in runs.items():
        found.setdefault(tuple(BLOCKS[event["layer_index"]] for event in run["growth"]), []).append(seed)
    return {f"seed{'s' * (len(seeds) > 1)} {', '.join(map(str, seeds))}": list(blocks)
            for blocks, seeds in found.items()}


def analyse(runs: Mapping[str, Mapping[int, Run]]) -> dict[str, Any]:
    """Apply the rules to the runs of each arm by seed (``ARMS``, ``GROWN`` and ``FIXED``; ``REPEAT`` if it is there).

    Raises
    ------
    ValueError
        if an arm does not hold exactly the planned seeds
    """
    for arm in (*ARMS, *GROWN, *FIXED):
        if sorted(runs[arm]) != list(SEEDS):
            raise ValueError(f"arm {arm}: seeds {sorted(runs[arm])}, planned {list(SEEDS)}")
    result: dict[str, Any] = {"values": {}, "contrasts": {}}
    for name, read in readouts().items():
        values = {arm: [read(runs[arm][seed]) for seed in SEEDS] for arm in (*GROWN, *ARMS, *FIXED)}
        result["values"][name] = values
        result["contrasts"][name] = {contrast: described(found) for contrast, found in contrasts(values).items()}
    result |= decide(next(iter(result["values"].values())))
    grew = (*GROWN, *ARMS)
    result["lost without an event's channels"] = {
        arm: lost_without(runs[arm]) for arm in (*grew, REPEAT) if runs.get(arm)}
    result["test loss at events"] = {arm: event_losses(runs[arm]) for arm in grew}
    result["channels"] = {arm: channel_history(runs[arm]) for arm in grew}
    result["channels by event"] = {arm: event_histories(runs[arm]) for arm in grew}
    result["blocks"] = {"control's sequence": sequences(runs["Z"]), "spread sequence": sequences(runs["GZ"])}
    return result


def report(result: Mapping[str, Any]) -> str:
    """The analysis as text."""
    lines = [f"TINY or random, {where}: {answer}" for where, answer in result["tiny"].items()]
    if result["disagree"]:
        lines.append(f"  the two sequences disagree; this replaces the average, {result['average']}")
    lines += [f"late width: {result['late width']}", f"next: {result['next']}"]
    for name, by_contrast in result["contrasts"].items():
        lines += ["", name]
        lines += [f"  {contrast}: {shown(entry)}" for contrast, entry in by_contrast.items()]
        lines.append("  means: " + ", ".join(
            f"{arm} {statistics.fmean(values):.4f}" for arm, values in result["values"][name].items()))
    primary, values = next(iter(result["values"].items()))
    lines += ["", f"{primary}, by seed"]
    lines += [f"  {arm}: " + " ".join(f"{value:.2f}" for value in values[arm]) for arm in values]
    lines += ["", "blocks of the events"]
    lines += [f"  {sequence}, {seeds}: " + " ".join(blocks) for sequence, found in result["blocks"].items()
              for seeds, blocks in found.items()]
    lines += ["", "The rows below hold one number per event, the mean over seeds. Some events of the control's "
              "sequence are in different blocks in different seeds.",
              "", "accuracy lost at the end without the channels of each event, points"]
    lines += [f"  {arm}: " + " ".join(f"{value:+.2f}" for value in lost)
              for arm, lost in result["lost without an event's channels"].items()]
    if REPEAT not in result["lost without an event's channels"]:
        lines.append(f"  {REPEAT}: no record")
    lines += ["", "test loss before and after each event (eval mode, with lagging BatchNorm averages)"]
    lines += [f"  {arm}, {when}: " + " ".join(f"{value:.3f}" for value in values)
              for arm, losses in result["test loss at events"].items() for when, values in losses.items()]
    for name in QUANTITIES:
        lines += ["", f"channels of each event at the end, medians (dead: share): {name}"]
        lines += [f"  {arm}: " + " ".join(f"{event[name][-1]:.2f}" for event in events)
                  for arm, events in result["channels by event"].items()]
    lines += ["", "channels of the events as they age, means over events and seeds"]
    for arm, by_kind in result["channels"].items():
        lines += [f"  {arm}, {kind}, {when}: " + ", ".join(f"{name} {value:.3f}" for name, value in state.items())
                  for kind, by_age in by_kind.items() for when, state in by_age.items()]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def arm_of(run: Run) -> str | None:
    """The arm of a new run, from its follow-up index (None: the repeat of ``E``, or not of this stage)."""
    number, seed = divmod(run["config"]["followup_index"] - FIRST_INDEX, len(SEEDS))
    return list(ARMS)[number] if 0 <= number < len(ARMS) and run["config"]["seed"] == seed else None


def load_references(fixed: Path, procedure: Path) -> dict[str, dict[int, Run]]:
    """The fixed-width runs and TINY's early runs, by arm and seed.

    Raises
    ------
    ValueError
        if one of them is missing or did not finish
    """
    names = {name: arm for arm, name in procedure_analysis.FIXED.items()}
    result: dict[str, dict[int, Run]] = {arm: {} for arm in (*GROWN, *FIXED)}
    for folder, find in ((fixed, lambda run: names.get(width_analysis.arm_of(run) or "")),
                         (procedure, procedure_analysis.arm_of)):
        for path in sorted(folder.glob("*.json")):
            run = json.loads(path.read_text())
            arm, seed = find(run), run["config"]["seed"]
            if arm in result and seed in SEEDS:
                if run["status"] != "done" or seed in result[arm]:
                    raise ValueError(f"{path.name}: status {run['status']}, or a second run of its arm and seed")
                result[arm][seed] = run
    missing = [f"{arm} seed {seed}" for arm, runs in result.items() for seed in SEEDS if seed not in runs]
    if missing:
        raise ValueError(f"missing: {', '.join(missing)}")
    return result


def load(folder: Path, fixed: Path, procedure: Path) -> dict[str, dict[int, Run]]:
    """The runs of every arm, by arm and seed, and the repeat of ``E`` if it is there.

    Raises
    ------
    ValueError
        if a run did not finish, or two runs have the same arm and seed
    """
    runs = load_references(fixed, procedure) | {arm: {} for arm in (*ARMS, REPEAT)}
    for path in sorted(folder.glob("*.json")):
        run = json.loads(path.read_text())
        arm, seed = REPEAT if run["config"]["followup_index"] == REPEAT_INDEX else arm_of(run), run["config"]["seed"]
        if arm is None:
            continue
        if run["status"] != "done" or seed in runs[arm]:
            raise ValueError(f"{path.name}: status {run['status']}, or a second run of its arm and seed")
        runs[arm][seed] = run
    return runs


def plain(value: Any) -> Any:
    """A result with its estimates as dictionaries, so that a file names their limits."""
    if isinstance(value, Estimate):
        return value._asdict()
    if isinstance(value, Mapping):
        return {name: plain(item) for name, item in value.items()}
    return [plain(item) for item in value] if isinstance(value, (list, tuple)) else value


def main(argv: Sequence[str] | None = None) -> int:
    """Print the analysis, and write it if asked to.

    Returns
    -------
    int
        exit code
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", type=Path)
    parser.add_argument("fixed", type=Path)
    parser.add_argument("procedure", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    arguments = parser.parse_args(argv)
    result = analyse(load(arguments.runs, arguments.fixed, arguments.procedure))
    print(report(result))
    if arguments.output is not None:
        arguments.output.write_text(json.dumps(plain(result), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
