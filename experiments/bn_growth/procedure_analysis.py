"""Analysis of the growth-procedure runs (follow-up indices 519-560), fixed before any of them ran.

Usage::

    python procedure_analysis.py FOLDER_OF_RUNS FOLDER_OF_FIXED_WIDTH_RUNS FOLDER_OF_STAGE_PB_RUNS [--output FILE.json]

Apply it once, after ``procedure_health.py`` passed on every record. Three changes to stage PB's single-neuron run
``C``, in every combination, seeds 0-5 (the arms are named after their changes, ``GTK`` has all three):

* ``spread`` (G): a sequence of blocks and amounts set by hand, which ends at the spread widths of ``E``, instead of
  the one TINY chose, which ends at the widths of ``F``;
* ``early`` (T): growth after epochs 1, 2, ..., 20 instead of 2, 4, ..., 40;
* ``kept`` (K): Adam's state is kept at growth instead of starting afresh.

``F`` and ``E`` are the fixed-width networks of indices 498-503 and 508-513. The unit is the seed and the readout is
the test accuracy after the last epoch, in points. The effect of a change is, per seed, the mean of its four paired
differences, with minus without it, over the settings of the other two. Rows are read from top to bottom; the first
that holds is the verdict (95% intervals).

``spread`` (placement):
    *collects most*: lower end above ``PRIZE_HALF``; *collects part*: interval above 0; *does not collect*: upper end
    below ``PRIZE`` (*a loss* if the interval is below 0); otherwise *unclear*.
``early`` and ``kept``:
    *helps*: interval above 0; *hurts*: interval below 0; *no gain worth having*: upper end below ``GAIN``; otherwise
    *unclear*. A change that helps is adopted for later runs.

The interaction of two changes is the effect of one with the other minus its effect without it, per seed. If its
interval excludes 0, both questions are answered with and without the other change, by the same rules, and those
answers replace the averages; the third question keeps its average. With two or three such interactions, all three
questions go to the user (see ``decide``). Everything else that is printed is descriptive and replaces no verdict.
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import width_analysis
from branch_analysis import Estimate, estimate

Run = Mapping[str, Any]
#: Values of one readout: arm, then one number per seed.
Values = Mapping[str, Sequence[float]]

SEEDS = tuple(range(6))
CHANGES = ("spread", "early", "kept")
#: Which of ``CHANGES`` each grown arm has.
ARMS = {
    "C": (0, 0, 0), "G": (1, 0, 0), "T": (0, 1, 0), "K": (0, 0, 1),
    "GT": (1, 1, 0), "GK": (1, 0, 1), "TK": (0, 1, 1), "GTK": (1, 1, 1),
}
NEW_ARMS = tuple(arm for arm in ARMS if arm != "C")
#: The fixed-width networks, by their name in ``width_analysis.py``.
FIXED = {"F": "same", "E": "spread"}
FIRST_INDEX = 519
#: The follow-up index that replays the control of ``REPLAY_SEED``.
REPLAY_INDEX, REPLAY_SEED = 561, 1
#: Half of the prize that step 1 measured, the smallest prize worth having, and the smallest gain worth having.
PRIZE_HALF, PRIZE, GAIN = 0.55, 0.3, 0.2
#: The sequence that later runs would use after each verdict on placement (1: spread); any other verdict: the control's.
LATER_SEQUENCES = {"collects most": (1,), "unclear": (0, 1)}
NEXT = {
    "collects most": "choice of block, with the spread sequence as the baseline",
    "collects part": "the growth step itself, on the control's sequence",
    "does not collect": "the growth step itself, on the control's sequence",
    "does not collect (a loss)": "the growth step itself; later runs keep the control's sequence",
    "unclear": "the user decides",
}
USER_DECIDES = "the user decides"
BLOCKS = tuple(f"S{stage}B{block}" for block in (0, 1) for stage in range(4))
STAGE_3 = (3, 7)


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def placement_verdict(effect: Estimate) -> str:
    """Verdict on ``spread``."""
    if effect.low95 > PRIZE_HALF:
        return "collects most"
    if effect.low95 > 0:
        return "collects part"
    if effect.high95 < 0:
        return "does not collect (a loss)"
    return "does not collect" if effect.high95 < PRIZE else "unclear"


def change_verdict(effect: Estimate) -> str:
    """Verdict on ``early`` or ``kept``."""
    if effect.low95 > 0:
        return "helps"
    if effect.high95 < 0:
        return "hurts"
    return "no gain worth having" if effect.high95 < GAIN else "unclear"


def verdict(change: str, effect: Estimate) -> str:
    """The verdict on a change, by its own rule."""
    return placement_verdict(effect) if change == "spread" else change_verdict(effect)


def change_effect(values: Values, change: str, at: Mapping[str, int] | None = None) -> list[float]:
    """Effect of a change per seed: the mean of its paired differences over the settings of the others.

    ``at`` fixes the setting of other changes (0 without, 1 with).
    """
    position = CHANGES.index(change)
    pairs = []
    for arm, setting in ARMS.items():
        if setting[position] or any(setting[CHANGES.index(other)] != level for other, level in (at or {}).items()):
            continue
        changed = (*setting[:position], 1, *setting[position + 1:])
        pairs.append((next(name for name, other in ARMS.items() if other == changed), arm))
    return [statistics.fmean(values[with_it][seed] - values[without][seed] for with_it, without in pairs)
            for seed in range(len(SEEDS))]


def interaction(values: Values, first: str, second: str) -> list[float]:
    """Effect of ``first`` with ``second`` minus its effect without it, per seed. The order does not matter."""
    return [with_it - without for with_it, without in zip(change_effect(values, first, {second: 1}),
                                                          change_effect(values, first, {second: 0}))]


def consistent_settings(first: str, second: str, answers: Mapping[str, Sequence[str]]) -> list[tuple[int, int]]:
    """Settings of two interacting changes for later runs at which each answer agrees with the other setting.

    ``answers[change]`` holds the verdicts without and with the other change. ``early`` and ``kept`` are used if they
    help at the other's setting, the spread sequence if placement calls for it (``LATER_SEQUENCES``).
    """
    def uses(change: str, level: int, other_level: int) -> bool:
        answer = answers[change][other_level]
        return level in LATER_SEQUENCES.get(answer, (0,)) if change == "spread" else level == (answer == "helps")

    return [(one, other) for one, other in itertools.product((0, 1), repeat=2)
            if uses(first, one, other) and uses(second, other, one)]


def described(values: Sequence[float]) -> dict[str, Any]:
    """The estimate of a difference between seeds, and its standard deviation."""
    return {"estimate": estimate(values), "deviation": statistics.stdev(values)}


def decide(values: Values) -> dict[str, Any]:
    """Apply the rules to the primary readout.

    With one interaction whose interval excludes 0, both of its questions are answered with and without the other
    change, and read at the settings that agree with both answers (``consistent_settings``). A question that has no
    such setting, or different answers at two of them, has no single verdict. A change is adopted if it helps at all
    of these settings, not adopted if it helps at none, and left to the user otherwise. Two interactions always cover
    all three questions, which are then left to the user.

    Returns
    -------
    dict[str, Any]
        ``verdicts`` and ``adopted`` by change (None: no single verdict, the user decides), ``averages`` (the
        verdicts without the interaction rule), ``interactions`` (pairs whose interval excludes 0), ``conditional``
        (their answers with their estimates, without and with the other change), and ``next``
    """
    averages = {change: verdict(change, estimate(change_effect(values, change))) for change in CHANGES}
    pairs = [pair for pair in itertools.combinations(CHANGES, 2)
             if (found := estimate(interaction(values, *pair))).low95 > 0 or found.high95 < 0]
    conditional = {
        f"{change} by {other}": [
            {"answer": verdict(change, found["estimate"])} | found
            for found in (described(change_effect(values, change, {other: level})) for level in (0, 1))]
        for pair in pairs for change, other in (pair, pair[::-1])}
    verdicts: dict[str, str | None] = dict(averages)
    adopted: dict[str, bool | None] = {change: averages[change] == "helps" for change in ("early", "kept")}
    if pairs:
        first, second = pairs[0]
        answers = {first: [entry["answer"] for entry in conditional[f"{first} by {second}"]],
                   second: [entry["answer"] for entry in conditional[f"{second} by {first}"]]}
        settings = [] if len(pairs) > 1 else consistent_settings(first, second, answers)
        remaining = dict.fromkeys({change for pair in pairs for change in pair}, frozenset()) | {
            first: {answers[first][other] for _one, other in settings},
            second: {answers[second][one] for one, _other in settings}}
        for change, found in remaining.items():
            verdicts[change] = next(iter(found)) if len(found) == 1 else None
            helps = {answer == "helps" for answer in found}
            if change in adopted:
                adopted[change] = helps.pop() if len(helps) == 1 else None
    placement = verdicts["spread"]
    return {"verdicts": verdicts, "adopted": adopted, "averages": averages, "interactions": [list(p) for p in pairs],
            "conditional": conditional, "next": USER_DECIDES if placement is None else NEXT[placement]}


# ---------------------------------------------------------------------------
# Readouts
# ---------------------------------------------------------------------------


def readouts() -> dict[str, Callable[[Run], float]]:
    """What is read from a run, by name. The first one is primary."""
    return width_analysis.readouts() | {
        "lowest test loss": lambda run: min(epoch["test_loss"] for epoch in run["epochs"])}


def contrasts(values: Values) -> dict[str, list[float]]:
    """Every difference that is reported, per seed."""
    def difference(first: str, second: str) -> list[float]:
        return [one - other for one, other in zip(values[first], values[second])]

    result = {f"effect of {change}": change_effect(values, change) for change in CHANGES}
    result |= {f"interaction {first} x {second}": interaction(values, first, second)
               for first, second in itertools.combinations(CHANGES, 2)}
    result |= {f"{arm} - C": difference(arm, "C") for arm in ("G", "T", "K")}
    result |= {f"{'E' if spread else 'F'} - {arm}": difference("E" if spread else "F", arm)
               for arm, (spread, _early, _kept) in ARMS.items()}
    return result | {"E - F": difference("E", "F")}


def events_summary(runs: Mapping[int, Run]) -> dict[str, Any]:
    """What an arm's growth events recorded about TINY's own rule, over its seeds."""
    events = [event for run in runs.values() for event in run["growth"]]
    return {
        "installed neurons": sum(event["added_neurons"] for event in events) / len(runs),
        "of which below TINY's threshold": sum(event["directions_below_threshold"] for event in events) / len(runs),
        "the same in stage 3": sum(event["directions_below_threshold"] for event in events
                                   if event["layer_index"] in STAGE_3) / len(runs),
        "events where amplitude 0 had the lowest loss": sum(event["zero_amplitude_wins"] for event in events),
        "events where the control's rule agrees": sum(
            event["control_rule"]["index"] == event["layer_index"] for event in events),
        "events": len(events),
        "blocks the control's rule would choose": {
            BLOCKS[index]: sum(event["control_rule"]["index"] == index for event in events)
            for index in sorted({event["control_rule"]["index"] for event in events})},
        "the same by event, one block per seed": [
            " ".join(BLOCKS[run["growth"][number]["control_rule"]["index"]] for run in runs.values())
            for number in range(len(next(iter(runs.values()))["growth"]))],
    }


def stage_3_ablations(runs: Mapping[int, Run]) -> dict[str, float]:
    """Accuracy (points, mean over seeds) lost at the end without the channels of each event of stage 3.

    Test accuracy with recalibrated BatchNorm statistics, against the intact network recalibrated likewise.
    """
    lost: dict[str, list[float]] = {}
    for run in runs.values():
        reference = run["final_ablation"]["reference"]["recalibrated_accuracy"]
        for entry in run["final_ablation"]["events"]:
            (number,) = entry["events"]
            layer = run["growth"][number]["layer_index"]
            if layer in STAGE_3:
                lost.setdefault(f"event {number} {BLOCKS[layer]}", []).append(
                    100 * (reference - entry["recalibrated_accuracy"]))
    return {name: statistics.fmean(values) for name, values in lost.items()}


def gap_arms(adopted: Mapping[str, bool | None]) -> list[str]:
    """The arms with the spread sequence that later runs may start from: all that agree with what is adopted."""
    return [arm for arm, (spread, early, kept) in ARMS.items()
            if spread and adopted["early"] in (None, bool(early)) and adopted["kept"] in (None, bool(kept))]


def analyse(runs: Mapping[str, Mapping[int, Run]]) -> dict[str, Any]:
    """Apply the rules to the runs of each arm by seed (``ARMS`` and ``FIXED``).

    Raises
    ------
    ValueError
        if an arm does not hold exactly the planned seeds
    """
    for arm in (*ARMS, *FIXED):
        if sorted(runs[arm]) != list(SEEDS):
            raise ValueError(f"arm {arm}: seeds {sorted(runs[arm])}, planned {list(SEEDS)}")
    result: dict[str, Any] = {"values": {}, "contrasts": {}}
    for name, read in readouts().items():
        values = {arm: [read(runs[arm][seed]) for seed in SEEDS] for arm in (*ARMS, *FIXED)}
        result["values"][name] = values
        result["contrasts"][name] = {contrast: described(found) for contrast, found in contrasts(values).items()}
    primary = next(iter(readouts()))
    result |= decide(result["values"][primary])
    effects = {name: entry["estimate"].mean for name, entry in result["contrasts"][primary].items()}
    result["share of the prize"] = {"on average": effects["effect of spread"] / effects["E - F"]}
    for question, answers in result["conditional"].items():
        change, _by, other = question.partition(" by ")
        if change == "spread":
            result["share of the prize"] |= {
                f"{name} {other}": answer["estimate"].mean / effects["E - F"]
                for name, answer in zip(("without", "with"), answers, strict=True)}
    result["gap to E"] = gap_arms(result["adopted"]) if result["verdicts"]["spread"] == "collects most" else []
    result["events"] = {arm: events_summary({seed: runs[arm][seed] for seed in SEEDS}) for arm in NEW_ARMS}
    result["stage 3 ablations"] = {arm: stage_3_ablations(runs[arm]) for arm in NEW_ARMS if ARMS[arm][0]}
    return result


def shown(entry: Mapping[str, Any]) -> str:
    """An estimate as text: mean, 95% interval and standard deviation between seeds."""
    value = entry["estimate"]
    return f"{value.mean:+.4f} [{value.low95:+.4f}, {value.high95:+.4f}], SD {entry['deviation']:.4f}"


def report(result: Mapping[str, Any]) -> str:
    """The analysis as text."""
    lines = [f"{change}: {result['verdicts'][change] or 'no single answer, see the interactions below'}"
             for change in CHANGES]
    lines += [f"adopted for later runs, {change}: " + {True: "yes", False: "no", None: USER_DECIDES}[adopted]
              for change, adopted in result["adopted"].items()]
    lines.append(f"next: {result['next']}")
    main_contrasts = next(iter(result["contrasts"].values()))
    lines += [f"gap still left to E: E - {arm} {shown(main_contrasts[f'E - {arm}'])}" for arm in result["gap to E"]]
    for pair in result["interactions"]:
        lines += ["", f"{pair[0]} and {pair[1]} interact: "
                  + shown(main_contrasts[f"interaction {pair[0]} x {pair[1]}"])]
    for question, answers in result["conditional"].items():
        change, _by, other = question.partition(" by ")
        lines += [f"  {change} {name} {other}: {answer['answer']}, {shown(answer)}"
                  for name, answer in zip(("without", "with"), answers, strict=True)]
    if result["interactions"]:
        replaced = sorted({change for pair in result["interactions"] for change in pair}, key=CHANGES.index)
        lines.append("  these replace the averages: "
                     + "; ".join(f"{change}, {result['averages'][change]}" for change in replaced))
    for name, by_contrast in result["contrasts"].items():
        lines += ["", name]
        lines += [f"  {contrast}: {shown(entry)}" for contrast, entry in by_contrast.items()]
        lines.append("  means: " + ", ".join(
            f"{arm} {statistics.fmean(values):.4f}" for arm, values in result["values"][name].items()))
    primary, values = next(iter(result["values"].items()))
    lines += ["", f"{primary}, by seed"]
    lines += [f"  {arm}: " + " ".join(f"{value:.2f}" for value in values[arm]) for arm in values]
    lines += ["", "share of the prize that growing collects: " + ", ".join(
        f"{share:.2f} {name}" for name, share in result["share of the prize"].items())]
    for arm, summary in result["events"].items():
        lines += ["", f"growth events of {arm}, per seed or over all seeds"]
        lines += [f"  {name}: {' | '.join(value) if isinstance(value, list) else value}"
                  for name, value in summary.items()]
    for arm, lost in result["stage 3 ablations"].items():
        lines += ["", f"accuracy lost at the end without the stage 3 channels of an event, {arm}"]
        lines += [f"  {name}: {value:+.2f}" for name, value in lost.items()]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def arm_of(run: Run) -> str | None:
    """The arm of a new run, from its follow-up index (None: the replay of the control, or not of this stage)."""
    number, seed = divmod(run["config"]["followup_index"] - FIRST_INDEX, len(SEEDS))
    return NEW_ARMS[number] if 0 <= number < len(NEW_ARMS) and run["config"]["seed"] == seed else None


def load_references(fixed: Path, stage_pb: Path) -> dict[str, dict[int, Run]]:
    """The control and the fixed-width runs, by arm and seed.

    Raises
    ------
    ValueError
        if one of them did not finish
    """
    result: dict[str, dict[int, Run]] = {arm: {} for arm in ("C", *FIXED)}
    names = {name: arm for arm, name in FIXED.items()}
    for seed in SEEDS:
        result["C"][seed] = json.loads((stage_pb / width_analysis.STAGE_PB_NAME.format(seed=seed)).read_text())
    for path in sorted(fixed.glob("*.json")):
        run = json.loads(path.read_text())
        arm = names.get(width_analysis.arm_of(run) or "")
        if arm is not None and run["config"]["seed"] in SEEDS:
            result[arm][run["config"]["seed"]] = run
    unfinished = [f"{arm} seed {seed}" for arm, runs in result.items() for seed, run in runs.items()
                  if run["status"] != "done"]
    if unfinished:
        raise ValueError(f"not finished: {', '.join(unfinished)}")
    return result


def load(folder: Path, fixed: Path, stage_pb: Path) -> dict[str, dict[int, Run]]:
    """The runs of every arm, by arm and seed.

    Raises
    ------
    ValueError
        if a run did not finish, or two runs have the same arm and seed
    """
    runs = load_references(fixed, stage_pb) | {arm: {} for arm in NEW_ARMS}
    for path in sorted(folder.glob("*.json")):
        run = json.loads(path.read_text())
        arm, seed = arm_of(run), run["config"]["seed"]
        if arm is None:
            continue
        if run["status"] != "done" or seed in runs[arm]:
            raise ValueError(f"{path.name}: status {run['status']}, or a second run of its arm and seed")
        runs[arm][seed] = run
    return runs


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
    parser.add_argument("stage_pb", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    arguments = parser.parse_args(argv)
    result = analyse(load(arguments.runs, arguments.fixed, arguments.stage_pb))
    print(report(result))
    if arguments.output is not None:
        arguments.output.write_text(json.dumps(result, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
