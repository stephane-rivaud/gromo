"""Analysis of the early-block runs (follow-up indices 581-598), fixed before any of them ran.

Usage::

    python early_blocks_analysis.py RUNS LATE_CHANNEL_RUNS FIXED_WIDTH_RUNS PROCEDURE_RUNS [--output FILE.json]

The arguments are folders. Apply it once, after ``early_blocks_health.py`` passed on every record. A network on the
spread widths whose random channels all open late (``GD``, indices 574-579) ends about a point below the same network
with every channel from the start (``E``, 508-513). The new arms (seeds 0-5) remove one of the late things at a time:

* ``B``: the first channels of every block from the start, the later ones after epochs 9-20, as in GD;
* ``W``: each block opens once, at its full width, after epochs 1-8, when GD first opens it;
* ``N``: the first channels from the start, the later ones never.

The unit is the seed and the readout is the test accuracy after the last epoch, in points. A contrast is above (below)
0 if its whole 95% interval is. With the midpoint of E and GD taken per seed:

``B - midpoint``   above 0: B *recovers most of the gap*; below 0: *less than half*; otherwise *unclear*.
``B - GD``         above 0: early blocks help.
``E - B``          above 0: something is still lost with early blocks (B's 20 restarts of Adam included).
``W - GD``         above 0: earlier widening helps.
``B - N``          above 0: late widening *pays*; else upper end below ``WORTH_HAVING``: *worth little*; else
                   *unclear*.
``N - midpoint``   above 0: N recovers most, so neither the restarts nor the missing width cost much.

The next step is the first row of ``next_step`` that applies. Everything else that is printed is descriptive and
replaces no verdict.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import opening_analysis
import width_analysis
from branch_analysis import Estimate, estimate
from opening_analysis import REPEAT, lost_without, plain, sequences
from procedure_analysis import described, readouts, shown

Run = Mapping[str, Any]
#: Values of one readout: arm, then one number per seed.
Values = Mapping[str, Sequence[float]]

SEEDS = tuple(range(6))
ARMS = ("B", "W", "N")
FIRST_INDEX = 581
#: The runs they are compared with: every channel from the start, every channel late (random, then TINY's), and TINY's
#: early runs on the control's sequence.
REFERENCES = ("E", "GD", "GT", "T")
#: Smallest gain from late widening, in points, that is worth having.
WORTH_HAVING = 0.3
MOST, LESS, UNCLEAR = "recovers most of the gap", "recovers less than half of the gap", "unclear"
PAYS, LITTLE = "late widening pays", "late widening is worth little"
#: The contrasts that the rules read.
B_MIDPOINT, B_LATE, E_B = "B - midpoint of E and GD", "B - GD", "E - B"
W_LATE, B_N, N_MIDPOINT = "W - GD", "B - N", "N - midpoint of E and GD"
THE_USER_DECIDES = "report; the user decides"


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


class Verdicts(NamedTuple):
    """The answers that decide the next step."""

    #: How much of the gap B recovers: ``MOST``, ``LESS`` or ``UNCLEAR``.
    early_blocks: str
    #: Whether B is better than GD, E better than B, and W better than GD.
    blocks_help: bool
    still_lost: bool
    widening_helps: bool
    #: What late widening is worth: ``PAYS``, ``LITTLE`` or ``UNCLEAR``.
    late_widening: str
    #: Whether N, which never widens, recovers most of the gap.
    thin_recovers: bool


def contrasts(values: Values) -> dict[str, list[float]]:
    """Every difference that is reported, per seed. The first six are those that the rules read."""
    def difference(first: Sequence[float], second: Sequence[float]) -> list[float]:
        return [one - other for one, other in zip(first, second, strict=True)]

    midpoint = [(early + late) / 2 for early, late in zip(values["E"], values["GD"], strict=True)]
    pairs = (("E", "GD"), ("E", "N"), ("E", "W"), ("B", "W"), ("N", "GT"), ("N", "T"))
    return {
        B_MIDPOINT: difference(values["B"], midpoint), B_LATE: difference(values["B"], values["GD"]),
        E_B: difference(values["E"], values["B"]), W_LATE: difference(values["W"], values["GD"]),
        B_N: difference(values["B"], values["N"]), N_MIDPOINT: difference(values["N"], midpoint),
        **{f"{first} - {second}": difference(values[first], values[second]) for first, second in pairs},
    }


def verdicts(found: Mapping[str, Estimate]) -> Verdicts:
    """The answers, from the estimates of the contrasts."""
    def above(name: str) -> bool:
        return found[name].low95 > 0

    return Verdicts(
        early_blocks=MOST if above(B_MIDPOINT) else LESS if found[B_MIDPOINT].high95 < 0 else UNCLEAR,
        blocks_help=above(B_LATE), still_lost=above(E_B), widening_helps=above(W_LATE),
        late_widening=PAYS if above(B_N) else LITTLE if found[B_N].high95 < WORTH_HAVING else UNCLEAR,
        thin_recovers=above(N_MIDPOINT),
    )


def next_step(answers: Verdicts) -> tuple[int, str]:
    """The row of the plan's table that applies, the first one from the top, and its next step."""
    def unless_thin(step: str) -> str:
        return f"{step} (but N recovers most, so the user decides first)" if answers.thin_recovers else step

    if answers.early_blocks == MOST:
        if answers.late_widening == PAYS:
            return 1, ("blocks must exist early, widening can wait: from the thin start with every block open, let "
                       "TINY choose block and amount")
        if answers.late_widening == LITTLE:
            return 2, "stop widening tests at this size, and read E - N for what early width is worth"
        return 3, "keep the thin start; the value of late widening stays open; the user decides"
    if answers.blocks_help and answers.still_lost:
        return 4, unless_thin("both cost: every block open from the start and widening finished earlier, with E "
                              "restarted 20 times as the control")
    if answers.widening_helps and not answers.blocks_help:
        return 5, unless_thin("late widening is the cost: fewer and earlier widenings")
    if answers.early_blocks == LESS and not answers.widening_helps:
        step = "a cost of opening late at all: test a longer schedule, or all openings in the first few epochs"
        return 6, step if answers.thin_recovers else f"run E with 20 restarts first; if they cost little, {step}"
    return 7, THE_USER_DECIDES


def decide(values: Values) -> dict[str, Any]:
    """Apply the rules to the primary readout.

    Returns
    -------
    dict[str, Any]
        ``verdicts`` (the fields of ``Verdicts``), ``row`` (of the plan's table) and ``next``
    """
    answers = verdicts({name: estimate(differences) for name, differences in contrasts(values).items()})
    row, step = next_step(answers)
    return {"verdicts": answers._asdict(), "row": row, "next": step}


# ---------------------------------------------------------------------------
# Descriptions
# ---------------------------------------------------------------------------


def lost_without_later(runs: Mapping[int, Run]) -> float:
    """Accuracy (points, mean over seeds) lost at the end without all the channels that widened a block.

    Test accuracy with recalibrated BatchNorm statistics, against the intact network recalibrated likewise.
    """
    records = [run["final_ablation"] for run in runs.values()]
    return statistics.fmean(100 * (record["reference"]["recalibrated_accuracy"]
                                   - record["groups"]["regrowths"]["recalibrated_accuracy"]) for record in records)


def open_parameters(runs: Mapping[int, Run]) -> float:
    """Parameters of the network without its closed channels, mean over seeds."""
    return statistics.fmean(width_analysis.parameters(run["open_channels"]) for run in runs.values())


def analyse(runs: Mapping[str, Mapping[int, Run]]) -> dict[str, Any]:
    """Apply the rules to the runs of each arm by seed (``ARMS`` and ``REFERENCES``; ``REPEAT`` if it is there).

    Raises
    ------
    ValueError
        if an arm does not hold exactly the planned seeds
    """
    for arm in (*ARMS, *REFERENCES):
        if sorted(runs[arm]) != list(SEEDS):
            raise ValueError(f"arm {arm}: seeds {sorted(runs[arm])}, planned {list(SEEDS)}")
    result: dict[str, Any] = {"values": {}, "contrasts": {}}
    for name, read in readouts().items():
        values = {arm: [read(runs[arm][seed]) for seed in SEEDS] for arm in (*REFERENCES, *ARMS)}
        result["values"][name] = values
        result["contrasts"][name] = {contrast: described(found) for contrast, found in contrasts(values).items()}
    result |= decide(next(iter(result["values"].values())))
    result["open parameters"] = {arm: open_parameters(runs[arm]) for arm in ("GD", *ARMS)}
    result["lost without an event's channels"] = {
        arm: lost_without(runs[arm]) for arm in ("GD", *ARMS, REPEAT) if runs.get(arm)}
    result["lost without the later channels"] = {
        arm: lost_without_later(runs[arm]) for arm in ("GD", "B", REPEAT) if runs.get(arm)}
    result["blocks"] = {arm: sequences(runs[arm]) for arm in ("GD", *ARMS)}
    return result


def report(result: Mapping[str, Any]) -> str:
    """The analysis as text."""
    answers = Verdicts(**result["verdicts"])
    lines = [
        f"early blocks (B): {answers.early_blocks}",
        f"  B better than GD: {answers.blocks_help}; E better than B: {answers.still_lost}",
        f"earlier widening (W) better than GD: {answers.widening_helps}",
        f"late widening (B - N): {answers.late_widening}",
        f"  N recovers most of the gap: {answers.thin_recovers}",
        f"row {result['row']}: {result['next']}",
        "", "B - W below: W still has about half of the lateness of the widenings, so a value near 0 means that late",
        "widening costs about twice as much as late blocks.",
    ]
    for name, by_contrast in result["contrasts"].items():
        lines += ["", name]
        lines += [f"  {contrast}: {shown(entry)}" for contrast, entry in by_contrast.items()]
        lines.append("  means: " + ", ".join(
            f"{arm} {statistics.fmean(values):.4f}" for arm, values in result["values"][name].items()))
    primary, values = next(iter(result["values"].items()))
    lines += ["", f"{primary}, by seed"]
    lines += [f"  {arm}: " + " ".join(f"{value:.2f}" for value in values[arm]) for arm in values]
    lines += ["", "parameters without the closed channels, mean over seeds: " + ", ".join(
        f"{arm} {count:,.0f}" for arm, count in result["open parameters"].items())]
    lines += ["", "blocks of the events"]
    lines += [f"  {arm}, {seeds}: " + " ".join(blocks) for arm, found in result["blocks"].items()
              for seeds, blocks in found.items()]
    lines += ["", "accuracy lost at the end without the channels of each event, points, means over seeds. An event of "
              "W is a whole block, so its numbers for stages 2 and 3 do not compare event by event."]
    lines += [f"  {arm}: " + " ".join(f"{value:+.2f}" for value in lost)
              for arm, lost in result["lost without an event's channels"].items()]
    lines += ["", "accuracy lost at the end without all the later channels (events 9-20), points, means over seeds"]
    lines += [f"  {arm}: {lost:+.2f}" for arm, lost in result["lost without the later channels"].items()]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def arm_of(run: Run) -> str | None:
    """The arm of a new run, from its follow-up index (None: not of this stage)."""
    number, seed = divmod(run["config"]["followup_index"] - FIRST_INDEX, len(SEEDS))
    return ARMS[number] if 0 <= number < len(ARMS) and run["config"]["seed"] == seed else None


def by_seed(folder: Path, arms: Sequence[str], find: Any) -> dict[str, dict[int, Run]]:
    """The runs of some arms in a folder, by arm and seed. ``find`` names the arm of a run.

    Raises
    ------
    ValueError
        if one of them did not finish, or two have the same arm and seed
    """
    result: dict[str, dict[int, Run]] = {arm: {} for arm in arms}
    for path in sorted(folder.glob("*.json")):
        run = json.loads(path.read_text())
        arm, seed = find(run), run["config"]["seed"]
        if arm not in result:
            continue
        if run["status"] != "done" or seed in result[arm]:
            raise ValueError(f"{path.name}: status {run['status']}, or a second run of its arm and seed")
        result[arm][seed] = run
    return result


def late_runs(folder: Path) -> dict[int, Run]:
    """GD's runs by seed.

    Raises
    ------
    ValueError
        if they are not one finished run of every seed
    """
    runs = by_seed(folder, ("GD",), opening_analysis.arm_of)["GD"]
    if sorted(runs) != list(SEEDS):
        raise ValueError(f"GD: seeds {sorted(runs)}, planned {list(SEEDS)}")
    return runs


def load(folder: Path, late: Path, fixed: Path, procedure: Path) -> dict[str, dict[int, Run]]:
    """The runs of every arm and reference, by arm and seed, and the repeat of ``E`` if it is there."""
    known = opening_analysis.load(late, fixed, procedure)
    return by_seed(folder, ARMS, arm_of) | {arm: known[arm] for arm in (*REFERENCES, REPEAT)}


def main(argv: Sequence[str] | None = None) -> int:
    """Print the analysis, and write it if asked to.

    Returns
    -------
    int
        exit code
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ("runs", "late", "fixed", "procedure"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--output", type=Path, default=None)
    arguments = parser.parse_args(argv)
    result = analyse(load(arguments.runs, arguments.late, arguments.fixed, arguments.procedure))
    print(report(result))
    if arguments.output is not None:
        arguments.output.write_text(json.dumps(plain(result), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
