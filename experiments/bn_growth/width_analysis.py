"""Analysis of the fixed-width networks (follow-up indices 498-517), fixed before any of them ran.

Usage::

    python width_analysis.py FOLDER_OF_RUNS FOLDER_OF_STAGE_PB_RUNS [--output FILE.json]

Apply it once, after ``width_health.py`` passed on every record of ``same`` and ``spread``. Three networks per seed,
seeds 0-9:

* ``grown``: stage PB's single-neuron run, grown by TINY (the control);
* ``same``: the widths that run ended with, trained from the first epoch without growth;
* ``spread``: as many parameters, spread over every block in the proportions of a ResNet-18, trained likewise.

The unit is the seed, contrasts are paired by seed, and the readout is the test accuracy after the last epoch, in
points. Rows are read from top to bottom; the first that holds is the verdict.

``spread - same``, what placement can win when all the width is there from the start:
    *prize*: the 95% interval lies above 0; *no prize*: its upper end is below ``PRIZE``; otherwise *unclear*.
``grown - same``, what growing costs as we practise it (width born late, optimizer resets, installs and weight
updates together):
    *growing costs accuracy*: the 95% interval lies below 0; otherwise *not shown to cost accuracy*. There is no
    verdict unless index 518 repeats the control of seed 0 bit for bit on another node: every control ran on margpu020,
    whose GPU is faulty.

Everything else that is printed is descriptive, and replaces neither verdict. A difference above ``SIZE_NOTE`` in
parameters or in multiply-adds is noted next to them.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from branch_analysis import Estimate, estimate
from branch_health import differences, summary

Run = Mapping[str, Any]

SEEDS = tuple(range(10))
#: Smallest prize, in points, that would make a choice of blocks worth testing.
PRIZE = 0.3
#: Relative difference in size above which a verdict is noted as one between networks of different sizes.
SIZE_NOTE = 0.15
#: Epochs whose test accuracy is described.
EPOCHS = (16, 20, 30, 40)
#: Input and output channels of the blocks, and the side of their output maps, in the order of the growing layers.
INPUTS = (64, 64, 128, 256, 64, 128, 256, 512)
OUTPUTS = (64, 128, 256, 512, 64, 128, 256, 512)
SIDES = (32, 32, 16, 8, 32, 32, 16, 8)
#: Parameters of the network whose blocks are all empty.
EMPTY_PARAMETERS = 183_754
ARMS = ("grown", "same", "spread")
#: The first follow-up index of each arm that is new.
FIRST_INDEX = {"same": 498, "spread": 508}
#: The follow-up index that repeats the control of seed 0.
REPEAT_INDEX = 518
WAITS = "no verdict, the control of seed 0 is not repeated"
#: Options that name a run and its files.
RUN_OPTIONS = frozenset({"followup_index", "output_dir", "replicate_tag"})
STAGE_PB_NAME = "resnet18_adam_V3_eval_seed{seed}_zwfix_gf1_single-k32_sqrt2_selcap16.json"


def parameters(widths: Sequence[int]) -> int:
    """Parameters of the network with these hidden widths."""
    return EMPTY_PARAMETERS + sum(
        width * (9 * (inputs + outputs) + 2) for width, inputs, outputs in zip(widths, INPUTS, OUTPUTS, strict=True))


def multiply_adds(widths: Sequence[int]) -> int:
    """Multiply-adds per image that these hidden widths add to the network whose blocks are all empty."""
    return sum(width * 9 * (inputs + outputs) * side**2
               for width, inputs, outputs, side in zip(widths, INPUTS, OUTPUTS, SIDES, strict=True))


def grown_widths(run: Run) -> list[int]:
    """Final hidden widths of a run grown from empty blocks."""
    widths = [0] * len(OUTPUTS)
    for event in run["growth"]:
        if not event["rejected"]:
            widths[event["layer_index"]] += event["added_neurons"]
    return widths


def spread(widths: Sequence[int]) -> list[int]:
    """As many parameters as ``widths``, with every block at the same share of its full width, rounded."""
    share = (parameters(widths) - EMPTY_PARAMETERS) / (parameters(OUTPUTS) - EMPTY_PARAMETERS)
    return [round(share * channels) for channels in OUTPUTS]


def placement_verdict(difference: Estimate) -> str:
    """Verdict on ``spread - same``."""
    if difference.low95 > 0:
        return "prize"
    return "no prize" if difference.high95 < PRIZE else "unclear"


def growing_verdict(difference: Estimate) -> str:
    """Verdict on ``grown - same``."""
    return "growing costs accuracy" if difference.high95 < 0 else "growing is not shown to cost accuracy"


def repeat_problems(run: Run, control: Run) -> list[str]:
    """Differences between the control and its repeat, which must have run on another node."""
    problems = []
    if run["environment"]["host"] == control["environment"]["host"]:
        problems.append("the repeat ran on the control's node")
    options, asked = run["config"], control["config"]
    problems += [f"option {name}" for name in asked if name not in RUN_OPTIONS and options[name] != asked[name]]
    problems += [f"option {name}" for name in options
                 if name not in asked and name not in RUN_OPTIONS and options[name] not in (None, "", False)]
    ignored = {"run", "config", "environment"}
    ours, theirs = ({key: value for key, value in record.items() if key not in ignored} for record in (run, control))
    if "data_order" not in control:
        # Recorded since the fixed-width runs.
        ours.pop("data_order", None)
    return problems + summary("repeat", differences(ours, theirs))


def size_notes(sizes: Mapping[str, Mapping[str, float]], first: str, second: str) -> list[str]:
    """What to note about the sizes of two arms, from their means over seeds."""
    ratios = {measure: sizes[first][measure] / sizes[second][measure] for measure in sizes[first]}
    return [f"{first} has {ratio:.2f} times the {measure} of {second}"
            for measure, ratio in ratios.items() if abs(ratio - 1) > SIZE_NOTE]


def readouts() -> dict[str, Callable[[Run], float]]:
    """What is read from a run, by name. The first one is primary."""
    def accuracy_at(epoch: int) -> Callable[[Run], float]:
        return lambda run: 100 * run["epochs"][epoch - 1]["test_accuracy"]

    return {
        "final test accuracy, points": lambda run: 100 * run["final_test"]["accuracy"],
        "final test accuracy with recalibrated BatchNorm, points":
            lambda run: 100 * run["final_ablation"]["reference"]["recalibrated_accuracy"],
        "final test loss": lambda run: run["final_test"]["loss"],
        "training loss of the last epoch": lambda run: run["epochs"][-1]["train_loss"],
        **{f"test accuracy at epoch {epoch}, points": accuracy_at(epoch) for epoch in EPOCHS},
    }


def analyse(runs: Mapping[str, Mapping[int, Run]], repeat: Run | None) -> dict[str, Any]:
    """Apply the rules to the runs of each arm by seed. ``repeat`` is index 518, None if it is missing.

    Raises
    ------
    ValueError
        if an arm does not hold exactly the planned seeds
    """
    for arm in ARMS:
        if sorted(runs[arm]) != list(SEEDS):
            raise ValueError(f"arm {arm}: seeds {sorted(runs[arm])}, planned {list(SEEDS)}")
    widths = {arm: {seed: grown_widths(run) if arm == "grown" else run["hidden_widths"]
                    for seed, run in runs[arm].items()} for arm in ARMS}
    sizes = {arm: {"parameters": statistics.fmean(map(parameters, widths[arm].values())),
                   "added multiply-adds": statistics.fmean(map(multiply_adds, widths[arm].values()))} for arm in ARMS}
    result: dict[str, Any] = {"sizes": sizes, "contrasts": {}, "readouts": {}}
    for name, read in readouts().items():
        values = {arm: [read(runs[arm][seed]) for seed in SEEDS] for arm in ARMS}
        result["readouts"][name] = values
        for first, second in (("spread", "same"), ("grown", "same"), ("spread", "grown")):
            differences = [one - other for one, other in zip(values[first], values[second])]
            result["contrasts"].setdefault(f"{first} - {second}", {})[name] = {
                "estimate": estimate(differences), "deviation": statistics.stdev(differences)}
    primary = next(iter(readouts()))
    result["verdicts"] = {
        "spread - same": placement_verdict(result["contrasts"]["spread - same"][primary]["estimate"]),
        "grown - same": growing_verdict(result["contrasts"]["grown - same"][primary]["estimate"]),
    }
    problems = repeat_problems(repeat, runs["grown"][0]) if repeat is not None else ["index 518 is missing"]
    if problems:
        result["verdicts"]["grown - same"] = f"{WAITS} ({'; '.join(problems)})"
    result["notes"] = {contrast: size_notes(sizes, *contrast.split(" - ")) for contrast in result["contrasts"]}
    return result


def report(result: Mapping[str, Any]) -> str:
    """The analysis as text."""
    lines = [f"{contrast}: {verdict}" for contrast, verdict in result["verdicts"].items()]
    for contrast, by_readout in result["contrasts"].items():
        lines += ["", contrast + ("" if contrast in result["verdicts"] else " (descriptive)")]
        lines += [f"  note: {note}" for note in result["notes"][contrast]]
        for name, entry in by_readout.items():
            value = entry["estimate"]
            lines.append(f"  {name}: {value.mean:+.4f} [{value.low95:+.4f}, {value.high95:+.4f}], "
                         f"SD {entry['deviation']:.4f}, n = {value.n}")
    lines += ["", "means over seeds"]
    lines += [f"  {arm}: " + ", ".join(f"{size / 1e6:.2f} M {measure}" for measure, size in sizes.items())
              for arm, sizes in result["sizes"].items()]
    primary, values = next(iter(result["readouts"].items()))
    lines += ["", f"{primary}, by seed"]
    lines += [f"  {arm}: " + " ".join(f"{value:.2f}" for value in values[arm]) for arm in ARMS]
    return "\n".join(lines)


def arm_of(run: Run) -> str | None:
    """The arm of a new run, from its follow-up index (None: not one of the analysis)."""
    index = run["config"]["followup_index"]
    return next((arm for arm, first in FIRST_INDEX.items() if first <= index < first + len(SEEDS)), None)


def load(folder: Path, stage_pb: Path) -> tuple[dict[str, dict[int, Run]], Run | None]:
    """The runs of the three arms by seed, and the repeat of the control (None if it is missing).

    Raises
    ------
    ValueError
        if a run did not finish, or two runs have the same arm and seed
    """
    repeat = None
    runs: dict[str, dict[int, Run]] = {arm: {} for arm in ARMS}
    for seed in SEEDS:
        runs["grown"][seed] = json.loads((stage_pb / STAGE_PB_NAME.format(seed=seed)).read_text())
    for path in sorted(folder.glob("*.json")):
        run = json.loads(path.read_text())
        arm, seed = arm_of(run), run["config"]["seed"]
        if run["config"]["followup_index"] == REPEAT_INDEX:
            repeat = run
        if arm is None:
            continue
        if run["status"] != "done" or seed in runs[arm]:
            raise ValueError(f"{path.name}: status {run['status']}, or a second run of its arm and seed")
        runs[arm][seed] = run
    return runs, repeat


def main(argv: Sequence[str] | None = None) -> int:
    """Print the analysis, and write it if asked to.

    Returns
    -------
    int
        exit code
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", type=Path)
    parser.add_argument("stage_pb", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    arguments = parser.parse_args(argv)
    result = analyse(*load(arguments.runs, arguments.stage_pb))
    print(report(result))
    if arguments.output is not None:
        arguments.output.write_text(json.dumps(result, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
