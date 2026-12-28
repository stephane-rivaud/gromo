"""CPU checks of the runs with TINY's widths (follow-up indices 623-655), on small random images.

Usage::

    PYTHONPATH=src python experiments/bn_growth/checks/tiny_widths_compare.py --old-harness <file> [--part NAME]

``<file>`` is ``cifar_growth.py`` of commit 97135289, which made the last finished runs. Without ``--part``, every entry
of ``PARTS`` runs in turn; the parts do not depend on each other. Exit code 0 only if every check passes. They need no
cluster and no data set. ``arguments`` holds for commit 3485add5 only: it pins the last index and the options.

* ``arguments`` parses only: indices 0-622 keep their options and names, the new ones are the plan's, and options that
  do not belong together are refused.
* ``old-runs`` trains small growing, fixed-width and opening networks with both harnesses: every weight is the same.
* ``start`` builds the thin networks at their real widths, and compares them with BW's masked ones.
* ``steps`` recomputes the size of the growth steps, whatever the choices.
* ``grown`` runs the growing arm on a network with few channels, at four growth steps, and checks the record, what each
  step saw, and the choice against proposals made for each block alone. ``grown-whole`` does it with the plan's 24
  steps (several minutes: a step decomposes matrices of up to 4608 rows).
* ``repeats`` runs it again, in smaller statistics batches too, and lets P read its widths and the analysis its record.
* ``faults-*`` run copies of the harness with one fault each, which the checks of ``grown`` must catch.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import tempfile
import traceback
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sign_compare as shared  # noqa: E402
import tiny_widths_analysis as analysis  # noqa: E402
import tiny_widths_health as health  # noqa: E402
import width_analysis  # noqa: E402
from branch_compare import refusal, report, synthetic_images  # noqa: E402
from branch_health import VOLATILE, differences, index_list, summary, without  # noqa: E402
from width_compare import Fault  # noqa: E402


HARNESS = shared.HARNESS
check, module = shared.check, shared.module
#: First new index, and the number of all indices.
FIRST, INDICES = 623, 656
#: Follow-up indices of ``E``, ``BW`` and TINY's early run, for seed 0.
FIXED, WIDENED, EARLY = 508, 609, 537
#: Options that the harness has gained since 97135289, at their defaults.
NEW_KEYS = {"start_widths": None, "target_widths": None, "first_growth_epoch": 1, "growths_per_date": 1,
            "widths_from_index": None}
NEW_OPTIONS = NEW_KEYS | {"split_statistics": None, "widths_source_dir": None}
#: The array ranges that ``run_followup.sbatch`` names: the GPU trial (without P), the other grown and split runs, P.
RANGES = ("623-624,643,653-655", "625-632,644-652", "633-642")
#: The hidden widths at the start of the small networks.
SMALL_START = "2,2,2,2,2,2,2,2"
#: Epochs and steps per epoch of the small runs, and the side of their images.
EPOCHS, BATCHES, SIDE, TEST_IMAGES = 23, 2, 8, 60
SMALL = ["--device", "cpu", "--epochs", str(EPOCHS), "--batch-size", "16", "--limit-train-batches", str(BATCHES),
         "--stats-batches", "3", "--scoring-batches", "2", "--scoring-batch-size", "32", "--eval-batch-size", "30",
         "--ablation-recalibration-batches", "1"]
#: What small runs on noise need not do.
UNTRAINED = "the training loss did not fall"


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------


def index_problems(harness: Any, old: Any) -> list[str]:
    """Finished follow-up indices whose options or run name changed, with and without ``--smoke``."""
    before, after = old.followup_configurations(), harness.followup_configurations()
    problems = [] if len(before) == FIRST else [f"{len(before)} old indices"]
    for index, configuration in enumerate(before):
        if after[index] != configuration | NEW_KEYS:
            problems.append(f"configuration {index}")
        for smoke in ([], ["--smoke"]):
            options = [*smoke, "--followup-index", str(index)]
            parsed, parsed_before = harness.parse_arguments(options), old.parse_arguments(options)
            if vars(parsed) != vars(parsed_before) | NEW_OPTIONS or harness.run_name(parsed) != old.run_name(
                    parsed_before):
                problems.append(f"options or name of {index} {smoke}")
    return problems


def stage_problems(parsed: Sequence[argparse.Namespace], old: Any) -> list[str]:
    """New indices whose options are not what the health check derives from the finished runs' options."""
    problems = []
    for index in range(FIRST, INDICES):
        arguments = parsed[index]
        seed, arm = arguments.seed, analysis.arm_of({"config": vars(arguments)})
        fixed, widened, early = parsed[FIXED + seed], parsed[WIDENED + seed], parsed[EARLY]
        target = [int(width) for width in fixed.hidden_widths.split(",")]
        start = [int(amount) for amount in widened.open_amounts.split(",")[:health.BLOCKS]]
        if arm is None:
            original = analysis.REPEATS[index]
            expected = vars(old.parse_arguments(["--followup-index", str(original)])) | NEW_OPTIONS | {
                "stop_after_epoch": health.REPEATED_EPOCHS}
        elif arm == "TG":
            expected = vars(early) | health.grown_options(seed, start, target)
        elif arm == "R":
            expected = vars(fixed) | {"hidden_widths": health.as_text(health.even_split(start, target))}
        else:
            expected = vars(fixed) | {"hidden_widths": None, "widths_from_index": FIRST + seed}
        expected |= {"followup_index": index}
        # The records of the finished runs have none of the new options, and the health check must accept the rest.
        before = early if arm == "TG" else fixed if arm else parsed[analysis.REPEATS[index]]
        record = {"config": {name: value for name, value in vars(before).items() if name not in NEW_OPTIONS}}
        changed = (health.grown_options(seed, start, target) if arm == "TG" else health.NEUTRAL_OPTIONS | (
            {"stop_after_epoch": health.REPEATED_EPOCHS} if arm is None else
            {name: vars(arguments)[name] for name in ("hidden_widths", "widths_from_index")}))
        problems += [f"{index}: the health check finds {problem}" for problem in health.option_problems(
            {"config": vars(arguments)}, record, changed)]
        problems += [f"{index}: option {name}" for name, value in vars(arguments).items() if value != expected[name]]
    return problems


#: Options that do not belong together, added to those of index 623.
REFUSED = {
    "a start without a target": {"target_widths": None}, "a start above the target": {"target_widths": "9" + ",99" * 7},
    "an empty block at the start": {"start_widths": "0" + ",11" * 7}, "seven blocks": {"start_widths": "9" + ",9" * 6},
    "another choice": {"select_by": "score"}, "a threshold": {"statistical_threshold": 1e-3},
    "pair records": {"pair_records": True}, "forced layers": {"force_layers": "0,1"},
    "fixed widths": {"hidden_widths": "9" + ",9" * 7}, "no growth": {"first_growth_epoch": 9},
    "steps of less than one channel": {"growths_per_date": 400}, "no step": {"growths_per_date": 0},
    "SGD": {"optimizer": "sgd"}, "a selection cap": {"selection_cap": 4},
    "a source of widths": {"widths_from_index": 3},
}


def refused(harness: Any, changes: Mapping[str, Any]) -> bool:
    """Whether the harness refuses the options of index 623 with these changes."""
    configurations = harness.followup_configurations()
    changed = configurations[FIRST] | changes
    original = harness.followup_configurations
    harness.followup_configurations = lambda: [changed]
    try:
        return bool(refusal(harness, ["--followup-index", "0"]))
    finally:
        harness.followup_configurations = original


def check_arguments(old_harness: Path) -> None:
    """The finished indices, the new ones, the refusals and the submit script. Trains nothing."""
    harness, old = module(HARNESS, "harness_arguments"), module(old_harness, "harness_old")
    report("indices 0-622 are unchanged, names included", index_problems(harness, old))
    number = len(harness.followup_configurations())
    check("the last index is 655", number == INDICES, f"{number} indices")
    parsed = [harness.parse_arguments(["--followup-index", str(index)]) for index in range(number)]
    report("indices 623-655 are the plan's", stage_problems(parsed, old))
    arms = [(analysis.arm_of({"config": vars(arguments)}), arguments.seed) for arguments in parsed[FIRST:]]
    check("they are TG, P and R of ten seeds, and three repeats", arms == [
        *((arm, seed) for arm in ("TG", "P", "R") for seed in range(10)), *[(None, 0)] * 3])
    names = [harness.run_name(arguments) for arguments in parsed]
    check("the 33 new run names are new",
          len(set(names[FIRST:])) == INDICES - FIRST and not set(names[FIRST:]) & set(names[:FIRST]))
    check("the options of index 623 are accepted", not refused(harness, {}))
    report("options that do not belong together are refused",
           [name for name, changes in REFUSED.items() if not refused(harness, changes)])
    check("--first-growth-epoch needs the new rule", bool(refusal(harness, ["--first-growth-epoch", "3"])))
    check("--restart-dates still needs fixed widths or a start",
          bool(refusal(harness, ["--optimizer", "adam", "--restart-dates", "1,4"])))
    script = (HARNESS.parent / "run_followup.sbatch").read_text()
    check("the submit script names the trial, the other grown and split runs, and P", all(
        f"--array={ranges}" in script for ranges in RANGES) and sorted(
            index for ranges in RANGES for index in index_list(ranges)) == list(range(FIRST, INDICES)))


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


class Schedule(NamedTuple):
    """When the growing arm grows in a check, and the hidden widths whose size it ends at."""

    dates: range
    steps_per_date: int
    target: str

    def apply(self) -> None:
        """Make the health check expect these growth steps."""
        health.DATES, health.STEPS_PER_DATE = self.dates, self.steps_per_date
        health.STEPS = len(self.dates) * self.steps_per_date


#: The plan's growth steps; two dates of two steps; and one date, for what needs no training between steps.
WHOLE = Schedule(health.DATES, health.STEPS_PER_DATE, "40,30,20,14,40,20,12,10")
MIDDLE = Schedule(range(3, 5), 2, "8,6,5,5,8,5,4,4")
SHORT = MIDDLE._replace(dates=range(3, 4))


class Step(NamedTuple):
    """What one growth step saw and did."""

    statistics: list[str]
    scoring: str
    amounts: tuple[int, ...] | None
    #: The network before the step.
    before: dict[str, torch.Tensor]
    after: dict[str, torch.Tensor]
    #: The new-channels part of every block's score, from a proposal of the block's own amount.
    alone: list[float]


class Watched(NamedTuple):
    """A run on small images: its record, the error that ended it, its steps, and its weights at the end of epochs."""

    record: dict[str, Any]
    error: str
    steps: list[Step]
    epochs: list[dict[str, torch.Tensor]]


def snapshot(model: Any) -> dict[str, torch.Tensor]:
    """A copy of every parameter and buffer."""
    return {name: tensor.detach().clone() for name, tensor in (*model.named_parameters(), *model.named_buffers())}


def scores_alone(harness: Any, network: Any, arguments: Any, inputs: Any) -> list[float]:
    """The new-channels part of every block's score, each from a proposal of that block alone, at its own amount.

    The statistics are collected again, on a copy, and ``equal_cost_choice`` is not used.
    """
    model, found = copy.deepcopy(network.model), []
    model.set_growing_layers(scheduling_method="all")
    with harness.growth_mode(model, arguments.scoring):
        model.init_computation()
        for images, labels in inputs.statistics:
            model.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(model(images), labels, reduction="sum").backward()
            model.update_computation()
        for layer, amount in zip(model._growing_layers, inputs.amounts, strict=True):
            layer.compute_optimal_updates(maximum_added_neurons=amount, statistical_threshold=0.0, dtype=torch.float32)
            found.append(float(harness.growth_target(layer)[1].new_neurons_fo_improvement))
    return found


def watched(path: Path, options: Sequence[str], alone: bool = False, folder: Path | None = None) -> Watched:
    """Run a harness on small synthetic images, and record what its growth steps see.

    With ``alone``, ``scores_alone`` is computed at every step. The record is kept in ``folder``.
    """
    harness = module(path, f"harness_{abs(hash((str(path), *options)))}")
    steps: list[Step] = []
    epochs: list[dict[str, torch.Tensor]] = []
    grow_network, finish_epoch = harness.grow_network, harness.finish_epoch

    def small_images(*_arguments: Any) -> dict[str, torch.Tensor]:
        data = synthetic_images(0)
        return {name: (value[..., :SIDE, :SIDE] if name.endswith("_x") else value)[
            : TEST_IMAGES if name.startswith("test") else None] for name, value in data.items()}

    def recorded_growth(network: Any, arguments: Any, data: Any, inputs: Any, *others: Any) -> Any:
        before, amounts = snapshot(network.model), getattr(inputs, "amounts", None)
        scores = scores_alone(harness, network, arguments, inputs) if alone else []
        statistics = [harness.digest(batch) for batch in inputs.statistics]
        scoring = harness.digest([tensor for batch in inputs.scoring for tensor in batch])
        record = grow_network(network, arguments, data, inputs, *others)
        steps.append(Step(statistics, scoring, amounts, before, snapshot(network.model), scores))
        return record

    def recorded_epoch(network: Any, *others: Any) -> Any:
        epochs.append(snapshot(network.model))
        return finish_epoch(network, *others)

    harness.find_cifar10 = lambda _root, _download: Path(".")
    harness.load_cifar10 = small_images
    harness.grow_network, harness.finish_epoch = recorded_growth, recorded_epoch
    message, error = refusal(harness, list(options)), ""
    if message:
        raise ValueError(message)
    with tempfile.TemporaryDirectory() as temporary:
        target = folder or Path(temporary)
        before = set(target.glob("*.json"))
        try:
            harness.main([*options, "--output-dir", str(target)])
        except Exception as raised:  # the caller decides what a failure means
            error = f"{type(raised).__name__}: {raised}"
        (written,) = set(target.glob("*.json")) - before
        return Watched(json.loads(written.read_text()), error, steps, epochs)


def same_tensors(ours: Mapping[str, torch.Tensor], theirs: Mapping[str, torch.Tensor]) -> bool:
    """Whether two snapshots are equal to the last bit."""
    return ours.keys() == theirs.keys() and all(torch.equal(value, theirs[name]) for name, value in ours.items())


ADAM = ["--model", "resnet18", "--optimizer", "adam", "--variant", "V3", "--scoring", "eval", "--zero-width-bn-fix",
        "--final-ablation"]
#: Small runs of the kinds that finished, by name.
OLD_KINDS = {
    "TINY's own choice": [*ADAM, "--growth-every", "2", "--last-growth-epoch", "4", "--max-added-neurons", "3",
                          "--identity-gain-floor", "1.0", "--pair-records"],
    "forced layers and amounts": [
        *ADAM, "--growth-every", "1", "--last-growth-epoch", "5", "--force-layers", "0,3,3,7,0", "--growth-amounts",
        "3,2,2,2,1", "--statistical-threshold", "0", "--identity-gain-floor", "1.0", "--control-image-order", "2,6"],
    "fixed widths": [*ADAM, "--hidden-widths", "5,4,3,3,5,4,3,3"],
    "channels that open": [
        *ADAM, "--hidden-widths", "5,0,0,7,0,0,0,0", "--open-layers", "0,3,3", "--open-amounts", "5,4,3",
        "--open-epochs", "0,1,3", "--open-start", "default", "--start-from-growing", "--restart-dates", "1,4"],
}


def check_old_runs(old_harness: Path) -> None:
    """Runs of the finished kinds are the old harness's, bit for bit."""
    for name, options in OLD_KINDS.items():
        options = [*SMALL, *options, "--epochs", "7"]
        ours, theirs = watched(HARNESS, options), watched(old_harness, options)
        problems = [error for error in (ours.error, theirs.error) if error]
        left_out = ("config", "environment")
        problems += summary("record", differences(without(ours.record, *left_out), without(theirs.record, *left_out),
                                                  "", VOLATILE))
        if len(ours.epochs) != 7 or not all(map(same_tensors, ours.epochs, theirs.epochs)):
            problems.append("weights")
        if [step[:2] for step in ours.steps] != [step[:2] for step in theirs.steps]:
            problems.append("images of the growth steps")
        report(f"{name}: the old harness's run, every weight and record", problems)


# ---------------------------------------------------------------------------
# Start and steps
# ---------------------------------------------------------------------------


@torch.no_grad()
def check_start(_old_harness: Path) -> None:
    """TG's start, at the real widths: BW's first channels, the same function, the same random stream afterwards."""
    harness, cpu = module(HARNESS, "harness_start"), torch.device("cpu")
    images = synthetic_images(1)["test_x"][:64]
    for seed in (0, 5, 9):
        thin_arguments, wide_arguments = (
            harness.parse_arguments(["--followup-index", str(first + seed)]) for first in (FIRST, WIDENED))
        torch.manual_seed(seed)
        thin, copied = harness.build_thin_start(thin_arguments, cpu)
        thin_state = torch.get_rng_state()
        torch.manual_seed(seed)
        wide = harness.build_model("resnet18", cpu, harness.fixed_widths(wide_arguments))
        expected = harness.copy_growing_start(wide, "resnet18", cpu, seed)
        same_state = torch.equal(thin_state, torch.get_rng_state())
        whole, problems = dict(wide.named_parameters()), []
        for name, tensor in thin.named_parameters():
            if not torch.equal(tensor, whole[name][tuple(slice(size) for size in tensor.shape)]):
                problems.append(name)
        buffers = dict(wide.named_buffers())
        problems += [name for name, tensor in thin.named_buffers()
                     if not torch.equal(tensor, buffers[name][tuple(slice(size) for size in tensor.shape)])]
        report(f"seed {seed}: every tensor of the thin start is a part of BW's", problems)
        check(f"seed {seed}: the same copied tensors and random stream as BW's", copied == expected and same_state)
        start = [int(amount) for amount in wide_arguments.open_amounts.split(",")[:health.BLOCKS]]
        check(f"seed {seed}: the thin start has BW's first channels", harness.hidden_widths_of(thin) == start)
        for gate, width in zip(harness.close_channels(wide), start, strict=True):
            gate[:, :width] = 1
        for mode in ("train", "eval"):
            outputs = [getattr(model, mode)()(images) for model in (thin, wide)]
            gap = float((outputs[0] - outputs[1]).abs().max())
            check(f"seed {seed}: it computes what BW computes, {mode} mode", gap < 1e-5, f"largest gap {gap:.1e}")


def check_steps(_old_harness: Path) -> None:
    """The amounts of the harness are those of the health check, and the final size is right, whatever is chosen."""
    harness, generator = module(HARNESS, "harness_steps"), random.Random(0)
    for seed in range(10):
        arguments = harness.parse_arguments(["--followup-index", str(FIRST + seed)])
        start, target = (harness.parsed_widths(text) for text in (arguments.start_widths, arguments.target_widths))
        problems, largest = set(), 0
        plans = [[block] * health.STEPS for block in range(health.BLOCKS)]
        plans += [[generator.randrange(health.BLOCKS) for _step in range(health.STEPS)] for _plan in range(200)]
        for plan in plans:
            widths = list(start)
            for step, block in enumerate(plan):
                amounts = harness.equal_cost_amounts(arguments, step, widths)
                largest = max(largest, *amounts)
                if list(amounts) != health.step_amounts(start, target, step + 1, widths) or min(amounts) < 1:
                    problems.add("amounts")
                # A convolution of the block proposes at most as many directions as it has output channels.
                if any(amount > outputs for amount, outputs in zip(amounts, harness.BLOCK_CHANNELS, strict=True)):
                    problems.add("more channels than the block can propose")
                widths[block] += amounts[block]
            left = health.hidden(target) - health.hidden(widths)
            if not 0 <= left < health.CHANNEL_PARAMETERS[plan[-1]]:
                problems.add(f"{left} parameters left")
        report(f"seed {seed}: 208 sequences of choices buy whole channels and end at E's size (at most {largest} "
               "channels at once)", sorted(problems))


# ---------------------------------------------------------------------------
# The growing arm
# ---------------------------------------------------------------------------


def grown_run(path: Path, schedule: Schedule, more: Sequence[str] = (), alone: bool = False,
              folder: Path | None = None) -> Watched:
    """A run of index 623's options, spelled out, on a network with few channels and another schedule."""
    configuration = module(HARNESS, "harness_small").followup_configurations()[FIRST] | {
        "start_widths": SMALL_START, "target_widths": schedule.target, "first_growth_epoch": schedule.dates[0],
        "last_growth_epoch": schedule.dates[-1], "growths_per_date": schedule.steps_per_date}
    options = []
    for name, value in configuration.items():
        if value is not None and value is not False:
            options += [f"--{name.replace('_', '-')}"] + ([] if value is True else [str(value)])
    return watched(path, [*SMALL, *options, *more], alone, folder)


def references(schedule: Schedule) -> tuple[Watched, Watched]:
    """The fixed-width network of the target widths, and the same one with BW's start, never widened."""
    fixed = [*SMALL, *ADAM, "--seed", "0", "--hidden-widths", schedule.target]
    start, target = ([int(width) for width in text.split(",")] for text in (SMALL_START, schedule.target))
    later = [last - first for first, last in zip(start, target, strict=True)]
    widened = [*fixed, "--open-layers", ",".join(map(str, 2 * [*range(health.BLOCKS)])),
               "--open-amounts", ",".join(map(str, start + later)),
               "--open-epochs", ",".join(["0"] * health.BLOCKS + ["never"] * health.BLOCKS),
               "--open-start", "default", "--start-from-growing", "--restart-dates", "1,20"]
    return watched(HARNESS, fixed), watched(HARNESS, widened)


def step_problems(result: Watched) -> list[str]:
    """Growth steps that did not see new images, or not the network that the last step left."""
    problems, record = [], result.record
    seen = [digest for step in result.steps for digest in step.statistics]
    if len(set(seen)) != len(seen):
        problems.append("two steps share statistics images")
    if len({step.scoring for step in result.steps}) != len(result.steps):
        problems.append("two steps share scoring images")
    for number in range(1, len(result.steps)):
        same_date = record["growth"][number]["epoch"] == record["growth"][number - 1]["epoch"]
        if same_date and not same_tensors(result.steps[number].before, result.steps[number - 1].after):
            problems.append(f"step {number + 1} does not start from the network that the last one left")
    for number, step in enumerate(result.steps):
        event = record["growth"][number]
        if step.alone and not all(abs(one - other) <= 1e-4 * abs(other) for one, other in zip(
                event["equal_cost"]["neurons"], step.alone, strict=True)):
            problems.append(f"step {number + 1}: scores that a proposal for each block alone does not give")
        block, grown = event["layer_index"], []
        for name, tensor in step.after.items():
            # A block's first growth step adds a constant buffer.
            if name in step.before and tensor.shape != step.before[name].shape:
                grown.append(name)
                old = tensor[tuple(slice(size) for size in step.before[name].shape)]
                if old.shape != step.before[name].shape:
                    problems.append(f"step {number + 1}: {name} shrank")
        if not grown or any(name.split(".")[:3] != grown[0].split(".")[:3] for name in grown):
            problems.append(f"step {number + 1}: not exactly one block grew (block {block})")
    return problems


def grown_problems(result: Watched, fixed: Watched, widened: Watched) -> list[str]:
    """What the health check and ``step_problems`` say against a run of the growing arm."""
    if result.error:
        return [result.error]
    parsed = result.record["config"]
    early = {"config": parsed | {name: value for name, value in EARLY_OPTIONS.items()}}
    problems = health.grown_problems(result.record, fixed.record, widened.record, early)
    return [problem for problem in problems if UNTRAINED not in problem] + step_problems(result)


#: The options of TINY's early run that TG changes. In the small runs, everything else is the run's own.
EARLY_OPTIONS = {"force_layers": "0", "growth_amounts": "1", "pair_records": True, "select_by": "score",
                 "first_growth_epoch": 1, "last_growth_epoch": 20, "growths_per_date": 1, "restart_dates": None,
                 "start_widths": None, "target_widths": None}


def check_grown(schedule: Schedule, _old_harness: Path) -> None:
    """The growing arm is healthy, and its steps see new images, the grown network and the right scores."""
    schedule.apply()
    fixed, widened = references(schedule)
    report("the references run", [error for error in (fixed.error, widened.error) if error])
    result = grown_run(HARNESS, schedule, alone=True)
    report(f"the growing arm is healthy, {health.STEPS} steps", grown_problems(result, fixed, widened))
    print("  blocks", "".join(str(event["layer_index"]) for event in result.record["growth"]),
          result.record.get("final_widths"))
    check("every step's scores are those of a proposal for each block alone",
          len(result.steps) == health.STEPS and all(step.alone for step in result.steps))
    if schedule is WHOLE:
        apart = [len(set(event["equal_cost"]["choices"].values())) for event in result.record["growth"]].count(2)
        check("the whole score would have chosen another block at some steps", apart > 0, f"{apart} of {health.STEPS}")


def check_repeats(_old_harness: Path) -> None:
    """The growing arm repeats itself, also with smaller statistics batches; P reads its widths; the analysis runs."""
    SHORT.apply()
    fixed, widened = references(SHORT)
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        result = grown_run(HARNESS, SHORT, folder=folder)
        record = result.record
        again = grown_run(HARNESS, SHORT)
        report("a second run is the same", [again.error] if again.error else summary("record", differences(
            without(again.record, "environment", "config"), without(record, "environment", "config"), "", VOLATILE)))
        split = grown_run(HARNESS, SHORT, ["--split-statistics", "8"])
        first, whole = (run.record["growth"][0]["equal_cost"]["neurons"] for run in (split, result))
        check("--split-statistics halves the batches and keeps the first step's scores",
              not split.error and {len(step.statistics) for step in split.steps} == {6}
              and {len(step.statistics) for step in result.steps} == {3}
              and all(abs(one - other) <= 1e-3 * abs(other) for one, other in zip(first, whole, strict=True)),
              split.error)
        check_source(folder, record, fixed)
    analysis_problems(record, fixed.record, widened.record)


def check_source(folder: Path, grown: dict[str, Any], fixed: Watched) -> None:
    """P trains the widths of the grown run, and refuses a source that is missing, unfinished or of another seed."""
    grown = grown | {"config": grown["config"] | {"followup_index": FIRST}}
    (path,) = folder.glob("*.json")
    path.write_text(json.dumps(grown))
    options = [*SMALL, *ADAM, "--widths-from-index", str(FIRST), "--widths-source-dir", str(folder)]
    result = watched(HARNESS, [*options, "--seed", "0"])
    direct = watched(HARNESS, [*SMALL, *ADAM, "--seed", "0", "--hidden-widths", health.as_text(grown["final_widths"])])
    problems = [error for error in (result.error, direct.error) if error]
    if not problems:
        problems = [problem for problem in health.fixed_problems(
            result.record, fixed.record, grown["final_widths"], grown) if UNTRAINED not in problem]
        problems += [] if all(map(same_tensors, result.epochs, direct.epochs)) else ["not the network of these widths"]
    report("P trains the grown run's widths, healthy, as if they were given", problems)
    messages = {}
    for name, change in {"unfinished": {"status": "failed"}, "of another index": {"config": grown["config"] | {
            "followup_index": FIRST + 1}}, "of another seed": {"config": grown["config"] | {"seed": 1}}}.items():
        path.write_text(json.dumps(grown | change))
        messages[name] = watched(HARNESS, [*options, "--seed", "0"]).error
    report("P refuses a source that is unfinished, or of another index or seed",
           [name for name, message in messages.items() if "--widths-from-index" not in message])


def analysis_problems(grown: dict[str, Any], fixed: dict[str, Any], widened: dict[str, Any]) -> None:
    """The analysis reads the harness's records. These runs are too short for its accuracies at given epochs."""
    runs = {arm: {seed: record for seed in (analysis.SEEDS if arm in analysis.ARMS else analysis.KNOWN_SEEDS)}
            for arm, record in (("TG", grown), ("P", fixed), ("R", fixed), ("E", fixed), ("BW", widened),
                                ("N", widened))}
    original = analysis.readouts
    analysis.readouts = lambda: {name: read for name, read in original().items()
                                 if not name.startswith("test accuracy at epoch")}
    try:
        result = analysis.analyse(runs)
        text = analysis.report(result)
    finally:
        analysis.readouts = original
    check("the analysis reads the records", result["widths"]["TG"][0] == grown["final_widths"]
          and result["hidden parameters"]["TG"][0] == grown["final_parameters"] - width_analysis.EMPTY_PARAMETERS
          and result["choices"]["steps"] == 10 * health.STEPS and "row " in text)


# ---------------------------------------------------------------------------
# Faults
# ---------------------------------------------------------------------------


FAULTS: dict[str, dict[str, Fault]] = {
    "faults-choice": {
        "the worst block grows": Fault((("    choices = {name: max(range(", "    choices = {name: min(range("),),
                                       "the choice of the block"),
        "every block scored with the same number": Fault(
            (("        second_layer.eigenvalues_extension = proposed[:amount]\n",
              "        second_layer.eigenvalues_extension = proposed[:min(amounts)]\n"),),
            "scores that do not follow from the singular values"),
        "the step's parameters are not carried over": Fault(
            (("    left = (step + 1) * (target - start) // steps - (hidden_parameters(tuple(widths)) - start)\n",
              "    left = (target - start) // steps\n"),), "the numbers of channels"),
    },
    "faults-steps": {
        "the same statistics images at every step of a date": Fault(
            (("                        statistics_batches = draw_statistics(data, arguments, statistics_generator)\n"
              "                        test_before",
              "                        statistics_batches = kept_batches\n                        test_before"),
             ("                statistics_batches = draw_statistics(data, arguments, statistics_generator)\n"
              "            if order_dates",
              "                statistics_batches = kept_batches = draw_statistics(data, arguments, "
              "statistics_generator)\n            if order_dates")), "two steps share statistics images"),
        "growth one epoch late": Fault((("            grows = epoch + 1 in dates\n",
                                         "            grows = epoch in dates\n"),), "the dates of the growth steps"),
        "no restart after the last growth": Fault(
            (("            elif epoch + 1 in restarts:\n",
              "            elif epoch + 1 in restarts and epoch < dates[-1]:\n"),), "Adam's steps at the end of"),
    },
    "faults-start": {
        "a thin network with its own random start": Fault(
            (("        parameter.copy_(source[key][tuple(slice(size) for size in parameter.shape)])\n",
              "        pass\n"),), "another test loss before training than BW's"),
        "the last channels instead of the first": Fault(
            (("source[key][tuple(slice(size) for size in parameter.shape)]",
              "source[key].flip(0)[tuple(slice(size) for size in parameter.shape)]"),),
            "another test loss before training than BW's"),
        "other training images": Fault(
            (("        generator.manual_seed(arguments.seed)\n",
              "        generator.manual_seed(arguments.seed + 1)\n"),), "data order: not that of index"),
    },
}


def check_faults(part: str, _old_harness: Path) -> None:
    """Every faulty copy is caught, for the reason its fault causes. ``check_grown`` shows that the harness passes."""
    SHORT.apply()
    (fixed, widened), source = references(SHORT), HARNESS.read_text()
    for name, fault in FAULTS[part].items():
        faulty = source
        for old, new in fault.edits:
            if faulty.count(old) != 1:
                raise ValueError(f"{name}: {faulty.count(old)} occurrences of {old!r}")
            faulty = faulty.replace(old, new)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "faulty.py"
            path.write_text(faulty)
            # What is wrong before the first epoch needs no growth.
            shorter = ["--stop-after-epoch", "1"] if "before training" in fault.caught_by else []
            problems = grown_problems(grown_run(path, SHORT, shorter), fixed, widened)
        caught = [problem for problem in problems if fault.caught_by in problem]
        check(f"caught: {name}", bool(caught), (caught or problems or ["nothing found"])[0])


PARTS: dict[str, Callable[[Path], None]] = {
    "arguments": check_arguments, "old-runs": check_old_runs, "start": check_start, "steps": check_steps,
    "grown": partial(check_grown, MIDDLE), "grown-whole": partial(check_grown, WHOLE), "repeats": check_repeats,
    **{part: partial(check_faults, part) for part in FAULTS},
}


def main() -> int:
    """Run one part, or all of them.

    Returns
    -------
    int
        0 if every check passed, else 1
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--part", choices=tuple(PARTS), default=None)
    parser.add_argument("--old-harness", type=Path, required=True, help="cifar_growth.py of commit 97135289")
    parsed = parser.parse_args()
    for name in PARTS if parsed.part is None else (parsed.part,):
        try:
            PARTS[name](parsed.old_harness)
        except (Exception, SystemExit) as error:  # report and continue; the harness exits if it refuses options
            check(f"{name} raised", False, f"{type(error).__name__}: {error}")
            traceback.print_exc()
    passed = sum(ok for _name, ok in shared.results)
    sys.stderr.flush()
    print(f"\n{passed}/{len(shared.results)} checks passed", flush=True)
    return 0 if passed == len(shared.results) else 1


if __name__ == "__main__":
    sys.exit(main())
