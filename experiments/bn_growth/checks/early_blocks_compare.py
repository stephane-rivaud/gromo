"""CPU checks of the early-block runs (``--open-epochs`` and ``--restart-dates``): the comparisons.

Usage::

    PYTHONPATH=src python experiments/bn_growth/checks/early_blocks_compare.py <runs dir>
    PYTHONPATH=src python experiments/bn_growth/checks/early_blocks_compare.py --unit-part NAME --old-harness <file>

The first form reads the outputs of ``early_blocks_runs.py`` (one folder per
check run) and prints PASS or FAIL per check, then the count. The second one
runs a part of ``UNIT_PARTS`` in-process, on synthetic images; ``<file>`` is
``cifar_growth.py`` of commit 6577f3f8. Exit code 0 only if every check passes.

``arms-seed0`` and ``arms-seed5`` run the stage's own indices at their real
widths, on small images and few batches, to the end of the openings and beyond.
They compare every weight and buffer after every epoch, which the records of the
GPU runs do not hold. The ``faults-*`` parts run copies of the harness with one
fault each (``FAULTS``), which ``early_blocks_health.py`` or ``watched`` must
catch, for the reason that the fault causes.
"""

from __future__ import annotations

import argparse
import re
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
import early_blocks_analysis as analysis  # noqa: E402
import early_blocks_health as health  # noqa: E402
import early_blocks_runs  # noqa: E402
import opening_analysis  # noqa: E402
import opening_compare as opening  # noqa: E402
import sign_compare as shared  # noqa: E402
from branch_compare import prepared, refusal, report, run  # noqa: E402
from branch_health import VOLATILE, differences, summary, without  # noqa: E402
from width_compare import Fault  # noqa: E402


HARNESS = shared.HARNESS
check, load, module = shared.check, shared.load, shared.module
#: Options that the harness has gained since 6577f3f8, off by default.
NEW_OPTIONS = {"open_epochs": None, "restart_dates": None}
#: The follow-up index of ``GD`` for seed 0, and its number of openings.
LATE, EVENTS = 574, 20
BLOCKS, BATCHES = opening.BLOCKS, opening.BATCHES
#: The toy versions of ``GD`` and of the arms: two blocks, of which one opens at its full width and the other one is
#: widened twice. Adam restarts after epochs 1-4.
SEQUENCE = ["--open-layers", "0,3,3,3", "--open-amounts", "10,3,2,2"]
TOY_LATE = [*opening.FIXED, *SEQUENCE, "--open-dates", "1,4", "--open-start", "default", "--start-from-growing"]
RESTARTED = [*opening.FIXED, "--start-from-growing", "--open-start", "default", "--restart-dates", "1,4"]
TOY = {
    "B": [*RESTARTED, *SEQUENCE, "--open-epochs", "0,0,3,4"],
    "W": [*RESTARTED, "--open-layers", "0,3", "--open-amounts", "10,7", "--open-epochs", "1,2"],
    "N": [*RESTARTED, *SEQUENCE, "--open-epochs", "0,0,never,never"],
}
TOY_EPOCHS = 7
#: Epochs, batches per epoch and side of the images of the runs at the real widths.
FULL_EPOCHS, FULL_BATCHES, SIDE = 26, 2, 16
FULL = ["--device", "cpu", "--epochs", str(FULL_EPOCHS), "--batch-size", "16", "--limit-train-batches",
        str(FULL_BATCHES), "--stats-batches", "2", "--eval-batch-size", "100", "--ablation-recalibration-batches", "1"]


# ---------------------------------------------------------------------------
# Toy runs
# ---------------------------------------------------------------------------


class Watched(NamedTuple):
    """A run on synthetic images, with what its record cannot tell."""

    record: dict[str, Any]
    error: str
    #: Closed channels that moved or were given an optimizer state, open ones that did not train, an optimizer that did
    #: not restart as planned, and weights that an opening or a restart should not have changed.
    problems: list[str]
    #: Every parameter and buffer before the first epoch, then at the end of every epoch, before anything opens.
    states: list[dict[str, torch.Tensor]]
    #: The number of open channels of every block, at the same times.
    open_channels: list[list[int]]


def watched(path: Path, options: list[str], restarts: Sequence[int], batches: int = BATCHES,
            side: int = 32) -> Watched:
    """Run a harness on synthetic images of this side, and look at its hidden channels at the end of every epoch.

    ``restarts`` holds the epochs after which Adam must start again, and ``batches`` the steps per epoch.
    """
    harness = prepared(path, f"harness_{abs(hash((str(path), *options)))}", 0, BLOCKS)
    load_images = harness.load_cifar10
    make_optimizer, close_channels = harness.make_optimizer, harness.close_channels
    open_channels, finish_epoch, train = harness.open_channels, harness.finish_epoch, harness.training_steps
    problems: list[str] = []
    optimizers: list[torch.optim.Optimizer] = []
    states: list[dict[str, torch.Tensor]] = []
    counts: list[list[int]] = []
    gates: list[torch.Tensor] = []
    models: list[Any] = []
    start: list[list[torch.Tensor]] = []
    #: The hidden weights at the end of the last epoch, by block.
    last: list[list[torch.Tensor]] = []
    opened = [0] * BLOCKS

    def small_images(*arguments: Any) -> dict[str, torch.Tensor]:
        images = load_images(*arguments)
        cropped = images | {name: images[name][..., :side, :side] for name in ("train_x", "test_x")}
        return {name: value[: opening.TEST_IMAGES] if name.startswith("test") else value
                for name, value in cropped.items()}

    def look(model: Any) -> None:
        states.append(opening.snapshot(model))
        counts.append([int(gate.sum()) for gate in gates])

    def recorded_optimizer(model: Any, *others: Any) -> Any:
        if not optimizers:
            look(model)
        optimizers.append(make_optimizer(model, *others))
        return optimizers[-1]

    def recorded_closing(model: Any) -> Any:
        models.append(model)
        start.extend([parameter.detach().clone() for _name, parameter, _dimension in block]
                     for block in opening.hidden_weights(model))
        last.extend(start)
        gates.extend(close_channels(model))
        return gates

    def recorded_opening(network: Any, all_gates: Any, epoch: int, layer_index: int, amount: int, begin: str) -> Any:
        opened[layer_index] += amount
        record, found = opening.checked_opening(open_channels, network, all_gates, epoch, layer_index, amount, begin)
        problems.extend(found)
        return record

    def channel_problems(number: int) -> list[str]:
        """What is wrong with the hidden channels of a block at the end of an epoch.

        Every open channel must have other weights than at its start and than an epoch ago. Its gain and its bias are
        single numbers, which can come back to an old value (a gain to exactly 1) by chance: those of a block count
        together.
        """
        found = []
        weights = opening.hidden_weights(models[0])[number]
        for (name, parameter, dimension), *earlier in zip(weights, start[number], last[number], strict=True):
            now, then, previous = (tensor.movedim(dimension, 0) for tensor in (parameter.detach(), *earlier))
            is_open, closed = slice(opened[number]), slice(opened[number], None)
            state = optimizers[-1].state.get(parameter, {})
            if not torch.equal(now[closed], then[closed]):
                found.append(f"closed channels: {name} moved")
            if any(state[key].movedim(dimension, 0)[closed].any() for key in ("exp_avg", "exp_avg_sq") if state):
                found.append(f"closed channels: {name} have an optimizer state")
            pairs = [(now[is_open], other[is_open]) for other in (then, previous)] if opened[number] else []
            if parameter.dim() > 1:
                pairs = [channel for pair in pairs for channel in zip(*pair, strict=True)]
            if any(torch.equal(*pair) for pair in pairs):
                found.append(f"open channels: {name} did not train")
        last[number] = [parameter.detach().clone() for _name, parameter, _dimension in weights]
        return found

    def recorded_epoch(network: Any, data: Any, arguments: Any, epoch: int, *others: Any) -> Any:
        look(network.model)
        steps = {int(state["step"]) for state in optimizers[-1].state.values()}
        expected = batches * (epoch + 1 - max(date for date in (0, *restarts) if date <= epoch))
        if steps != {expected}:
            problems.append(f"Adam's steps after epoch {epoch + 1}: {sorted(steps)}, not {expected}")
        problems.extend(f"{problem}, after epoch {epoch + 1}" for number in range(BLOCKS if models else 0)
                        for problem in channel_problems(number))
        return finish_epoch(network, data, arguments, epoch, *others)

    def recorded_training(model: Any, optimizer: Any, images: Any, learning_rate: float, epoch: int) -> Any:
        """Before an epoch: a restarted Adam has no state, and only an opening has changed a network with gates."""
        if epoch in restarts and optimizer.state:
            problems.append(f"Adam restarts after epoch {epoch} with a state")
        if gates and counts[-1] == [int(gate.sum()) for gate in gates] and opening.changed_since(model, states[-1]):
            problems.append(f"the network changed after epoch {epoch} without an opening")
        return train(model, optimizer, images, learning_rate, epoch)

    harness.load_cifar10, harness.training_steps = small_images, recorded_training
    harness.make_optimizer, harness.close_channels = recorded_optimizer, recorded_closing
    harness.open_channels, harness.finish_epoch = recorded_opening, recorded_epoch
    record, error = run(harness, options)
    if len(optimizers) != 1 + len(restarts):
        problems.append(f"{len(optimizers)} optimizers, {1 + len(restarts)} expected")
    return Watched(record, error, problems, states, counts)


def same_epochs(ours: Watched, theirs: Watched) -> int:
    """How many epochs two runs share: every weight and buffer is equal at the end of each. -1: another start."""
    same = [one.keys() == other.keys() and all(torch.equal(value, other[name]) for name, value in one.items())
            for one, other in zip(ours.states, theirs.states, strict=True)]
    return (same + [False]).index(False) - 1


def toy_late() -> Watched:
    """The toy version of ``GD``.

    Raises
    ------
    RuntimeError
        if it fails
    """
    late = watched(HARNESS, TOY_LATE, range(1, 5))
    if late.error or late.problems:
        raise RuntimeError(f"the reference failed: {late.error or late.problems}")
    return late


def arm_problems(arm: str, result: Watched, late: Watched, twin: Watched) -> list[str]:
    """What stopped a run, or else what ``early_blocks_health.py`` and ``watched`` find wrong with it.

    ``twin`` is the run that must share its first epochs.
    """
    if result.error:
        return [result.error, *result.problems]
    return health.arm_problems(result.record, arm, late.record, twin.record) + result.problems


# ---------------------------------------------------------------------------
# Unit parts
# ---------------------------------------------------------------------------


def index_problems(harness: Any, old: Any) -> list[str]:
    """Follow-up indices of 6577f3f8 whose options or run name changed, with and without ``--smoke``."""
    before, after = old.followup_configurations(), harness.followup_configurations()
    problems = [] if len(before) == analysis.FIRST_INDEX else [f"{len(before)} old indices"]
    for index, configuration in enumerate(before):
        if after[index] != configuration | NEW_OPTIONS:
            problems.append(f"configuration of {index}")
        for smoke in ([], ["--smoke"]):
            options = [*smoke, "--followup-index", str(index)]
            parsed, parsed_before = harness.parse_arguments(options), old.parse_arguments(options)
            if vars(parsed) != vars(parsed_before) | NEW_OPTIONS:
                problems.append(f"parsed options of {index} {smoke}")
            if harness.run_name(parsed) != old.run_name(parsed_before):
                problems.append(f"name of {index} {smoke}")
    return problems


def script_problems() -> list[str]:
    """An array range in the submit script that is not the list of tasks."""
    script = (Path(__file__).resolve().parent / "run_early_blocks_checks.sbatch").read_text()
    planned = f"--array=0-{len(early_blocks_runs.TASKS) - 1})"
    return [] if planned in script else [f"the script does not name {planned}"]


def late_record(harness: Any, arguments: argparse.Namespace) -> dict[str, Any]:
    """The part of a late-channel run's record that a plan needs, from its options."""
    opened, growth = [0] * BLOCKS, []
    for date, (block, amount) in zip(harness.opening_dates(arguments), harness.opening_events(arguments), strict=True):
        growth.append({"epoch": date, "layer_index": block, "added_neurons": amount,
                       "channel_range": [opened[block], opened[block] + amount]})
        opened[block] += amount
    return {"growth": growth, "config": vars(arguments)}


def opened_events(harness: Any, arguments: argparse.Namespace) -> list[tuple[int, int, int]]:
    """Block, amount and date of the events that happen, from a run's options."""
    return [(block, amount, date) for (block, amount), date in zip(
        harness.opening_events(arguments), harness.opening_schedule(arguments), strict=True) if date is not None]


def stage_problems(harness: Any, parsed: Sequence[argparse.Namespace]) -> list[str]:
    """Indices of the stage whose options are not what the health check derives from the late-channel run's."""
    problems = []
    for index in range(analysis.FIRST_INDEX, len(parsed)):
        arguments = parsed[index]
        arm, late = analysis.arm_of({"config": vars(arguments)}), late_record(harness, parsed[LATE + arguments.seed])
        plan = health.planned(arm, late)
        problems += [f"{index}: {problem}" for problem in health.option_problems(
            {"config": vars(arguments)}, late, plan.options)]
        if opened_events(harness, arguments) != list(zip(plan.blocks, plan.amounts, plan.dates)):
            problems.append(f"{index}: the openings")
        if (plan.widths() == list(harness.fixed_widths(arguments))) != (arm != "N"):
            problems.append(f"{index}: the channels that are open at the end")
        if list(harness.restart_dates(arguments)) != list(harness.opening_dates(parsed[LATE + arguments.seed])):
            problems.append(f"{index}: the restarts")
        if health.shared_epochs(plan, health.planned(health.TWINS[arm], late)) != (3 if arm == "W" else 9):
            problems.append(f"{index}: the epochs shared with {health.TWINS[arm]}")
    return problems


def unit_arguments(old_harness: Path | None) -> None:
    """Follow-up indices, run names, ``--smoke`` and refused options. Parses only."""
    harness = module(HARNESS, "harness_arguments")
    report("U indices 0-580 are those of 6577f3f8, names included",
           ["no old harness"] if old_harness is None else index_problems(harness, module(old_harness, "harness_old")))
    report("U the submit script names every task", script_problems())
    # A later stage follows, which ``early_widening_compare.py`` checks.
    number, indices = 599, len(harness.followup_configurations())
    check("U the harness holds the indices of the stage, 581-598", indices >= number, f"{indices} indices")
    parsed = [harness.parse_arguments(["--followup-index", str(index)]) for index in range(number)]
    report("U indices 581-598 are the plan's, on the sequences of 574-579", stage_problems(harness, parsed))
    arms = [(analysis.arm_of({"config": vars(arguments)}), arguments.seed) for arguments in parsed[581:]]
    check("U they are three arms of six seeds", arms == [(arm, seed) for arm in "BWN" for seed in range(6)], str(arms))
    names = [harness.run_name(arguments) for arguments in parsed]
    check("U the 18 new run names are new", len(set(names[581:])) == 18 and not set(names[581:]) & set(names[:581]))
    smoke = [harness.parse_arguments(["--smoke", "--followup-index", str(index)]) for index in range(581, 599)]
    schedules = {arm: {(arguments.open_epochs, arguments.restart_dates) for arguments in smoke[6 * place:6 * place + 6]}
                 for place, arm in enumerate("BWN")}
    check("U --smoke opens the first later channels at its two dates, and never the others", schedules == {
        "B": {("0,0,0,0,0,0,0,0,1,2" + ",never" * 10, "1,2")}, "W": {("1,2" + ",never" * 6, "1,2")},
        "N": {("0,0,0,0,0,0,0,0" + ",never" * 12, "1,2")}}, str(schedules))
    check("U and at most four channels each", all(
        max(amount for _layer, amount in harness.opening_events(arguments)) == 4 for arguments in smoke))

    accepted = {
        **TOY, "restarts of a fixed-width run": [*opening.FIXED, "--restart-dates", "1,4"],
        "openings without other restarts": [*opening.OPENED, "--open-epochs", "0,0,3,4", "--open-start", "zero"],
        "everything from the start": [*opening.OPENED, "--open-epochs", "0,0,0,0", "--open-start", "default"],
        "restarts next to --open-dates": [*opening.late("zero"), "--restart-dates", "2,6"],
    }
    for name, options in accepted.items():
        message = refusal(harness, options)
        check(f"U accepted: {name}", not message, message)
    opened = TOY["B"]
    refused = {
        "need --open-layers": [[*opening.FIXED, "--open-epochs", "0,0,3,4"]],
        "excludes --open-dates": [[*opened, "--open-dates", "1,4"]],
        "goes together": [[*opening.OPENED, "--open-epochs", "0,0,3,4"]],
        "integers or 'never'": [[*opened, f"--open-epochs={dates}"] for dates in ("0,0,3,x", "0,0,3,", "0,0,3,None")],
        "one entry per event": [[*opened, f"--open-epochs={dates}"] for dates in (
            "0,0,3", "0,0,3,4,5", "0,0,4,3", "0,0,3,3", "0,3,0,4", "0,0,never,4", "never,0,0,0", "0,0,3,7",
            "-1,0,3,4")],
        "needs --hidden-widths and --optimizer adam": [
            [*opening.UNIT, "--restart-dates=1,4"], [*opening.FIXED, "--optimizer", "sgd", "--restart-dates=1,4"],
            [*opening.FIXED, "--optimizer", "adamw", "--adamw-weight-decay", "0.1", "--restart-dates=1,4"]],
        "two integers": [[*opened, f"--restart-dates={dates}"] for dates in ("1", "1,2,3", "a,b", "1,")],
        "epochs in order": [[*opened, f"--restart-dates={dates}"] for dates in ("0,4", "4,1", "1,7")],
    }
    report("U wrong openings and restarts are refused", [
        f"{options[-1]}: {message or 'accepted'}" for text, lists in refused.items() for options in lists
        if text not in (message := refusal(harness, options))])


def unit_unchanged(old_harness: Path | None) -> None:
    """Runs of every earlier kind of opening give the same record and the same weights as with 6577f3f8."""
    if old_harness is None:
        check("U an old harness", False)
        return
    dates = range(1, 5)
    for name, options, restarts in (
            ("TINY's early run", opening.EARLY, dates), ("a fixed-width run", opening.FIXED, ()),
            ("every channel open from the start", opening.OPENED, ()),
            ("late, zero start", opening.late("zero"), dates),
            ("late, default start", opening.late("default"), dates)):
        old, new = (watched(path, options, restarts) for path in (old_harness, HARNESS))
        problems = [old.error, new.error] if old.error or new.error else [*old.problems, *new.problems]
        problems += summary("record", differences(new.record, old.record, "", VOLATILE | {"environment", "config"}))
        problems += summary("options", differences(
            new.record["config"], old.record["config"] | NEW_OPTIONS, "", frozenset({"output_dir"})))
        if same_epochs(new, old) != TOY_EPOCHS:
            problems.append("other weights")
        report(f"U {name}: the record and the weights of 6577f3f8", problems)


def unit_written(_old_harness: Path | None) -> None:
    """Openings written with the new options are those of the old ones, and the restarts are recorded."""
    ignored = VOLATILE | {"run", "config", "environment", "optimizer_steps"}
    for name, reference, options, restarts in (
            ("the late run", toy_late(), [*RESTARTED, *SEQUENCE, "--open-epochs", "1,2,3,4"], range(1, 5)),
            ("every channel open from the start", watched(HARNESS, opening.OPENED, ()),
             [*opening.OPENED, "--open-epochs", "0,0,0,0", "--open-start", "default"], ())):
        written = watched(HARNESS, options, restarts)
        problems = [error for error in (reference.error, written.error) if error] + written.problems
        problems += summary("record", differences(written.record, reference.record, "", ignored))
        if same_epochs(written, reference) != TOY_EPOCHS:
            problems.append("other weights")
        steps = [epoch.get("optimizer_steps") for epoch in written.record["epochs"]]
        if steps != ([[BATCHES]] * 5 + [[2 * BATCHES], [3 * BATCHES]] if restarts else [None] * TOY_EPOCHS):
            problems.append(f"recorded steps {steps}")
        report(f"U {name}, written with --open-epochs, repeats it", problems)


def unit_restarted(_old_harness: Path | None) -> None:
    """A fixed-width run restarts Adam without any opening, and is the run without restarts until the first one."""
    fixed = watched(HARNESS, opening.FIXED, ())
    restarted = watched(HARNESS, [*opening.FIXED, "--restart-dates", "2,3"], (2, 3))
    report("U a fixed-width run restarts Adam after epochs 2 and 3",
           [error for error in (fixed.error, restarted.error) if error] + fixed.problems + restarted.problems)
    steps = [epoch.get("optimizer_steps") for epoch in restarted.record["epochs"]]
    check("U and records its steps", steps == [[BATCHES * count] for count in (1, 2, 1, 1, 2, 3, 4)], str(steps))
    shared_now = same_epochs(restarted, fixed)
    check("U and is the run without restarts through epoch 2", shared_now == 2, f"through epoch {shared_now}")
    check("U without restarts, no steps are recorded",
          not any("optimizer_steps" in epoch for epoch in fixed.record["epochs"]))


#: Problems of runs on a few batches of noise, which need not learn.
UNTRAINED = "the training loss did not fall"


def unit_arms(seed: int, _old_harness: Path | None) -> None:
    """The stage's indices of a seed, at their widths: healthy, and the same networks for as long as planned."""
    indices = {"GD": LATE + seed} | {arm: analysis.FIRST_INDEX + 6 * number + seed
                                     for number, arm in enumerate(analysis.ARMS)}
    results = {arm: watched(HARNESS, [*FULL, "--followup-index", str(index)], range(1, EVENTS + 1), FULL_BATCHES, SIDE)
               for arm, index in indices.items()}
    late = results["GD"]
    report(f"U GD of seed {seed} runs", [late.error] if late.error else late.problems)
    for arm in analysis.ARMS:
        twin, epochs = health.TWINS[arm], 3 if arm == "W" else 9
        report(f"U {arm} of seed {seed} is healthy", [
            problem for problem in arm_problems(arm, results[arm], late, results[twin]) if UNTRAINED not in problem])
        shared_now = same_epochs(results[arm], results[twin])
        check(f"U {arm} is {twin}, every weight and buffer, through epoch {epochs}", shared_now == epochs,
              f"through epoch {shared_now}")
        check(f"U {arm} starts from GD's tensors, all of them", same_epochs(results[arm], late) >= 0)
    widths, everywhere = late.record["hidden_widths"], ("GD", *analysis.ARMS)
    thin = [event["added_neurons"] for event in late.record["growth"][:BLOCKS]]
    first = [results[arm].open_channels[0] for arm in everywhere]
    check("U in the first epoch, B and N have the first channels open, GD and W none",
          first == [[0] * BLOCKS, thin, [0] * BLOCKS, thin], str(first))
    last = [results[arm].open_channels[-1] for arm in everywhere]
    check("U at the end, only N is thin", last == [widths, widths, widths, thin]
          and last == [results[arm].record["open_channels"] for arm in everywhere], str(last))
    runs = {arm: {seed: result.record} for arm, result in results.items()}
    counts = {arm: analysis.open_parameters(found) for arm, found in runs.items()}
    check("U the analysis reads the records", all(
        len(opening_analysis.lost_without(found)) == len(found[seed]["growth"]) for found in runs.values())
        and all(isinstance(analysis.lost_without_later(runs[arm]), float) for arm in ("GD", "B"))
        and counts["N"] < counts["B"] == counts["W"] == counts["GD"] == late.record["final_parameters"], str(counts))


RESTART = "            elif epoch + 1 in restarts:\n" \
          "                optimizer = make_optimizer(model, arguments, learning_rate)\n"
DATED = "        openings = {date: event for date, event in zip(schedule, events, strict=True) if date}\n"
FROM_START = "for date, event in zip(schedule, events, strict=True) if date == 0]"
COPY = "        if arguments.start_from_growing:\n"
CLOSE = "        gates = close_channels(model) if events else []\n"
LAST = "arguments.restart_dates.split(\",\"))\n    return range(first, last"
STEPS = "Adam's steps at the end of"
#: Fault parts: the faults, each with the arm that a faulty copy runs.
FAULTS: dict[str, dict[str, tuple[str, Fault]]] = {
    "faults-restarts": {
        **{f"no restart when nothing opens, {arm}": (arm, Fault(((RESTART, ""),), STEPS)) for arm in "BWN"},
        "restarts one epoch late": ("N", Fault(((RESTART, RESTART.replace("epoch + 1 in", "epoch in")),), STEPS)),
        "one restart too few": ("N", Fault(((f"{LAST} + 1)", f"{LAST})"),), STEPS)),
        "a fresh optimizer that is not used": ("N", Fault(
            ((RESTART, RESTART.replace("optimizer = make", "_unused = make")),), STEPS)),
        "a fresh optimizer without the gains of the hidden channels": ("N", Fault(
            ((RESTART, RESTART + "                gains = {id(block.first_layer.post_layer_function[0].weight)\n"
                                 "                         for block in model._growable_layers}\n"
                                 "                optimizer = torch.optim.Adam([\n"
                                 "                    parameter for parameter in model.parameters()\n"
                                 "                    if id(parameter) not in gains], lr=learning_rate)\n"),),
            "open channels: BatchNorm 0.weight did not train, after epoch 2")),
        "a fresh optimizer with the old state": ("N", Fault(
            ((RESTART, RESTART.replace("optimizer = make", "old_state = optimizer.state_dict()\n"
                                       "                optimizer = make")
              + "                optimizer.load_state_dict(old_state)\n"),), STEPS)),
        "a fresh optimizer with the old moments": ("N", Fault(
            ((RESTART, RESTART.replace("optimizer = make", "old_state = optimizer.state_dict()\n"
                                       "                optimizer = make")
              + "                optimizer.load_state_dict(old_state)\n"
                "                for state in optimizer.state.values():\n"
                "                    state[\"step\"].zero_()\n"),), "with a state")),
        "a restart that changes the network": ("N", Fault(
            ((RESTART, RESTART + "                for norm in batch_norms(model):\n"
                                 "                    norm.reset_running_stats()\n"),), "without an opening")),
        "steps that are not recorded": ("N", Fault(
            (("            if restarts:\n", "            if restarts and openings:\n"),), "restarts: unreadable")),
    },
    "faults-openings": {
        "channels that never open, open from the start": ("N", Fault(
            ((FROM_START, FROM_START.replace("if date == 0", "if not date")),), "dates, blocks or amounts")),
        "channels of the start that stay closed": ("B", Fault(
            ((FROM_START, "for date, event in ()]"),), "dates, blocks or amounts")),
        "later openings one epoch late": ("B", Fault(
            ((DATED, DATED.replace("{date: event", "{date + 1: event")),), "dates, blocks or amounts")),
        "half of a block that opens at once": ("W", Fault(
            (("    last = first + amount\n", "    last = first + amount // 2\n    amount = last - first\n"),),
            "dates, blocks or amounts")),
        **{f"gates that the network does not use, {arm}": (arm, Fault(
            (("register_forward_pre_hook(gated(gates[-1]))", "register_forward_pre_hook(gated(gates[-1].clone()))"),),
            "open channels that did not train, events [0, 1")) for arm in "BWN"},
        "a gate whose last open channel stays shut": ("W", Fault(
            (("(inputs[0] * gate, *inputs[1:])",
              "(inputs[0] * gate * (gate.cumsum(1) < gate.sum()), *inputs[1:])"),),
            "open channels: incoming weights did not train")),
        "closed channels that leak": ("N", Fault(
            (("        gates.append(torch.zeros(1, block.hidden_neurons, 1, 1, device",
              "        gates.append(torch.full((1, block.hidden_neurons, 1, 1), 1e-3, device"),), "closed channels: ")),
    },
    "faults-starts": {
        "a zero start for the channels of the start": ("N", Fault(
            (("*event, arguments.open_start or \"default\")", "*event, \"zero\")"),),
            "other outgoing weights than default")),
        **{f"the fixed-width network's own start, {arm}": (arm, Fault(
            ((COPY, "        if arguments.start_from_growing and arguments.open_dates:\n"),), "start: unreadable"))
           for arm in "BW"},
        "another seed's start": ("W", Fault(
            (("copy_growing_start(model, arguments.model, device, arguments.seed)",
              "copy_growing_start(model, arguments.model, device, arguments.seed + 1)"),), "epochs 1-2 against index")),
        "other hidden weights": ("B", Fault(
            ((CLOSE, "        for block in model._growable_layers:\n"
                     "            block.second_layer.weight.data = block.second_layer.weight.data.flip(1) * 1.01\n"
              + CLOSE),), "other weights than GD's")),
        "other images": ("N", Fault(
            (("        generator.manual_seed(arguments.seed)\n",
              "        generator.manual_seed(arguments.seed + 1)\n"),), "data order: not that of index")),
    },
}


def unit_faults(part: str, _old_harness: Path | None) -> None:
    """Every faulty copy of a part is caught, for the reason its fault causes.

    ``B`` and ``N`` would share a fault of the harness, so no fault may be caught only by comparing the two.
    """
    late, source = toy_late(), HARNESS.read_text()
    healthy = {"GD": late} | {arm: watched(HARNESS, options, range(1, 5)) for arm, options in TOY.items()}
    for arm in TOY:
        report(f"U the toy {arm} is healthy", arm_problems(arm, healthy[arm], late, healthy[health.TWINS[arm]]))
    for name, (arm, fault) in FAULTS[part].items():
        if arm != "W" and "against index" in fault.caught_by:
            raise ValueError(f"{name}: caught only by comparing {arm} with {health.TWINS[arm]}")
        faulty = source
        for old, new in fault.edits:
            if faulty.count(old) != 1:
                raise ValueError(f"{name}: {faulty.count(old)} occurrences of {old!r}")
            faulty = faulty.replace(old, new)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "faulty.py"
            path.write_text(faulty)
            result = watched(path, TOY[arm], range(1, 5))
        problems = arm_problems(arm, result, late, healthy[health.TWINS[arm]])
        caught = [problem for problem in problems if fault.caught_by in problem]
        check(f"U caught: {name}", bool(caught), (caught or problems or ["nothing found"])[0])


UNIT_PARTS: dict[str, Callable[[Path | None], None]] = {
    "arguments": unit_arguments, "unchanged": unit_unchanged, "written": unit_written, "restarted": unit_restarted,
    "arms-seed0": partial(unit_arms, 0), "arms-seed5": partial(unit_arms, 5),
    **{part: partial(unit_faults, part) for part in FAULTS},
}
assert tuple(UNIT_PARTS) == early_blocks_runs.UNIT_PARTS, "early_blocks_runs.py runs every unit part"


# ---------------------------------------------------------------------------
# Check runs
# ---------------------------------------------------------------------------


def x1() -> None:
    """Without the new options, the harness writes the same records as 6577f3f8."""
    for name in early_blocks_runs.UNCHANGED:
        old, new = load(f"x1_{name}_old"), load(f"x1_{name}_new")
        problems = summary("records", differences(new, old, "", VOLATILE | {"environment", "config"}))
        problems += summary("options", differences(
            new["config"], old["config"] | NEW_OPTIONS, "", frozenset({"output_dir"})))
        if new["status"] not in ("done", "branched") or not (new["growth"] or "branch" in new or new["hidden_widths"]):
            problems.append(f"status {new['status']}, {len(new['growth'])} events")
        if new["growth"] and all(event["rejected"] for event in new["growth"]):
            problems.append("no event installed anything")
        if new["config"]["final_ablation"] and new["status"] == "done" and "check" not in new["final_ablation"]:
            problems.append("no final ablation")
        report(f"X1 {name}: same records as 6577f3f8", problems)


def smoke_problems(record: Mapping[str, Any], harness: Any, options: list[str]) -> list[str]:
    """What is wrong with a run of the stage under ``--smoke``, whose openings are those of its reduced options."""
    arguments = harness.parse_arguments(options)
    problems = [] if record["run"] == harness.run_name(arguments) else [f"named {record['run']}"]
    if record["status"] != "done":
        return [*problems, f"status {record['status']}"]
    plan = health.Plan(*zip(*opened_events(harness, arguments)), {})
    problems += health.event_problems(record, plan) + health.opened_problems(record, "default")
    problems += health.ablation_problems(record) + health.reading_problems(record)
    steps = [epoch["optimizer_steps"] for epoch in record["epochs"]]
    return problems + ([] if steps == [[arguments.limit_train_batches]] * arguments.epochs else [f"steps {steps}"])


def x2() -> None:
    """The stage's indices run end to end on CIFAR-10 with --smoke, and separate from their twins when they should."""
    harness = module(HARNESS, "harness_x2")
    for group in early_blocks_runs.SMOKE_GROUPS:
        late, *new = (load(f"x2_index{index}") for index in group)
        check(f"X2 GD, index {group[0]}, ends", late["status"] == "done" and len(late["growth"]) == 2)
        for index, record in zip(group[1:], new, strict=True):
            problems = smoke_problems(record, harness, [*early_blocks_runs.SMOKE, "--followup-index", str(index)])
            if record["started_from_growing"] != late["started_from_growing"]:
                problems.append("other copied tensors than GD's")
            report(f"X2 index {index} end to end ({record['run']})", problems)
        early, whole, thin = new
        # --smoke opens at most four channels per event, so W's two events are GD's. B leaves N after epoch 1.
        for name, ours, theirs, epochs in (("W is GD", whole, late, 3), ("B is N", early, thin, 1)):
            same = [not list(differences(without(one, "optimizer_steps"), without(other, "optimizer_steps")))
                    for one, other in zip(ours["epochs"], theirs["epochs"], strict=True)]
            check(f"X2 {name} for {epochs} of 3 epochs, indices {group}",
                  same == [True] * epochs + [False] * (3 - epochs), str(same))


def unit_logs() -> None:
    """The unit parts that ran beside the check runs."""
    for part in early_blocks_runs.UNIT_PARTS:
        path = shared.OUT / f"unit_{part}" / "log.txt"
        lines = path.read_text().splitlines() if path.exists() else []
        failed = [line for line in lines if line.startswith("FAIL")]
        count = re.fullmatch(r"(\d+)/(\d+) checks passed", lines[-1]) if lines else None
        passed = count is not None and count[1] == count[2] and int(count[1]) > 0 and not failed
        check(f"unit part {part}", passed, (failed or lines[-1:] or ["no log"])[0])


def main() -> int:
    """Compare a folder of check runs, or run one unit part.

    Returns
    -------
    int
        0 if every check passed, else 1
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs_dir", nargs="?")
    parser.add_argument("--unit-part", choices=tuple(UNIT_PARTS), default=None)
    parser.add_argument("--old-harness", type=Path, default=None, help="cifar_growth.py of commit 6577f3f8")
    parsed = parser.parse_args()
    functions: dict[str, Callable[[], None]]
    if parsed.unit_part is not None:
        functions = {parsed.unit_part: partial(UNIT_PARTS[parsed.unit_part], parsed.old_harness)}
    elif parsed.runs_dir is not None:
        shared.OUT = Path(parsed.runs_dir)
        functions = {"unit parts": unit_logs, "x1": x1, "x2": x2}
    else:
        parser.error("give <runs dir> or --unit-part")
    for name, function in functions.items():
        try:
            function()
        except Exception as error:  # report and continue
            check(f"{name} raised", False, f"{type(error).__name__}: {error}")
            traceback.print_exc()
    passed = sum(ok for _name, ok in shared.results)
    sys.stderr.flush()
    print(f"\n{passed}/{len(shared.results)} checks passed", flush=True)
    return 0 if passed == len(shared.results) else 1


if __name__ == "__main__":
    sys.exit(main())
