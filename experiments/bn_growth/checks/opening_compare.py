"""CPU checks of the late-channel runs (``--open-layers`` and the options next to it): the comparisons.

Usage::

    PYTHONPATH=src python experiments/bn_growth/checks/opening_compare.py <runs dir>
    PYTHONPATH=src python experiments/bn_growth/checks/opening_compare.py --unit-part NAME --old-harness <file>

The first form reads the outputs of ``opening_runs.py`` (one folder per check
run) and prints PASS or FAIL per check, then the count. The second one runs a
part of ``UNIT_PARTS`` in-process, on synthetic images; ``<file>`` is
``cifar_growth.py`` of commit 050a1015. Exit code 0 only if every check passes.
The parts are toy-sized: about a minute each on two threads.

The ``faults-*`` parts run copies of the harness with one fault each (``FAULTS``),
which ``opening_health.py`` or ``watched`` must catch, for the reason that the
fault causes.
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
import traceback
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import opening_analysis as analysis  # noqa: E402
import opening_health as health  # noqa: E402
import opening_runs  # noqa: E402
import sign_compare as shared  # noqa: E402
from branch_compare import prepared, refusal, report, run  # noqa: E402
from branch_health import VOLATILE, differences, summary  # noqa: E402
from width_compare import Fault  # noqa: E402


HARNESS = shared.HARNESS
check, load, module = shared.check, shared.load, shared.module
#: Options that the harness has gained since 050a1015, off by default.
NEW_OPTIONS = {"open_layers": None, "open_amounts": None, "open_dates": None, "open_start": None,
               "start_from_growing": False}
BLOCKS = 8
UNIT = [
    "--device", "cpu", "--optimizer", "adam", "--epochs", "7", "--batch-size", "16", "--limit-train-batches", "4",
    "--stats-batches", "2", "--eval-batch-size", "100", "--ablation-recalibration-batches", "2",
    "--zero-width-bn-fix", "--final-ablation", "--max-added-neurons", "20",
]
#: A sequence that opens two blocks, then widens both.
LAYERS, AMOUNTS = "0,3,0,3", "3,5,7,2"
TINY = [*UNIT, "--identity-gain-floor", "1", "--pair-records", "--scoring-batches", "2", "--scoring-batch-size", "32",
        "--amplitudes", "0,0.0625,1", "--statistical-threshold", "0", "--force-layers", LAYERS,
        "--growth-amounts", AMOUNTS]
#: TINY's early run, and the fixed-width run, which draws the images of a run that grows every second epoch.
EARLY = [*TINY, "--growth-every", "1", "--last-growth-epoch", "4", "--control-image-order", "2,6"]
FIXED = [*UNIT, "--growth-every", "2", "--last-growth-epoch", "6", "--hidden-widths", "10,0,0,7,0,0,0,0"]
OPENED = [*FIXED, "--open-layers", LAYERS, "--open-amounts", AMOUNTS]
EVENTS = 4
#: Steps per epoch, as in ``UNIT``.
BATCHES = 4
#: The tensors that ``--start-from-growing`` changes: the skip convolutions and the last layer.
STARTS = ("stages.1.0.downsample.2.weight", "stages.2.0.downsample.2.weight", "stages.3.0.downsample.2.weight",
          "post_net.4.weight", "post_net.4.bias")
#: Test images of the toy runs, which they evaluate many times.
TEST_IMAGES = 60


# ---------------------------------------------------------------------------
# Toy runs
# ---------------------------------------------------------------------------


class Watched(NamedTuple):
    """A toy run, with what its record cannot tell."""

    record: dict[str, Any]
    error: str
    #: Closed channels that moved or were given an optimizer state, open ones that did not train, an optimizer that was
    #: not renewed, and weights that an opening or the growing network's start should not have changed.
    problems: list[str]


def snapshot(model: Any) -> dict[str, torch.Tensor]:
    """A copy of every parameter and buffer."""
    return {name: tensor.clone() for name, tensor in model.state_dict().items()}


def changed_since(model: Any, before: dict[str, torch.Tensor]) -> list[str]:
    """Names of the parameters and buffers that differ from a copy."""
    return [name for name, tensor in model.state_dict().items() if not torch.equal(tensor, before[name])]


def checked_start(copy_start: Callable[..., list[str]], model: Any, *others: Any) -> tuple[list[str], list[str]]:
    """Copy the growing network's start, and compare every tensor before and after.

    Returns
    -------
    tuple[list[str], list[str]]
        what the harness says it changed, and what it should not have changed or did not report
    """
    before = snapshot(model)
    reported = copy_start(model, *others)
    changed = changed_since(model, before)
    return reported, [] if sorted(changed) == sorted(reported) == sorted(STARTS) else [
        f"the growing start changed {len(changed)} tensors and reported {len(reported)}"]


def checked_opening(open_channels: Callable[..., dict[str, Any]], network: Any, gates: Any, epoch: int,
                    layer_index: int, amount: int, begin: str) -> tuple[dict[str, Any], list[str]]:
    """Open channels, and compare every tensor before and after.

    Returns
    -------
    tuple[dict[str, Any], list[str]]
        the opening's record, and the tensors that it should not have changed: any, except for the outgoing weights of
        the new channels with zero start, which must be 0
    """
    model, before = network.model, snapshot(network.model)
    first = int(gates[layer_index].sum())
    record = open_channels(network, gates, epoch, layer_index, amount, begin)
    if begin == "zero":
        weight = model._growable_layers[layer_index].second_layer.weight
        name = next(name for name, parameter in model.named_parameters() if parameter is weight)
        before[name][:, first:first + amount] = 0
    return record, [f"the opening after epoch {epoch} changed {name}" for name in changed_since(model, before)]


def hidden_weights(model: Any) -> list[list[tuple[str, torch.nn.Parameter, int]]]:
    """The weights of the hidden channels of each block: name, parameter and the dimension that runs over channels."""
    return [[("incoming weights", block.first_layer.weight, 0), ("outgoing weights", block.second_layer.weight, 1),
             *((f"BatchNorm {name}", parameter, 0)
               for name, parameter in block.first_layer.post_layer_function.named_parameters())]
            for block in model._growable_layers]


def watched(path: Path, options: list[str]) -> Watched:
    """Run a harness on synthetic images, and look at its hidden channels just before each opening and at the end."""
    harness = prepared(path, f"harness_{abs(hash((str(path), *options)))}", 0, BLOCKS)
    make_optimizer, close_channels = harness.make_optimizer, harness.close_channels
    open_channels, run_ablation = harness.open_channels, harness.final_ablation
    load_images = harness.load_cifar10
    harness.load_cifar10 = lambda *arguments: {name: images if name.startswith("train") else images[:TEST_IMAGES]
                                               for name, images in load_images(*arguments).items()}
    problems: list[str] = []
    optimizers: list[torch.optim.Optimizer] = []
    start: list[list[torch.Tensor]] = []
    copy_start = harness.copy_growing_start
    #: The epoch after which Adam last started.
    renewed = [0]
    #: The model, and the channels that should be open, by block.
    models: list[Any] = []
    opened = [0] * BLOCKS

    def recorded_optimizer(*arguments: Any) -> Any:
        optimizers.append(make_optimizer(*arguments))
        return optimizers[-1]

    def recorded_closing(model: Any) -> Any:
        models.append(model)
        start.extend([parameter.detach().clone() for _name, parameter, _dimension in block]
                     for block in hidden_weights(model))
        return close_channels(model)

    def recorded_start(*arguments: Any) -> list[str]:
        reported, found = checked_start(copy_start, *arguments)
        problems.extend(found)
        return reported

    def look(epoch: int, when: str) -> None:
        steps = {int(state["step"]) for state in optimizers[-1].state.values()}
        if steps != {BATCHES * (epoch - renewed[0])}:
            problems.append(f"Adam's steps: {sorted(steps)}, not {BATCHES * (epoch - renewed[0])}, {when}")
        for number, block in enumerate(hidden_weights(models[0])):
            for (name, parameter, dimension), before in zip(block, start[number], strict=True):
                now, then = parameter.detach().movedim(dimension, 0), before.movedim(dimension, 0)
                closed = slice(opened[number], None)
                if not torch.equal(now[closed], then[closed]):
                    problems.append(f"closed channels: {name} moved, {when}")
                state = optimizers[-1].state.get(parameter, {})
                if any(state[key].movedim(dimension, 0)[closed].any() for key in ("exp_avg", "exp_avg_sq") if state):
                    problems.append(f"closed channels: {name} have an optimizer state, {when}")
                if any(torch.equal(now[channel], then[channel]) for channel in range(opened[number])):
                    problems.append(f"open channels: {name} did not train, {when}")

    def recorded_opening(network: Any, gates: Any, epoch: int, layer_index: int, amount: int, begin: str) -> Any:
        if epoch > 0:
            look(epoch, f"before the opening after epoch {epoch}")
            renewed[0] = epoch
        opened[layer_index] += amount
        record, found = checked_opening(open_channels, network, gates, epoch, layer_index, amount, begin)
        problems.extend(found)
        return record

    def recorded_ablation(*arguments: Any, **others: Any) -> Any:
        if models:
            look(int(options[options.index("--epochs") + 1]), "at the end")
        return run_ablation(*arguments, **others)

    harness.make_optimizer, harness.close_channels = recorded_optimizer, recorded_closing
    harness.open_channels, harness.final_ablation = recorded_opening, recorded_ablation
    harness.copy_growing_start = recorded_start
    record, error = run(harness, options)
    # Without its state kept, a run takes a fresh optimizer after every event that follows an epoch.
    expected = 1 + sum(event["epoch"] > 0 for event in record["growth"])
    if len(optimizers) != expected:
        problems.append(f"{len(optimizers)} optimizers, {expected} expected")
    return Watched(record, error, problems)


def late(start: str) -> list[str]:
    """The options of an arm with this start."""
    return [*OPENED, "--open-dates", f"1,{EVENTS}", "--open-start", start, "--start-from-growing"]


def references() -> tuple[Watched, Watched]:
    """TINY's early run and the fixed-width run.

    Raises
    ------
    RuntimeError
        if one of them fails, or an event of TINY's installs nothing
    """
    grown, fixed = watched(HARNESS, EARLY), watched(HARNESS, FIXED)
    for result in (grown, fixed):
        if result.error or result.problems:
            raise RuntimeError(f"a reference failed: {result.error or result.problems}")
    if any(event["rejected"] for event in grown.record["growth"]):
        raise RuntimeError("an event of the reference installed nothing")
    return grown, fixed


def toy_problems(result: Watched, grown: Watched, fixed: Watched, start: str | None) -> list[str]:
    """What stopped a toy run, or else what ``opening_health.py`` and ``watched`` find wrong with it.

    ``start`` is an arm's, or None for the repeat of the fixed-width run.
    """
    if result.error:
        return [result.error, *result.problems]
    plan = health.planned(grown.record, start)
    found = (health.repeat_problems(result.record, fixed.record, plan) if start is None else
             health.arm_problems(result.record, grown.record, fixed.record, plan, start))
    return found + result.problems


# ---------------------------------------------------------------------------
# Unit parts
# ---------------------------------------------------------------------------


def index_problems(harness: Any, old: Any) -> list[str]:
    """Follow-up indices of 050a1015 whose options or run name changed, with and without ``--smoke``."""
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
    script = (Path(__file__).resolve().parent / "run_opening_checks.sbatch").read_text()
    planned = f"--array=0-{len(opening_runs.TASKS) - 1})"
    return [] if planned in script else [f"the script does not name {planned}"]


def forced_events(arguments: argparse.Namespace, dates: range) -> dict[str, Any]:
    """The part of a forced run's record that a plan needs, from its options."""
    blocks, amounts = (map(int, text.split(",")) for text in (arguments.force_layers, arguments.growth_amounts))
    return {"growth": [{"epoch": date, "layer_index": block, "added_neurons": amount}
                       for date, block, amount in zip(dates, blocks, amounts, strict=True)]}


def unit_arguments(old_harness: Path | None) -> None:
    """Follow-up indices, run names and refused options. Parses only."""
    harness = module(HARNESS, "harness_arguments")
    report("U indices 0-561 are those of 050a1015, names included",
           ["no old harness"] if old_harness is None else index_problems(harness, module(old_harness, "harness_old")))
    report("U the submit script names every task", script_problems())
    configurations = harness.followup_configurations()
    check("U the stage ends at index 580", len(configurations) == 581, f"{len(configurations)} indices")
    parsed = [harness.parse_arguments(["--followup-index", str(index)]) for index in range(len(configurations))]
    problems, arms = [], []
    for index in range(analysis.FIRST_INDEX, len(parsed)):
        arguments = parsed[index]
        seed, arm = arguments.seed, analysis.arm_of({"config": vars(arguments)})
        repeat = index == analysis.REPEAT_INDEX
        if repeat != (arm is None) or (repeat and seed != 0):
            problems.append(f"arm or seed of {index}")
            continue
        arms.append((arm, seed))
        spread = arm != "Z"
        grown, fixed = parsed[(537 if spread else 525) + seed], parsed[(508 if spread else 498) + seed]
        plan = health.planned(forced_events(grown, range(1, 21)), None if repeat else analysis.ARMS[arm].start)
        problems += [f"{index}: {problem}" for problem in health.option_problems(
            {"config": vars(arguments)}, {"config": vars(fixed)}, plan.options)]
        if tuple(harness.growth_dates(grown)) != tuple(range(1, 21)):
            problems.append(f"dates of {index}'s partner")
        if tuple(plan.widths()) != harness.fixed_widths(arguments):
            problems.append(f"the openings of {index} do not fill the widths")
        if harness.control_dates(grown) != (fixed.growth_every, fixed.last_growth_epoch):
            problems.append(f"the partners of {index} do not see the same images")
    report("U indices 562-580 are the plan's, on the sequences of 525-530 and 537-542", problems)
    planned = [(arm, seed) for arm in ("Z", "GZ", "GD") for seed in range(6)] + [(None, 0)]
    check("U they are three arms of six seeds, then the repeat", arms == planned, str(arms))
    names = [harness.run_name(arguments) for arguments in parsed]
    check("U the 19 new run names are new", len(set(names[562:])) == 19 and not set(names[562:]) & set(names[:562]))

    for name, options in (("late", late("zero")), ("from the start", OPENED), ("TINY's early run", EARLY),
                          ("the growing start alone", [*FIXED, "--start-from-growing"])):
        message = refusal(harness, options)
        check(f"U accepted: {name}", not message, message)
    accepted = late("zero")
    refused = {
        "need --open-layers": [[*FIXED, "--open-amounts", "10,7"], [*FIXED, "--open-dates", "1,2"],
                               [*FIXED, "--open-start", "zero"]],
        "needs --optimizer adam": [[*accepted, "--optimizer", "sgd"], [*accepted, "--optimizer", "adamw"]],
        "needs --hidden-widths": [[*UNIT, "--start-from-growing"], [*UNIT, "--open-layers", "0", "--open-amounts", "1"],
                                  [*FIXED, "--open-layers", LAYERS]],
        "integers separated by commas": [
            [*accepted, "--open-amounts", "3,5,7"], [*accepted, "--open-amounts", "3,5,7,x"],
            [*accepted, "--open-layers", "0,3,0,"], [*accepted, "--open-dates", "1"],
            [*accepted, "--open-dates", "1,2,3"], [*accepted, "--open-dates", "a,b"]],
        "at least 0, and": [[*accepted, "--open-layers=-1,3,0,3"], [*accepted, "--open-amounts", "3,5,7,0"],
                            [*accepted, "--open-amounts=3,9,7,-2"]],
        "must add up to --hidden-widths": [
            [*accepted, "--open-amounts", "3,5,7,1"], [*accepted, "--open-amounts", "3,5,7,3"],
            [*accepted, "--open-layers", "0,3,0,0"], [*accepted, "--open-layers", "0,3,0,8"],
            [*accepted, "--hidden-widths", "10,0,0,7,1,0,0,0"]],
        "go together": [[*OPENED, "--open-dates", "1,4"], [*OPENED, "--open-start", "zero"]],
        "one per event": [[*accepted, "--open-dates", dates] for dates in ("0,3", "1,3", "1,5", "4,1", "4,7")],
    }
    report("U wrong openings are refused", [
        f"{' '.join(options[-4:])}: {message or 'accepted'}" for text, lists in refused.items() for options in lists
        if text not in (message := refusal(harness, options))])
    short = harness.parse_arguments([*FIXED[:-1], "0,0,0,5,0,0,0,0", "--open-layers", "3", "--open-amounts", "5",
                                     "--open-dates", "3,3", "--open-start", "zero", "--smoke"])
    check("U --smoke keeps a sequence shorter than its schedule", short.open_dates == "1,1", short.open_dates)


def unit_repeat(_old_harness: Path | None) -> None:
    """With every channel open from the start, the fixed-width run is repeated; from another start, it is not."""
    grown, fixed = references()
    repeat = watched(HARNESS, OPENED)
    report("U every channel open from the start repeats the fixed-width run", toy_problems(repeat, grown, fixed, None))
    check("U and its final ablation removes every event", not repeat.error
          and [entry["channels"] for entry in repeat.record["final_ablation"]["events"]] == [3, 5, 7, 2])
    other = watched(HARNESS, [*OPENED, "--start-from-growing"])
    changed = other.record.get("started_from_growing", [])
    check("U the growing network's start changes the skip convolutions and the last layer",
          sorted(changed) == sorted(STARTS) and not other.problems, f"{changed} {other.problems}")
    check("U and that is another run", not other.error
          and other.record["epochs"][0]["train_loss"] != fixed.record["epochs"][0]["train_loss"], other.error)


def unit_starts(_old_harness: Path | None) -> None:
    """At the stage's widths, the starts and all openings change the weights that they should, and nothing else."""
    harness, device = module(HARNESS, "harness_starts"), torch.device("cpu")
    for index in (562, 565, 568, 571, 574, 579):
        arguments = harness.parse_arguments(["--followup-index", str(index)])
        widths = harness.fixed_widths(arguments)
        torch.manual_seed(arguments.seed)
        model = harness.build_model(arguments.model, device, widths)
        _reported, problems = checked_start(harness.copy_growing_start, model, arguments.model, device, arguments.seed)
        for norm in (module for module in model.modules() if isinstance(module, torch.nn.BatchNorm2d)):
            norm.running_mean.normal_()
            norm.running_var.uniform_(0.5, 2)
        network, gates = harness.Network(model, [], {}), harness.close_channels(model)
        for epoch, event in zip(harness.opening_dates(arguments), harness.opening_events(arguments), strict=True):
            record, found = checked_opening(harness.open_channels, network, gates, epoch, *event, arguments.open_start)
            problems += found + health.installed_problems(record, widths[event[0]], arguments.open_start)
        if [int(gate.sum()) for gate in gates] != list(widths):
            problems.append("channels that stay closed")
        report(f"U index {index} opens its channels and changes nothing else", problems)


def closed_network_problems(harness: Any) -> list[str]:
    """Differences between a network whose channels are closed and the growing network, in what they compute."""
    device, seed = torch.device("cpu"), 3
    torch.manual_seed(seed)
    growing = harness.build_model("resnet18", device)
    state = torch.get_rng_state()
    torch.manual_seed(seed)
    closed = harness.build_model("resnet18", device, (3, 0, 5, 2, 0, 4, 1, 6))
    harness.copy_growing_start(closed, "resnet18", device, seed)
    problems = [] if torch.equal(state, torch.get_rng_state()) else ["another global random state"]
    gates = harness.close_channels(closed)
    if [int(gate.numel()) for gate in gates] != [3, 0, 5, 2, 0, 4, 1, 6] or any(gate.any() for gate in gates):
        problems.append("gates")
    images, labels = torch.randn(8, 3, 32, 32), torch.randint(0, 10, (8,))
    gradients = []
    for model in (growing, closed):
        model.train()
        output = model(images)
        torch.nn.functional.cross_entropy(output, labels).backward()
        gradients.append((output.detach(), {name: parameter.grad for name, parameter in model.named_parameters()
                                            if parameter.grad is not None and parameter.grad.any()}))
    (expected, ours), (found, theirs) = gradients
    if not torch.equal(expected, found):
        problems.append("the output")
    if set(ours) != set(theirs) or any(not torch.equal(ours[name], theirs[name]) for name in ours):
        problems.append("the gradients")
    return problems


def unit_closed(_old_harness: Path | None) -> None:
    """While its channels are closed, the network is the growing network before its first event."""
    report("U a closed network computes what the growing one does, and learns the same",
           closed_network_problems(module(HARNESS, "harness_closed")))
    # Both do their first event after the third epoch.
    schedule = ["--growth-every", "3", "--last-growth-epoch", "3", "--epochs", "5"]
    grown = watched(HARNESS, [*TINY, *schedule, "--force-layers", "3", "--growth-amounts", "5"])
    options = [*UNIT, *schedule, "--hidden-widths", "0,0,0,5,0,0,0,0", "--open-layers", "3", "--open-amounts", "5",
               "--open-dates", "3,3", "--open-start", "default"]
    for name, added, expected in (("from the growing start", ["--start-from-growing"], True),
                                  ("from its own", [], False)):
        closed = watched(HARNESS, [*options, *added])
        same = [all(ours[key] == theirs[key] for key in health.EPOCH_NUMBERS)
                for ours, theirs in zip(closed.record["epochs"], grown.record["epochs"], strict=True)]
        check(f"U {name}, the epochs before the first event are {'' if expected else 'not '}the growing run's",
              not closed.error and not grown.error and same == [expected] * 3 + [False] * 2, f"{same} {closed.error}")


def unit_arms(_old_harness: Path | None) -> None:
    """Both starts pass the health check, and closed channels keep their weights and an empty optimizer state."""
    grown, fixed = references()
    for start in ("zero", "default"):
        result = watched(HARNESS, late(start))
        report(f"U {start} start: healthy, closed channels untouched, a fresh optimizer per opening",
               toy_problems(result, grown, fixed, start))
        if not result.error:
            check(f"U {start} start: the final ablation has its events and groups",
                  [entry["channels"] for entry in result.record["final_ablation"]["events"]] == [3, 5, 7, 2]
                  and {"first_installs", "regrowths"} <= set(result.record["final_ablation"]["groups"]),
                  str(list(result.record["final_ablation"]["groups"])))
            runs = {0: result.record}
            with mock.patch.object(analysis, "AGES", (1, 2)):
                history = analysis.channel_history(runs)
            events, losses = analysis.event_histories(runs), analysis.event_losses(runs)
            weights = [event["outgoing weights"] for event in events]
            check(f"U {start} start: the analysis reads the record", len(analysis.lost_without(runs)) == EVENTS
                  and [len(values) for values in weights] == [7, 6, 5, 4] and len(losses["after"]) == EVENTS
                  and all((values[0] == 0) == (start == "zero") and values[1] > 0 for values in weights)
                  and list(history) == ["first channels of a block", "later channels"], str(weights))


GATE = "        gates.append(torch.zeros(1, "
OPEN = "    gate[:, first:last] = 1.0\n"
ZERO = "        layer.weight[:, first:last] = 0.0\n"
PICK = "    gate, layer = gates[layer_index], network.model._growable_layers[layer_index].second_layer\n"
COPY = "        parameters[key].copy_(start)\n    return changed"
TRACK = "    network.tracked_channels.append((event, layer, first, last))\n    return {"
WHEN = "            if epoch + 1 in openings:\n                opening = open_channels(network, gates, epoch + 1, " \
       "*openings[epoch + 1], arguments.open_start)\n"
RENEWED = "                payload[\"growth\"].append(opening)\n" \
          "                optimizer = make_optimizer(model, arguments, learning_rate)\n"
#: Fault parts: the start of the arm that a faulty copy runs (None: the repeat), and the faults.
FAULTS: dict[str, tuple[str | None, dict[str, Fault]]] = {
    "faults-gates": ("zero", {
        "closed channels that leak": Fault(((GATE, "        gates.append(torch.full((1, "),
                                            ("1, block.hidden_neurons, 1, 1, device",
                                             "1, block.hidden_neurons, 1, 1), 1e-3, device")),
                                           "before the first opening"),
        "no gate at all": Fault(
            (("(inputs[0] * gate, *inputs[1:])", "(inputs[0], *inputs[1:])"),), "before the first opening"),
        "one channel too many": Fault(((OPEN, OPEN.replace("last]", "last + 1]")),),
                                      "closed channels: "),
        "channels that stay closed": Fault(((OPEN, ""),), "the channels that are open at the end"),
        "a gradient through closed gates": Fault(
            (("(inputs[0] * gate, *inputs[1:])",
              "(inputs[0] * gate + (inputs[0] - inputs[0].detach()) * (1 - gate), *inputs[1:])"),),
            "closed channels: incoming weights moved"),
    }),
    "faults-starts": ("zero", {
        "a zero start that is not zero": Fault(((ZERO, "        pass\n"),),
                                               "an opening with outgoing weights 0 changed the network"),
        "a zero start for the whole block": Fault(((ZERO, ZERO.replace("first:last", ":last")),),
                                                  "an opening with outgoing weights 0 changed the network"),
        "zeros in another block": Fault(
            ((PICK, PICK.replace("_growable_layers[layer_index]", "_growable_layers[3 - layer_index]")),),
            "an opening with outgoing weights 0 changed the network"),
        "the fixed-width network's own start": Fault(((COPY, "        pass\n    return changed"),),
                                                     "before the first opening"),
        "another seed's start": Fault((("    torch.manual_seed(seed)\n    growing = build_model(name, device)",
                                        "    torch.manual_seed(seed + 1)\n    growing = build_model(name, device)"),),
                                      "before the first opening"),
    }),
    "faults-events": ("default", {
        "a default start that is zero": Fault((("    if start == \"zero\":\n", "    if True:\n"),),
                                              "an opening with default weights changed nothing"),
        "openings one epoch late": Fault(
            ((WHEN, WHEN.replace("epoch + 1 in", "epoch in").replace("[epoch + 1]", "[epoch]")),),
            "dates, blocks or amounts of the openings"),
        "another block than recorded": Fault(
            ((PICK, "    layer_index = 3 - layer_index\n" + PICK),
             ("\"layer_index\": layer_index, \"added_neurons\": amount,",
              "\"layer_index\": 3 - layer_index, \"added_neurons\": amount,")), "closed channels: "),
        "channels of another event in the records": Fault(
            ((TRACK, TRACK.replace("first, last)", "0, last)")),), "the channels recorded after an epoch"),
    }),
    "faults-weights": ("default", {
        "a default start at a tenth of its size": Fault(
            ((OPEN, OPEN + "    if start == \"default\":\n        layer.weight[:, first:last] *= 0.1\n"),),
            "channels that open with other outgoing weights than default"),
        "an opening that halves the open channels": Fault(
            ((OPEN, OPEN + "    layer.weight[:, :first] *= 0.5\n"),), "changed stages."),
        "an opening that shrinks the incoming weights": Fault(
            ((OPEN, OPEN + "    layer.previous_module.weight[first:last] *= 0.1\n"),), "changed stages."),
        "an opening that resets BatchNorm's averages": Fault(
            ((OPEN, OPEN + "    layer.previous_module._leading_growing_batch_norm().reset_running_stats()\n"),),
            "changed stages."),
        "a growing start that also shrinks the hidden weights": Fault(
            ((COPY, COPY.replace("    return changed", "    for block in model._growable_layers:\n"
                                 "        block.first_layer.weight.mul_(0.1)\n    return changed")),),
            "the growing start changed"),
    }),
    "faults-optimizer": ("zero", {
        "an optimizer that is kept": Fault(
            ((RENEWED, RENEWED.splitlines(keepends=True)[0]),), "1 optimizers, 5 expected"),
        "a fresh optimizer that is not used": Fault(
            ((RENEWED, RENEWED.replace("optimizer = make", "_unused = make")),), "Adam's steps: []"),
        "a fresh optimizer with the old state": Fault(
            ((RENEWED, RENEWED.replace("optimizer = make", "old_state = optimizer.state_dict()\n"
                                       "                optimizer = make")
              + "                optimizer.load_state_dict(old_state)\n"),), "Adam's steps: [8], not 4"),
        "a fresh optimizer one epoch late": Fault(
            ((RENEWED, RENEWED.splitlines(keepends=True)[0]),
             (WHEN, "            if epoch in openings:\n"
                    "                optimizer = make_optimizer(model, arguments, learning_rate)\n" + WHEN)),
            "Adam's steps: [], not 4"),
    }),
    "faults-repeat": (None, {
        "a network that starts closed": Fault(
            (("            payload[\"growth\"] += [open_channels(network, gates, 0, *event, \"default\") "
              "for event in events]\n", "            pass\n"),), "dates, blocks or amounts of the openings"),
        "channels that open with outgoing weights 0": Fault(
            (("(network, gates, 0, *event, \"default\")", "(network, gates, 0, *event, \"zero\")"),), "repeat: "),
        "the growing network's start": Fault(
            (("        if arguments.start_from_growing:\n", "        if arguments.open_layers:\n"),), "repeat: "),
        "one channel that stays closed": Fault(
            ((OPEN, OPEN.replace("first:last]", "first:last - (layer_index == 3 and first == 5)]")),), "repeat: "),
    }),
}


def unit_faults(part: str, _old_harness: Path | None) -> None:
    """Every faulty copy of a part is caught, for the reason its fault causes."""
    grown, fixed = references()
    start, faults = FAULTS[part]
    source = HARNESS.read_text()
    for name, fault in faults.items():
        faulty = source
        for old, new in fault.edits:
            if faulty.count(old) != 1:
                raise ValueError(f"{name}: {faulty.count(old)} occurrences of {old!r}")
            faulty = faulty.replace(old, new)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "faulty.py"
            path.write_text(faulty)
            problems = toy_problems(watched(path, OPENED if start is None else late(start)), grown, fixed, start)
        caught = [problem for problem in problems if fault.caught_by in problem]
        check(f"U caught: {name}", bool(caught), (caught or problems or ["nothing found"])[0])


UNIT_PARTS: dict[str, Callable[[Path | None], None]] = {
    "arguments": unit_arguments, "starts": unit_starts, "repeat": unit_repeat, "closed": unit_closed,
    "arms": unit_arms,
    **{part: partial(unit_faults, part) for part in FAULTS},
}
assert tuple(UNIT_PARTS) == opening_runs.UNIT_PARTS, "opening_runs.py runs every unit part"


# ---------------------------------------------------------------------------
# Check runs
# ---------------------------------------------------------------------------


def o1() -> None:
    """Without the new options, the harness writes the same records as 050a1015."""
    for name in opening_runs.UNCHANGED:
        old, new = load(f"o1_{name}_old"), load(f"o1_{name}_new")
        problems = summary("records", differences(new, old, "", VOLATILE | {"environment", "config"}))
        problems += summary("options", differences(
            new["config"], old["config"] | NEW_OPTIONS, "", frozenset({"output_dir"})))
        if new["status"] not in ("done", "stopped", "branched") or not (
                new["growth"] or "branch" in new or new["hidden_widths"]):
            problems.append(f"status {new['status']}, {len(new['growth'])} events")
        if new["growth"] and all(event["rejected"] for event in new["growth"]):
            problems.append("no event installed anything")
        if new["config"]["final_ablation"] and new["status"] == "done" and "check" not in new["final_ablation"]:
            problems.append("no final ablation")
        report(f"O1 {name}: same records as 050a1015", problems)


#: What ``--smoke`` changes: three short epochs, and two events at a lower cap, which do not fill the widths.
NOT_IN_SMOKE = "the training loss did not fall"


def o2() -> None:
    """The stage's indices run end to end with --smoke, on the images of the runs they are compared with."""
    harness = module(HARNESS, "harness_o2")
    for group in opening_runs.SMOKE_GROUPS:
        records = {index: load(f"o2_index{index}") for index in group}
        grown, fixed = (records[index] for index in group[:2])
        check(f"O2 the partners {group[0]} and {group[1]} end", grown["status"] == fixed["status"] == "done"
              and len(grown["growth"]) == 2 and not any(event["rejected"] for event in grown["growth"]))
        for index in group[2:]:
            record = records[index]
            arguments = harness.parse_arguments([*opening_runs.SMOKE, "--followup-index", str(index)])
            problems = [] if record["run"] == harness.run_name(arguments) else [f"named {record['run']}"]
            if record["status"] != "done":
                problems.append(f"status {record['status']}")
            elif index == analysis.REPEAT_INDEX:
                # Every event of the sequence: without dates, --smoke leaves the openings as they are.
                events = [{"epoch": 0, "layer_index": layer, "added_neurons": amount}
                          for layer, amount in harness.opening_events(arguments)]
                problems += health.repeat_problems(record, fixed, health.planned({"growth": events}, None))
            else:
                start = analysis.ARMS[analysis.arm_of(record)].start
                problems += health.arm_problems(record, grown, fixed, health.planned(grown, start), start)
            report(f"O2 index {index} end to end ({record['run']})",
                   [problem for problem in problems if NOT_IN_SMOKE not in problem])


def unit_logs() -> None:
    """The unit parts that ran beside the check runs."""
    for part in opening_runs.UNIT_PARTS:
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
    parser.add_argument("--old-harness", type=Path, default=None, help="cifar_growth.py of commit 050a1015")
    parsed = parser.parse_args()
    functions: dict[str, Callable[[], None]]
    if parsed.unit_part is not None:
        functions = {parsed.unit_part: partial(UNIT_PARTS[parsed.unit_part], parsed.old_harness)}
    elif parsed.runs_dir is not None:
        shared.OUT = Path(parsed.runs_dir)
        functions = {"unit parts": unit_logs, "o1": o1, "o2": o2}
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
