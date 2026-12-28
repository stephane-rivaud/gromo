"""CPU checks of the runs on the cause of TINY's gain (follow-up indices 656-688), on small random images.

Usage::

    PYTHONPATH=src python experiments/bn_growth/checks/cause_compare.py --old-harness <file> [--part NAME]

``<file>`` is ``cifar_growth.py`` of commit 3485add5, which made the last finished runs. Without ``--part``, every entry
of ``PARTS`` runs in turn; the parts do not depend on each other. Exit code 0 only if every check passes. They need no
cluster and no data set. ``arguments`` holds for the commit that added these runs only: it pins the last index.

* ``arguments`` parses only: indices 0-655 keep their options and names, the new ones are the plan's, and options that
  do not belong together are refused.
* ``old-*`` train small networks of every finished kind with both harnesses: every weight is the same.
* ``start`` builds the copies at real widths, and compares them with TINY's thin start.
* ``refreshed`` compares a growing run that logs refreshed scores with one that does not, and these scores with ones
  whose BatchNorm statistics are averaged here. Nothing of the scored copy may stay in memory: at real widths, one holds
  over 1 GiB. ``refreshed-nothing`` leaves the refresh out: the scores are the step's.
* ``copies`` runs a growing network, its copy with random channels and its final widths, and checks the records, the
  weights of closed and open channels, the sources that are refused, and that the analysis reads the records.
* ``trial`` runs what the GPU check compares: nine epochs of the finished kinds, repeated, and of a copy.
* ``faults-copies`` and ``fault-refresh-*`` run copies of the harness with one fault each, which ``cause_health.py``
  must catch for the reason that the fault causes.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import statistics
import sys
import tempfile
import traceback
import weakref
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cause_analysis as analysis  # noqa: E402
import cause_health as health  # noqa: E402
import sign_compare as shared  # noqa: E402
import tiny_widths_compare as small  # noqa: E402
from branch_compare import refusal, report, synthetic_images  # noqa: E402
from branch_health import VOLATILE, differences, index_list, summary, without  # noqa: E402
from tiny_widths_compare import ADAM, MIDDLE, SHORT, SMALL, SMALL_START, UNTRAINED, Schedule, Watched  # noqa: E402
from tiny_widths_compare import same_tensors, watched  # noqa: E402
from width_compare import Fault  # noqa: E402

HARNESS = shared.HARNESS
check, module = shared.check, shared.module
#: First new index, and the number of all indices.
FIRST, INDICES = 656, 689
#: Follow-up indices of E, BW and TG, for seed 0.
FIXED, WIDENED, GROWN = 508, 609, 623
#: Options that the harness has gained since 3485add5, at their defaults.
NEW_OPTIONS = {"openings_from_source": False, "refreshed_scores": None}
#: The array ranges that ``run_followup.sbatch`` names.
RANGES = ("656-665", "666-675", "676-685", "686-688")
#: Batches that refresh the BatchNorm statistics in the small runs, and the first seed of their stream.
REFRESH_BATCHES, REFRESH_STREAM = 4, 80_000
REFRESHED = ["--refreshed-scores", str(REFRESH_BATCHES)]
#: The seed of the small runs that stand for the new ones. The finished runs that they are compared with have seed 0.
SEED = 1
NEW_SEED = ["--seed", str(SEED)]
STOPPED = ["--stop-after-epoch", str(health.tiny.REPEATED_EPOCHS)]
#: Final widths of two finished runs of TG, by seed.
REAL_WIDTHS = {0: (131, 23, 91, 98, 51, 23, 74, 32), 5: (80, 45, 76, 96, 45, 19, 44, 27)}


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------


def index_problems(harness: Any, old: Any) -> list[str]:
    """Finished follow-up indices whose options or run name changed, with and without ``--smoke``."""
    before, after = old.followup_configurations(), harness.followup_configurations()
    problems = [] if len(before) == FIRST else [f"{len(before)} old indices"]
    for index, configuration in enumerate(before):
        if after[index] != configuration | NEW_OPTIONS:
            problems.append(f"configuration {index}")
        for smoke in ([], ["--smoke"]):
            options = [*smoke, "--followup-index", str(index)]
            refusals = [refusal(either, options) for either in (harness, old)]
            if refusals != ["", ""]:
                # TINY's own runs have no smoke version.
                problems += [] if smoke and refusals[0] == refusals[1] else [f"{index} {smoke} is refused"]
                continue
            parsed, parsed_before = harness.parse_arguments(options), old.parse_arguments(options)
            if vars(parsed) != vars(parsed_before) | NEW_OPTIONS or harness.run_name(parsed) != old.run_name(
                    parsed_before):
                problems.append(f"options or name of {index} {smoke}")
    return problems


def planned_options(index: int, parsed: Sequence[argparse.Namespace]) -> dict[str, Any]:
    """The options that the plan gives a new index, from those of the finished runs."""
    short = {"stop_after_epoch": 9}
    if index in (686, 687):
        return vars(parsed[{686: GROWN, 687: WIDENED}[index]]) | short | (
            {"refreshed_scores": 50} if index == 686 else {"replicate_tag": 2})
    block, place = divmod(index - FIRST, 10)
    grown, fixed = vars(parsed[GROWN + place]), vars(parsed[FIXED + place])
    if block == 0:
        return grown | {"seed": 10 + place, "refreshed_scores": 50}
    source = {"seed": 10 + place, "hidden_widths": None, "widths_from_index": FIRST + place}
    if block == 2:
        return fixed | source
    if index == 688:
        grown, fixed = vars(parsed[GROWN]), vars(parsed[FIXED])
        source = {"seed": 0, "hidden_widths": None, "widths_from_index": GROWN} | short
    return fixed | source | {
        "openings_from_source": True, "open_start": "default", "restart_dates": "1,20",
        "start_widths": grown["start_widths"], "target_widths": fixed["hidden_widths"]}


#: Options that do not belong together, added to those of the first copy (index 666).
REFUSED_COPIES = {
    "no source": {"widths_from_index": None}, "no start": {"start_widths": None}, "no target": {"target_widths": None},
    "no kind of start": {"open_start": None}, "openings of its own": {"open_layers": "0", "open_amounts": "1"},
    "dates of its own": {"open_epochs": "0,1"}, "a growing start": {"start_from_growing": True},
    "SGD": {"optimizer": "sgd"}, "a growing run": {"select_by": "neurons-equal-cost"},
    "growth steps": {"growths_per_date": 4}, "widths of its own": {"hidden_widths": "9" + ",9" * 7},
    "refreshed scores": {"refreshed_scores": 50}, "growth dates": {"first_growth_epoch": 3},
}
#: The same for the first growing run (index 656).
REFUSED_GROWN = {
    "no batch": {"refreshed_scores": 0}, "another choice": {"select_by": "score"},
    "openings of a source": {"openings_from_source": True},
}


def refused(harness: Any, index: int, changes: Mapping[str, Any]) -> bool:
    """Whether the harness refuses the options of an index with these changes."""
    changed = harness.followup_configurations()[index] | changes
    with mock.patch.object(harness, "followup_configurations", lambda: [changed]):
        return bool(refusal(harness, ["--followup-index", "0"]))


def check_arguments(old_harness: Path) -> None:
    """The finished indices, the new ones, the refusals and the submit script. Trains nothing."""
    harness, old = module(HARNESS, "harness_arguments"), module(old_harness, "harness_old")
    report("indices 0-655 are unchanged, names included", index_problems(harness, old))
    number = len(harness.followup_configurations())
    check("the last index is 688", number == INDICES, f"{number} indices")
    parsed = [harness.parse_arguments(["--followup-index", str(index)]) for index in range(number)]
    report("indices 656-688 are the plan's", [
        f"{index}: option {name}" for index in range(FIRST, INDICES)
        for name, value in (planned_options(index, parsed) | {"followup_index": index}).items()
        if vars(parsed[index])[name] != value])
    arms = [(analysis.arm_of({"config": vars(arguments)}), arguments.seed) for arguments in parsed[FIRST:]]
    check("they are TG2, Q and P2 of seeds 10-19, and three short runs of seed 0", arms == [
        *((arm, seed) for arm in ("TG2", "Q", "P2") for seed in range(10, 20)), *[(None, 0)] * 3])
    names = [harness.run_name(arguments) for arguments in parsed]
    check("the 33 new run names are new",
          len(set(names[FIRST:])) == INDICES - FIRST and not set(names[FIRST:]) & set(names[:FIRST]))
    for index, changes in ((666, REFUSED_COPIES), (656, REFUSED_GROWN)):
        check(f"the options of index {index} are accepted", not refused(harness, index, {}))
        report(f"options that do not belong with those of index {index} are refused",
               [name for name, change in changes.items() if not refused(harness, index, change)])
    script = (HARNESS.parent / "run_followup.sbatch").read_text()
    check("the submit script names the new indices", "--array=656-665" in script and all(
        ranges in script for ranges in RANGES) and sorted(
            index for ranges in RANGES for index in index_list(ranges)) == list(range(FIRST, INDICES)))


# ---------------------------------------------------------------------------
# Finished kinds of runs
# ---------------------------------------------------------------------------


def compared(name: str, ours: Watched, theirs: Watched, left_out: Sequence[str] = ("config", "environment")) -> None:
    """Report every difference between two runs: records but for what is ``left_out``, weights, and images."""
    problems = [error for error in (ours.error, theirs.error) if error]
    problems += summary("record", differences(without(ours.record, *left_out), without(theirs.record, *left_out),
                                              "", VOLATILE))
    if len(ours.epochs) != len(theirs.epochs) or not ours.epochs or not all(
            map(same_tensors, ours.epochs, theirs.epochs)):
        problems.append("weights")
    if [step[:2] for step in ours.steps] != [step[:2] for step in theirs.steps]:
        problems.append("images of the growth steps")
    report(name, problems)


def check_old_kinds(names: Sequence[str], old_harness: Path) -> None:
    """Runs of finished kinds are the old harness's, bit for bit."""
    for name in names:
        options = [*SMALL, *small.OLD_KINDS[name], "--epochs", "7"]
        compared(f"{name}: the old harness's run, every weight and record", watched(HARNESS, options),
                 watched(old_harness, options))


def check_old_grown(old_harness: Path) -> None:
    """TG and P, too, are the old harness's, bit for bit."""
    SHORT.apply()
    shorter = ["--epochs", "7", "--restart-dates", "1,5"]
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        result = small.grown_run(HARNESS, SHORT, shorter, folder=folder)
        compared("TG: the old harness's run, every weight and record", result,
                 small.grown_run(old_harness, SHORT, shorter))
        source = indexed(folder, result.record, GROWN)
        options = [*SMALL, *ADAM, "--epochs", "7", "--seed", "0", "--widths-from-index", str(GROWN),
                   "--widths-source-dir", str(folder)]
        ours, theirs = watched(HARNESS, options), watched(old_harness, options)
        compared("P: the old harness's run, every weight and record", ours, theirs)
        check("P has the widths of its source", ours.record["hidden_widths"] == source["final_widths"])


# ---------------------------------------------------------------------------
# The start of the copies
# ---------------------------------------------------------------------------


def weights_of(block: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """The incoming and the outgoing weights of every hidden channel of a block, one row per channel."""
    return block.first_layer.weight.flatten(1), block.second_layer.weight.transpose(0, 1).flatten(1)


def repeated_channels(model: Any, start: Sequence[int]) -> int:
    """How many later channels have the incoming or the outgoing weights of another channel of their block."""
    found = 0
    for block, width in zip(model._growable_layers, start, strict=True):
        for weights in weights_of(block):
            gaps = torch.cdist(weights[width:], weights) + torch.eye(len(weights))[width:]
            found += int((gaps == 0).any(1).sum())
    return found


def later_sizes(model: Any, start: Sequence[int], widths: Sequence[int]) -> list[float]:
    """The size of the later channels' weights, incoming and outgoing, relative to PyTorch's for these widths.

    PyTorch draws a convolution's weight with variance 1 / (3 x inputs x kernel size).
    """
    sizes = []
    for block, width, final in zip(model._growable_layers, start, widths, strict=True):
        if final == width:
            continue
        incoming, outgoing = weights_of(block)
        sizes += [float(incoming[width:].std()) * (3 * incoming.shape[1]) ** 0.5,
                  float(outgoing[width:].std()) * (27 * final) ** 0.5]
    return sizes


@torch.no_grad()
def check_start(_old_harness: Path) -> None:
    """A copy starts as TINY's thin network, at real widths, and its later channels as a new network's."""
    harness, cpu = module(HARNESS, "harness_start"), torch.device("cpu")
    images = synthetic_images(1)["test_x"][:32]
    for place, widths in REAL_WIDTHS.items():
        arguments = harness.parse_arguments(["--followup-index", str(666 + place)])
        source = harness.parse_arguments(["--followup-index", str(FIRST + place)])
        start, seed = harness.parsed_widths(source.start_widths), source.seed
        torch.manual_seed(seed)
        thin, copied = harness.build_thin_start(source, cpu)
        torch.manual_seed(seed)
        state = torch.get_rng_state()
        wide, changed = harness.build_copy_start(arguments, cpu, widths)
        check(f"seed {seed}: the same copied tensors, and the random stream left as it was",
              copied == changed and torch.equal(state, torch.get_rng_state()))
        problems, whole = [], dict(wide.named_parameters())
        for name, tensor in thin.named_parameters():
            if not torch.equal(tensor, whole[name][tuple(slice(size) for size in tensor.shape)]):
                problems.append(name)
        report(f"seed {seed}: every tensor of the thin start is a part of the copy's", problems)
        check(f"seed {seed}: no later channel repeats another one", repeated_channels(wide, start) == 0)
        sizes = later_sizes(wide, start, widths)
        check(f"seed {seed}: the later channels have the default size of the final widths, both ways",
              all(abs(size - 1) < 0.05 for size in sizes), f"{min(sizes):.3f} to {max(sizes):.3f}")
        for gate, width in zip(harness.close_channels(wide), start, strict=True):
            gate[:, :width] = 1
        for mode in ("train", "eval"):
            outputs = [getattr(model, mode)()(images) for model in (thin, wide)]
            gap = float((outputs[0] - outputs[1]).abs().max())
            check(f"seed {seed}: it computes what the thin start computes, {mode} mode", gap < 1e-5, f"gap {gap:.1e}")
    # At equal widths, only the seed can make the later channels differ.
    arguments = harness.parse_arguments(["--followup-index", "666"])
    drawn = []
    for seed in (10, 11):
        arguments.seed = seed
        drawn.append(harness.build_copy_start(arguments, cpu, REAL_WIDTHS[0])[0])
    first = harness.parsed_widths(arguments.start_widths)
    check("the later channels of two seeds differ, every one of them", not any(
        bool((one[width:] == other[width:]).all(1).any())
        for block, twin, width in zip(*(model._growable_layers for model in drawn), first, strict=True)
        for one, other in zip(weights_of(block), weights_of(twin), strict=True)))


# ---------------------------------------------------------------------------
# Refreshed scores
# ---------------------------------------------------------------------------


def refreshed_alone(original: Callable[..., list[float]], harness: Any, network: Any, arguments: Any, inputs: Any
                    ) -> list[float]:
    """``scores_alone`` of a copy of the network whose BatchNorm statistics are averaged here, over the same batches."""
    model = copy.deepcopy(network.model)
    seen: dict[Any, list[tuple[torch.Tensor, torch.Tensor]]] = {}
    handles = [norm.register_forward_pre_hook(lambda layer, images: seen.setdefault(layer, []).append(
        (images[0].mean((0, 2, 3)), images[0].var((0, 2, 3)))))
        for norm in model.modules() if isinstance(norm, torch.nn.modules.batchnorm._BatchNorm)]
    generator = torch.Generator().manual_seed(REFRESH_STREAM + 100 * arguments.seed + inputs.event)
    model.train()
    with torch.no_grad():
        for images, _labels in itertools.islice(harness.training_batches(
                harness.load_cifar10(), arguments.batch_size, generator), REFRESH_BATCHES):
            model(images)
    for handle in handles:
        handle.remove()
    for norm, batches in seen.items():
        means, variances = zip(*batches, strict=True)
        norm.running_mean, norm.running_var = torch.stack(means).mean(0), torch.stack(variances).mean(0)
    model.eval()
    if len(seen) != len(handles):
        raise RuntimeError(f"{len(handles) - len(seen)} BatchNorms saw no image")
    return original(harness, network._replace(model=model), arguments, inputs)


class Leftovers:
    """What each call of ``refreshed_scores`` leaves behind: modules of the copy, and a moved global random stream."""

    def __init__(self) -> None:
        self.alive: list[int] = []
        self.same_stream: list[bool] = []

    def module(self, path: Path, name: str) -> Any:
        """The harness of a file, observed. It replaces ``small.module``."""
        harness, copies = module(path, name), []
        copy_network, refreshed_scores = harness.copy_network, harness.refreshed_scores

        def copied(network: Any) -> Any:
            result = copy_network(network)
            copies.extend(weakref.ref(part) for part in result.model.modules())
            return result

        def scored(*arguments: Any) -> Any:
            copies.clear()
            state = torch.get_rng_state()
            result = refreshed_scores(*arguments)
            self.alive.append(sum(part() is not None for part in copies) if copies else -1)
            self.same_stream.append(torch.equal(state, torch.get_rng_state()))
            return result

        harness.copy_network, harness.refreshed_scores = copied, scored
        return harness


def check_refreshed(_old_harness: Path) -> None:
    """Logging refreshed scores changes nothing else and leaves nothing behind; they are those of a refreshed copy."""
    SHORT.apply()
    left = Leftovers()
    with mock.patch.object(small, "scores_alone", partial(refreshed_alone, small.scores_alone)), mock.patch.object(
            small, "module", left.module):
        logged = small.grown_run(HARNESS, SHORT, [*REFRESHED, *NEW_SEED], alone=True)
    plain = small.grown_run(HARNESS, SHORT, NEW_SEED)
    check("nothing of a scored copy stays in memory", left.alive == [0, 0], f"modules alive: {left.alive}")
    check("the global random stream is left as it was", left.same_stream == [True, True])
    problems = [] if all("refreshed" in event for event in logged.record["growth"]) else ["no refreshed scores"]
    events = [without(event, "refreshed") for event in logged.record["growth"]]
    report("every growth step has refreshed scores", problems)
    compared("logging them changes no weight, no image and no other record",
             logged._replace(record=logged.record | {"growth": events}), plain, ("config", "environment", "run"))
    gaps = [max(abs(one / other - 1) for one, other in zip(event["refreshed"]["neurons"], step.alone, strict=True))
            for event, step in zip(logged.record["growth"], logged.steps, strict=True)]
    own = [max(abs(one / other - 1) for one, other in zip(event["equal_cost"]["neurons"], step.alone, strict=True))
           for event, step in zip(logged.record["growth"], logged.steps, strict=True)]
    check("they are those of a proposal for each block alone, after averaging the statistics here",
          max(gaps) < 1e-3 < min(own), f"largest gap {max(gaps):.1e}, to the step's own scores {min(own):.1e}")


def edited(folder: Path, edits: Sequence[tuple[str, str]]) -> Path:
    """A copy of the harness with some texts replaced, each of which must occur once.

    Raises
    ------
    ValueError
        if one of them does not
    """
    source = HARNESS.read_text()
    for old, new in edits:
        if source.count(old) != 1:
            raise ValueError(f"{source.count(old)} occurrences of {old!r}")
        source = source.replace(old, new)
    path = folder / "edited.py"
    path.write_text(source)
    return path


NO_REFRESH = ((
    "        recalibrate_batch_norms(model, data, arguments.refreshed_scores, arguments.batch_size,\n"
    "                                REFRESH_STREAM + 100 * arguments.seed + inputs.event, device)\n", ""),)


#: What makes ``refreshed`` find a copy that stays in memory, and a random stream that moves.
CARELESS = (("    del model\n    gc.collect()\n", "    del model\n    torch.rand(1)\n"),)


def check_refreshed_nothing(_old_harness: Path) -> None:
    """Without the refresh, the copy gives the step's own scores, spectra and loss to the last bit."""
    SHORT.apply()
    left = Leftovers()
    with tempfile.TemporaryDirectory() as folder, mock.patch.object(small, "module", left.module):
        result = small.grown_run(edited(Path(folder), NO_REFRESH + CARELESS), SHORT,
                                 [*REFRESHED, "--stop-after-epoch", "3"])
    check("caught: a scored copy that stays in memory", max(left.alive) > 0, f"modules alive: {left.alive}")
    check("caught: a global random stream that moves", left.same_stream == [False, False])
    problems = [result.error] if result.error else []
    for number, event in enumerate(result.record["growth"], 1):
        found = event["refreshed"]
        problems += summary(f"step {number}", differences(
            without(found, "batches", "loss_before_eval", *VOLATILE), event["equal_cost"]))
        if found["loss_before_eval"] != event["loss_before_eval"]:
            problems.append(f"step {number}: the loss")
    report("scores of a copy that is not refreshed are the step's own", problems)
    check("there were two steps", len(result.record["growth"]) == 2)


# ---------------------------------------------------------------------------
# Copies
# ---------------------------------------------------------------------------


def indexed(folder: Path, record: dict[str, Any], index: int) -> dict[str, Any]:
    """The record of the only run in a folder, written again under a follow-up index."""
    record = record | {"config": record["config"] | {"followup_index": index}}
    (path,) = folder.glob("*.json")
    path.write_text(json.dumps(record))
    return record


def copy_of(source: Mapping[str, Any], folder: Path, more: Sequence[str] = (), path: Path = HARNESS) -> Watched:
    """A run of the copies' options, spelled out, whose source is in a folder."""
    options = source["config"]
    return watched(path, [
        *SMALL, *ADAM, "--seed", str(options["seed"]), "--widths-from-index", str(options["followup_index"]),
        "--widths-source-dir", str(folder), "--openings-from-source", "--open-start", "default", "--start-widths",
        options["start_widths"], "--target-widths", options["target_widths"], "--restart-dates", "1,20", *more])


def trained(problems: Sequence[str]) -> list[str]:
    """The problems but for what small runs on noise need not do."""
    return [problem for problem in problems if UNTRAINED not in problem]


def fixed_run(schedule: Schedule) -> Watched:
    """The fixed-width run that stands for E's."""
    return watched(HARNESS, [*SMALL, *ADAM, "--seed", "0", "--hidden-widths", schedule.target])


def channel_weights(weights: Mapping[str, torch.Tensor], block: int) -> torch.Tensor:
    """Everything that belongs to each hidden channel of a block, one row per channel."""
    # The blocks are listed stage by stage, first blocks first.
    name = f"stages.{block % 4}.{block // 4}."
    return torch.cat([weights[name + "first_layer.layer.weight"].flatten(1),
                      weights[name + "first_layer.post_layer_function.0.weight"][:, None],
                      weights[name + "first_layer.post_layer_function.0.bias"][:, None],
                      weights[name + "second_layer.layer.weight"].transpose(0, 1).flatten(1)], 1)


def gate_problems(result: Watched) -> list[str]:
    """Channels that trained before their opening, or did not after it, from the weights at the end of every epoch."""
    problems = []
    for event in result.record["growth"]:
        channels, block = slice(*event["channel_range"]), event["layer_index"]
        history = [channel_weights(weights, block)[channels] for weights in result.epochs]
        closed, opened = history[:event["epoch"]], history[max(event["epoch"] - 1, 0):]
        if any(not torch.equal(weights, closed[0]) for weights in closed):
            problems.append(f"event {event['event']}: closed channels trained")
        if any(bool((one == other).all(1).any()) for one, other in itertools.pairwise(opened)):
            problems.append(f"event {event['event']}: open channels did not train")
    return problems


def check_copies(_old_harness: Path) -> None:
    """A growing run with refreshed scores, its copy and its final widths are healthy, and the analysis reads them."""
    MIDDLE.apply()
    fixed = fixed_run(MIDDLE)
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        result = small.grown_run(HARNESS, MIDDLE, [*REFRESHED, *NEW_SEED], folder=folder)
        grown = indexed(folder, result.record, FIRST)
        copied = copy_of(grown, folder)
        final = watched(HARNESS, [*SMALL, *ADAM, "--seed", str(SEED), "--widths-from-index", str(FIRST),
                                  "--widths-source-dir", str(folder)])
        report("the three runs finish", [run.error for run in (fixed, result, copied, final) if run.error])
        # What a finished run of seed 0 would have: these options but for the seed and the logged scores, other images.
        known = grown | {"config": without(grown["config"], "refreshed_scores") | {"seed": 0}, "initial_test": {},
                         "data_order": grown["data_order"][::-1]}
        with mock.patch.object(health, "REFRESH_BATCHES", REFRESH_BATCHES):
            report("the growing run is healthy", trained(health.grown_problems(grown, known)))
        report("its copy is healthy", trained(health.copied_problems(copied.record, fixed.record, grown)))
        report("its final widths are healthy", trained(health.fixed_problems(final.record, fixed.record, grown)))
        later = [event for event in copied.record["growth"] if event["epoch"]]
        check("the copy opens several channels after one epoch",
              [event["epoch"] for event in later] == [event["epoch"] for event in grown["growth"]] == [3, 3, 4, 4])
        report("its channels train from their opening on, and not before", gate_problems(copied))
        check("it is not the growing network", not same_tensors(copied.epochs[-1], final.epochs[-1])
              and copied.record["final_test"] != grown["final_test"])
        start = copy_of(grown, folder, ["--stop-after-epoch", "5"])
        check("a copy that stops earlier has the same epochs",
              not start.error and all(map(same_tensors, start.epochs, copied.epochs[:5])))
        check_refusals(folder, grown)
    analysis_problems(grown, copied.record, final.record)


def check_refusals(folder: Path, grown: dict[str, Any]) -> None:
    """A copy refuses a source whose start or growth steps are not what it copies."""
    (path,) = folder.glob("*.json")
    changes = {
        "another start": {"config": grown["config"] | {"start_widths": "1" + ",2" * 7}},
        "another target": {"config": grown["config"] | {"target_widths": "9" + ",9" * 7}},
        "a missing step": {"growth": grown["growth"][:-1]},
        "steps out of order": {"growth": grown["growth"][::-1]},
        "a rejected step": {"growth": [grown["growth"][0] | {"rejected": True}, *grown["growth"][1:]]},
        "an unfinished run": {"status": "running"}, "another seed": {"config": grown["config"] | {"seed": 5}},
    }
    accepted = []
    for name, change in changes.items():
        path.write_text(json.dumps(grown | change))
        options = {"config": grown["config"]}
        if "ValueError" not in copy_of(options, folder).error:
            accepted.append(name)
    path.write_text(json.dumps(grown))
    report("a copy refuses a source that does not fit", accepted)


def analysis_problems(grown: dict[str, Any], copied: dict[str, Any], final: dict[str, Any]) -> None:
    """The analysis reads the harness's records. These runs are too short for its accuracies at given epochs."""
    runs = {arm: dict.fromkeys(analysis.SEEDS, record)
            for arm, record in (("TG2", grown), ("Q", copied), ("P2", final))}
    kept = {name: read for name, read in analysis.readouts().items() if not name.startswith("test accuracy at epoch")}
    with mock.patch.object(analysis, "readouts", lambda: kept):
        result = analysis.analyse(runs)
    text, scores = analysis.report(result), result["scores"]
    events = grown["growth"]
    drops = [event["loss_before_train"] - event["loss_installed_train"] for event in events]
    refreshed = [event["refreshed"]["score"][event["layer_index"]] for event in events]
    found, places = scores["followed"]["refreshed"]["all steps"]["correlation"], scores["by place"]
    check("the analysis reads the records", result["widths"][0] == grown["final_widths"] and "row " in text
          and [places[name]["steps"] for name in places] == [40, 20, 20]
          and abs(found - statistics.correlation(refreshed, drops)) < 1e-9)


# ---------------------------------------------------------------------------
# The GPU check
# ---------------------------------------------------------------------------


def widened_run(path: Path, more: Sequence[str] = ()) -> Watched:
    """A small run of BW's kind."""
    return watched(path, [*SMALL, *small.OLD_KINDS["channels that open"], *more])


def check_trial(old_harness: Path) -> None:
    """Nine epochs of TG with refreshed scores and of BW repeat the old harness's; a copy of nine epochs is healthy."""
    SHORT.apply()
    with tempfile.TemporaryDirectory() as temporary, mock.patch.object(health, "REFRESH_BATCHES", REFRESH_BATCHES):
        folder = Path(temporary)
        original = small.grown_run(old_harness, SHORT, folder=folder)
        repeat = small.grown_run(HARNESS, SHORT, [*REFRESHED, *STOPPED])
        source = indexed(folder, original.record, GROWN)
        report("the runs finish", [run.error for run in (original, repeat) if run.error])
        report("nine epochs of TG with refreshed scores repeat it", health.repeat_problems(repeat.record, source))
        widened, again = widened_run(old_harness), widened_run(HARNESS, [*STOPPED, "--replicate-tag", "2"])
        report("nine epochs of BW repeat it", health.repeat_problems(again.record, widened.record))
        named = ["--widths-source-dir", str(folder)]
        again = widened_run(HARNESS, [*STOPPED, "--replicate-tag", "2", *named])
        report("so do they if the job names the folder that only the copy reads",
               health.repeat_problems(again.record, widened.record))
        copied, fixed = copy_of(source, folder, STOPPED), fixed_run(SHORT)
        report("a copy of nine epochs is healthy",
               trained(health.copied_problems(copied.record, fixed.record, source)))
        check("it stopped after nine epochs", len(copied.epochs) == 9 and copied.record["status"] == "stopped")


# ---------------------------------------------------------------------------
# Faults
# ---------------------------------------------------------------------------

EVENTS = "              *((event[\"layer_index\"], event[\"added_neurons\"], event[\"epoch\"]) for event in " \
         "source[\"growth\"])]\n    widths ="
THIN = "        own[key][tuple(slice(size) for size in parameter.shape)] = parameter\n"
EACH = "                for block, number in openings[epoch + 1]:\n"
NEXT = "                    before = after\n"
RENEWED = NEXT + "                optimizer = make_optimizer(model, arguments, learning_rate)\n"
OPEN = "    gate[:, first:last] = 1.0\n"
#: Faults of the copies, each run with the options of a copy.
COPY_FAULTS = {
    "openings one epoch late": Fault(((EVENTS, EVENTS.replace("event[\"epoch\"])", "event[\"epoch\"] + 1)")),),
                                     "dates, blocks or amounts of the openings"),
    "openings of the next block": Fault(
        ((EVENTS, EVENTS.replace("event[\"layer_index\"]", "(event[\"layer_index\"] + 1) % 8")),
         ("    if (widths != source[\"final_widths\"] or", "    if (")), "has no"),
    "the copy's own first channels": Fault(((THIN, "        pass\n"),), "another test loss before training"),
    "the first channels drawn at the final widths": Fault(
        (("        thin, changed = build_thin_start(arguments, device)\n    own,",
          "        thin, changed = build_thin_start(arguments, device)\n"
          "        thin = build_model(arguments.model, device, parsed_widths(arguments.start_widths))\n    own,"),),
        "another test loss before training"),
    "only the first opening of a date": Fault(((EACH, EACH.replace("[epoch + 1]", "[epoch + 1][:1]")),),
                                              "dates, blocks or amounts of the openings"),
    "a chain that does not go on": Fault(((NEXT, ""),), "an opening does not start from what came before it"),
    "no fresh optimizer after the openings": Fault(((RENEWED, NEXT),), "Adam's steps at the end of"),
    "channels that stay closed": Fault(((OPEN, "    gate[:, first:last] = float(epoch == 0)\n"),),
                                       "the channels that are open at the end"),
    "one channel too many": Fault(((OPEN, OPEN.replace("last]", "last + 1]")),), "has no"),
    "openings at zero": Fault((("    if start == \"zero\":\n", "    if epoch > 0:\n"),),
                              "channels that open with other outgoing weights than default"),
    "later channels of another size": Fault((("        torch.manual_seed(arguments.seed)\n        thin, changed",
                                              "        for block in model._growable_layers:\n"
                                              "            block.second_layer.weight.mul_(1.5)\n"
                                              "        torch.manual_seed(arguments.seed)\n        thin, changed"),),
                                            "channels that open with other outgoing weights than default"),
    "other training images": Fault((("        generator.manual_seed(arguments.seed)\n",
                                     "        generator.manual_seed(arguments.seed + 1)\n"),),
                                   "data order: not that of index"),
}
#: Faults of the refreshed scores, each run for nine epochs and compared with a run that does not log them.
REFRESH_FAULTS = {
    "no refresh": Fault(NO_REFRESH, "refreshed scores that are the step's own"),
    "the refresh of the network itself": Fault((("        model = copy_network(network).model\n        recalibrate",
                                                "        model = network.model\n        recalibrate"),),
                                               "repeat: "),
    "scores of other numbers of channels": Fault(
        (("            found = equal_cost_choice(model, arguments.select_by, inputs.amounts)\n    peak",
          "            found = equal_cost_choice(model, arguments.select_by, (1,) * 8)\n    peak"),),
        "refreshed scores of other channels"),
    "fewer batches": Fault((("return found | {\"batches\": arguments.refreshed_scores,",
                             "return found | {\"batches\": arguments.refreshed_scores - 1,"),),
                           "refreshed scores of other channels, or after another refresh"),
}


def check_copy_faults(_old_harness: Path) -> None:
    """Every faulty copy of the harness makes a copy that is not healthy, for the reason its fault causes."""
    SHORT.apply()
    fixed = fixed_run(SHORT)
    with tempfile.TemporaryDirectory() as temporary, tempfile.TemporaryDirectory() as other:
        folder = Path(temporary)
        grown = indexed(folder, small.grown_run(HARNESS, SHORT, folder=folder).record, GROWN)
        report("without a fault, the copy is healthy",
               trained(health.copied_problems(copy_of(grown, folder).record, fixed.record, grown)))
        for name, fault in COPY_FAULTS.items():
            result = copy_of(grown, folder, path=edited(Path(other), fault.edits))
            problems = [result.error] if result.error else trained(
                health.copied_problems(result.record, fixed.record, grown))
            caught(name, fault, problems)


def caught(name: str, fault: Fault, problems: Sequence[str]) -> None:
    """Check that a fault is among the problems, for the reason it causes."""
    found = [problem for problem in problems if fault.caught_by in problem]
    check(f"caught: {name}", bool(found), (found or list(problems) or ["nothing found"])[0])


def check_refresh_fault(name: str, _old_harness: Path) -> None:
    """A fault of the refreshed scores is caught by the repeat of a run without them. ``trial`` shows the harness's."""
    SHORT.apply()
    plain, fault = small.grown_run(HARNESS, SHORT, STOPPED), REFRESH_FAULTS[name]
    with tempfile.TemporaryDirectory() as folder, mock.patch.object(health, "REFRESH_BATCHES", REFRESH_BATCHES):
        result = small.grown_run(edited(Path(folder), fault.edits), SHORT, [*REFRESHED, *STOPPED])
        caught(name, fault, [result.error] if result.error else health.repeat_problems(result.record, plain.record))


KINDS = tuple(small.OLD_KINDS)
PARTS: dict[str, Callable[[Path], None]] = {
    "arguments": check_arguments, "old-choice": partial(check_old_kinds, KINDS[:1]),
    "old-forced": partial(check_old_kinds, KINDS[1:2]),
    "old-fixed": partial(check_old_kinds, KINDS[2:]), "old-tiny": check_old_grown, "start": check_start,
    "refreshed": check_refreshed, "refreshed-nothing": check_refreshed_nothing, "copies": check_copies,
    "trial": check_trial, "faults-copies": check_copy_faults,
    **{f"fault-refresh-{number}": partial(check_refresh_fault, name) for number, name in enumerate(REFRESH_FAULTS, 1)},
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
    parser.add_argument("--old-harness", type=Path, required=True, help="cifar_growth.py of commit 3485add5")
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
