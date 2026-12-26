"""CPU checks of the branching runs (``--branch-event`` and its options): the comparisons.

Usage::

    PYTHONPATH=src python experiments/bn_growth/checks/branch_compare.py <runs dir>
    PYTHONPATH=src python experiments/bn_growth/checks/branch_compare.py --unit-part NAME --old-harness <file>

The first form reads the outputs of ``branch_runs.py`` (one folder per check
run) and prints PASS or FAIL per check, then the count. The second one runs a
part of ``UNIT_PARTS`` in-process: the harness's own ``main`` on synthetic
images and a ResNet-18 of which only the first blocks grow. ``<file>`` is
``cifar_growth.py`` of commit c77df2d1. Exit code 0 only if every check passes.
``branch_runs.py`` runs the unit parts too: they are too long for a laptop,
except ``arguments``, which only parses command lines.

The ``faults-*`` parts run copies of the harness with one fault each
(``FAULTS``). A check that no fault can fail would prove nothing, so each must
be caught, and for the reason that the fault causes.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import math
import re
import sys
import tempfile
import traceback
import types
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import branch_analysis as analysis  # noqa: E402
import branch_health as health  # noqa: E402
import branch_runs  # noqa: E402
import sign_compare as shared  # noqa: E402


HARNESS = shared.HARNESS
check, load, module = shared.check, shared.load, shared.module
#: Blocks that may grow in the unit parts: the last ones take most of an event's time on a CPU.
GROWABLE = 5
UNIT = [
    "--device", "cpu", "--growth-every", "1", "--batch-size", "32", "--limit-train-batches", "12",
    "--limit-test-batches", "2", "--stats-batches", "2", "--scoring-batches", "2", "--scoring-batch-size", "64",
    "--max-added-neurons", "4", "--eval-batch-size", "100", *branch_runs.FINE,
    "--ablation-recalibration-batches", "2", "--zero-width-bn-fix", *branch_runs.ADAM, "--pair-records",
]
CAP = ["--selection-cap", "2"]
#: The unbranched runs grow once more after the branch's arms end, which the choice of a block is compared with.
#: More images per event, because the pair and half installs must be accepted too.
UNIT_FIRST = [*UNIT, *CAP, "--epochs", "2", "--last-growth-epoch", "2",
              "--stats-batches", "8", "--scoring-batches", "4"]
#: The unbranched runs that the arms of a first growth repeat.
FIRST_VARIANTS = {**branch_runs.INSTALLS, "keep": ["--keep-optimizer-state"]}
#: A forced layer excludes a selection cap, so the capped regrowth is that of a network with one growable block.
UNIT_REGROWTH = [*UNIT, "--epochs", "3", "--last-growth-epoch", "3", "--force-layers", "0,0"]
UNIT_CAPPED = [*UNIT, *CAP, "--epochs", "3", "--last-growth-epoch", "3"]
BRANCH_FIRST = [*UNIT_FIRST, "--branch-event", "0", "--branch-set", "first"]
BRANCH_REGROWTH = [*UNIT_REGROWTH, "--branch-event", "1"]
BRANCH_CAPPED = [*UNIT_CAPPED, "--branch-event", "1", "--branch-set", "placement", "--branch-skip", "empty-R"]
#: Its event 1 opens an empty block.
BRANCH_UNFIT = [*UNIT, "--epochs", "3", "--last-growth-epoch", "3", "--force-layers", "0,1",
                "--branch-event", "1", "--branch-set", "regrowth"]
DATA_SEEDS = range(5)


class Captured(Exception):
    """Raised to leave a growth event once what the check needs is there."""


# ---------------------------------------------------------------------------
# Running the harness in-process
# ---------------------------------------------------------------------------


def synthetic_images(seed: int) -> dict[str, Any]:
    """Images made of a smooth pattern per class and noise, in the layout of ``load_cifar10``."""
    import torch

    generator = torch.Generator().manual_seed(seed)
    patterns = torch.nn.functional.interpolate(
        torch.randn(10, 3, 4, 4, generator=generator), size=32, mode="bilinear", align_corners=False
    )

    def images(number: int) -> tuple[Any, Any]:
        labels = torch.randint(0, 10, (number,), generator=generator)
        return 0.5 * patterns[labels] + torch.randn(number, 3, 32, 32, generator=generator), labels

    (train_x, train_y), (test_x, test_y) = images(800), images(300)
    return {"train_x": train_x, "train_y": train_y, "test_x": test_x, "test_y": test_y}


def prepared(path: Path, name: str, data_seed: int, growable: int = GROWABLE) -> Any:
    """A harness module that reads synthetic images and builds a network of which ``growable`` blocks grow."""
    harness = module(path, name)
    build_model = harness.build_model

    def smaller_model(model_name: str, *options: Any) -> Any:
        model = build_model(model_name, *options)
        model._growable_layers = model._growable_layers[:growable]
        return model

    harness.build_model = smaller_model
    harness.find_cifar10 = lambda _root, _download: Path(".")
    harness.load_cifar10 = lambda _directory, _device: synthetic_images(data_seed)
    return harness


def run(harness: Any, options: list[str]) -> tuple[dict[str, Any], str]:
    """Run ``main`` on some options.

    Returns
    -------
    tuple[dict[str, Any], str]
        the record it wrote, and the error that ended it (empty if none did)

    Raises
    ------
    ValueError
        if the harness refuses the options
    """
    message = refusal(harness, options)
    if message:
        raise ValueError(message)
    error = ""
    with tempfile.TemporaryDirectory() as folder:
        try:
            harness.main([*options, "--output-dir", folder])
        except Exception as raised:  # the caller decides what a failure means
            error = f"{type(raised).__name__}: {raised}"
        (path,) = Path(folder).glob("*.json")
        return json.loads(path.read_text()), error


def unbranched(options: list[str], events: int, growable: int = GROWABLE,
               variants: Mapping[str, list[str]] = types.MappingProxyType({"single": []}),
               ) -> tuple[int, dict[str, dict[str, Any]]]:
    """Unbranched runs on the first synthetic data set on which their first ``events`` events install something.

    ``variants`` holds the options that each run adds to ``options``, by name.

    Returns
    -------
    tuple[int, dict[str, dict[str, Any]]]
        seed of the data set, and the runs' records by name

    Raises
    ------
    RuntimeError
        if there is no such data set in ``DATA_SEEDS``, or a run fails
    """
    for data_seed in DATA_SEEDS:
        records: dict[str, dict[str, Any]] = {}
        for name, added in variants.items():
            record, error = run(prepared(HARNESS, "unbranched", data_seed, growable), [*options, *added])
            if error:
                raise RuntimeError(f"the unbranched {name} run failed: {error}")
            if any(event["rejected"] for event in record["growth"][:events]):
                print(f"data set {data_seed}: an event of the {name} run installed nothing", flush=True)
                break
            records[name] = record
        else:
            return data_seed, records
    raise RuntimeError("no data set on which every event installs something")


def report(name: str, problems: list[str]) -> None:
    """One check that passes if there is no problem."""
    check(name, not problems, "; ".join(problems[:4]))


# ---------------------------------------------------------------------------
# Unit parts
# ---------------------------------------------------------------------------


def refusal(harness: Any, options: list[str]) -> str:
    """The message with which the harness refuses some options, empty if it accepts them."""
    errors = io.StringIO()
    try:
        with contextlib.redirect_stderr(errors):
            harness.parse_arguments(options)
    except SystemExit:
        return errors.getvalue().strip().splitlines()[-1]
    return ""


def index_problems(harness: Any, old: Any) -> list[str]:
    """Follow-up indices of c77df2d1 whose options or run name changed."""
    before, after = old.followup_configurations(), harness.followup_configurations()
    added = dict.fromkeys(("branch_event", "branch_set", "replicate_tag", "hidden_widths", "growth_amounts",
                           "control_image_order", "open_layers", "open_amounts", "open_dates", "open_start",
                           "open_epochs", "restart_dates"))
    added["start_from_growing"] = False
    problems = [] if len(before) == 375 else [f"{len(before)} old indices"]
    for index, configuration in enumerate(before):
        options = ["--followup-index", str(index)]
        if after[index] != configuration | added:
            problems.append(f"options of {index}")
        if old.run_name(old.parse_arguments(options)) != harness.run_name(harness.parse_arguments(options)):
            problems.append(f"name of {index}")
    return problems


def unit_arguments(old_harness: Path | None) -> None:
    """Follow-up indices, run names, sets of arms and refused options. Parses only."""
    harness = module(HARNESS, "harness_arguments")
    # Later stages follow, which ``width_compare.py`` and the scripts of the stages after it check.
    configurations = harness.followup_configurations()[:498]
    report("U indices 0-374 are those of c77df2d1",
           ["no old harness"] if old_harness is None else index_problems(harness, module(old_harness, "harness_old")))
    planned = {
        **{375 + seed: (0, "first", seed, None) for seed in range(20)},
        **{395 + seed: (1, "regrowth", seed, None) for seed in range(20)},
        **{415 + seed: (10, "placement", seed, None) for seed in range(20)},
        **{435 + seed: (0, "first", 20 + seed, None) for seed in range(20)},
        455: (0, "first", 1, 1), 456: (1, "regrowth", 1, 1), 457: (10, "placement", 1, 1),
        **{458 + seed: (1, "regrowth", 20 + seed, None) for seed in range(20)},
        **{478 + seed: (10, "placement", 20 + seed, None) for seed in range(20)},
    }
    keys = ("branch_event", "branch_set", "seed", "replicate_tag")
    found = {index: tuple(configurations[index][key] for key in keys) for index in range(375, len(configurations))}
    check("U indices 375-497 are the plan's", found == planned, f"{len(configurations)} indices")
    singles = {configuration["seed"]: configuration for configuration in configurations[315:335]}
    different = [index for index in range(375, 435)
                 if configurations[index] | {"branch_event": None, "branch_set": None}
                 != singles[configurations[index]["seed"]]]
    check("U indices 375-434 differ from stage PB's by the branch alone", not different, f"{different[:5]}")
    lists = {name: options for name, (kind, options) in branch_runs.RUNS.items() if kind == "new"}
    lists |= {"UNIT_FIRST": UNIT_FIRST, "UNIT_REGROWTH": UNIT_REGROWTH, "UNIT_CAPPED": UNIT_CAPPED,
              "BRANCH_FIRST": BRANCH_FIRST, "BRANCH_CAPPED": BRANCH_CAPPED, "BRANCH_UNFIT": BRANCH_UNFIT,
              **{f"BRANCH_REGROWTH {arms}": [*BRANCH_REGROWTH, "--branch-set", arms]
                 for arms in ("regrowth", "placement")}}
    messages = {name: refusal(harness, options) for name, options in lists.items()}
    report("U the harness accepts the options of every check",
           [f"{name}: {message}" for name, message in messages.items() if message])
    names = [harness.run_name(harness.parse_arguments(["--followup-index", str(index)]))
             for index in range(len(configurations))]
    check("U the new run names are new", len(set(names[375:])) == 123 and not set(names[375:]) & set(names[:375]))

    accepted = ["--optimizer", "adam", "--pair-records", "--branch-event", "0", "--branch-set", "first"]
    message = refusal(harness, accepted)
    check("U a branch is accepted", not message, message)
    refused = {
        "excludes": [["--pair-install"], ["--keep-optimizer-state"], ["--line-search-all"], ["--sign-rule", "svd"],
                     ["--line-search-all", "--held-out-search"], ["--protect-regrowth-fanout", "0.5"],
                     ["--line-search-all", "--select-by", "drop-train"],
                     ["--force-from-run", "x"], ["--stop-after-epoch", "3"]],
        "needs --optimizer adam": [["--optimizer", "sgd"]],
        "need --scoring eval": [["--scoring", "train"]],
        "no such growth event": [["--branch-event", "20"], ["--branch-event", "-1"]],
        "past the last epoch": [["--epochs", "41", "--branch-event", "19"]],
        "is not optional": [["--branch-skip", "none-K"]],
        "below --selection-cap": [["--selection-cap", "17"]],
        "must be at least 1": [["--replicate-tag", "0"]],
    }
    wrong = [f"{' '.join(options)}: {refusal(harness, [*accepted, *options]) or 'accepted'}"
             for text, lists in refused.items() for options in lists
             if text not in refusal(harness, [*accepted, *options])]
    wrong += [f"{' '.join(options)}: accepted"
              for options in (["--branch-event", "0"], ["--branch-set", "first"], ["--branch-canary"],
                              ["--branch-skip", "empty-R"])
              if not refusal(harness, options)]
    report("U wrong combinations are refused", wrong)

    problems = []
    for arms in harness.BRANCH_ARMS:
        for skipped in ("", "placement-probe", "empty-R,none-frozen", ",".join(harness.BRANCH_OPTIONAL)):
            for canary in ([], ["--branch-canary"]):
                parsed = harness.parse_arguments([
                    *accepted, "--branch-event", "0" if arms == "first" else "1", "--branch-set", arms,
                    "--branch-skip", skipped, *canary,
                ])
                names = list(harness.branch_arms(parsed))
                if sorted(names) != health.expected_arms(vars(parsed)) or names[-1] != health.CORE_ARMS[arms][-1]:
                    problems.append(f"{arms} without {skipped or 'nothing'}")
    report("U the harness and the health check agree on the arms", problems)


def tensors_of(network: Any) -> list[tuple[str, Any]]:
    """Names and values of a network's parameters and buffers."""
    return [*network.model.named_parameters(), *network.model.named_buffers()]


def different_tensors(ours: Any, theirs: Any) -> list[str]:
    """Names of the tensors in which two networks differ."""
    import torch

    first, second = tensors_of(ours), tensors_of(theirs)
    if [name for name, _ in first] != [name for name, _ in second]:
        return ["the names"]
    return [name for (name, one), (_, other) in zip(first, second) if not torch.equal(one, other)]


def partly_grown(harness: Any, point: Any, delta: bool) -> Any:
    """The snapshot after gromo's own ``apply_change`` of the update alone (``delta``) or of the new neurons alone."""
    network = harness.copy_network(point.snapshot)

    def apply_change(extension_size: int | None = None) -> None:
        network.model.currently_updated_layer.apply_change(
            extension_size=extension_size, apply_delta=delta, apply_extension=not delta
        )
        if delta:
            # The rest of the event is about the new channels, but for this line.
            network.model.currently_updated_layer.delete_update()
            raise Captured

    network.model.apply_change = apply_change
    with contextlib.suppress(Captured), harness.preserved_random_state(point.device):
        harness.grow_network(network, point.arguments, point.data, point.inputs)
    return network


def modules_used(network: Any, others: dict[int, str]) -> list[str]:
    """Which of ``others`` (names by module id) a network can reach.

    Follows attributes, containers, bound methods and what functions captured,
    but does not go inside a module of ``others``.
    """
    import torch

    seen, found, waiting = {}, set(), [network.model, network.tracked_channels]
    while waiting:
        value = waiting.pop()
        if id(value) in seen or isinstance(value, (torch.Tensor, type, types.ModuleType)):
            continue
        # Kept alive, so that no other object gets its id.
        seen[id(value)] = value
        if id(value) in others:
            found.add(others[id(value)])
        elif isinstance(value, types.MethodType):
            waiting += [value.__self__, value.__func__]
        elif isinstance(value, types.FunctionType):
            waiting += [cell.cell_contents for cell in value.__closure__ or ()]
        elif isinstance(value, partial):
            waiting += [value.func, value.args, value.keywords]
        elif isinstance(value, Mapping):
            waiting += value.values()
        elif isinstance(value, (list, tuple, set, frozenset)):
            waiting += value
        elif hasattr(value, "__dict__"):
            waiting.append(vars(value))
    return sorted(found)


def unit_splices(harness: Any, point: Any, original: Any) -> None:
    """Where the arms start: against gromo's partial changes, and sharing nothing with the branch point."""
    import torch

    arms = {action: harness.arm_network(point, harness.BranchArm("single", "keep", action))
            for action in ("full", "dw", "neurons", "none")}
    expected = {"full": point.installed["single"], "none": point.snapshot,
                "dw": partly_grown(harness, point, delta=True), "neurons": partly_grown(harness, point, delta=False)}
    for action, network in arms.items():
        wrong = different_tensors(network, expected[action])
        check(f"U the {action} arm starts as gromo's own partial change", not wrong, f"{wrong[:3]}")
    check("U the snapshot is the original network", not different_tensors(point.snapshot, original))
    changed = {action for action, network in arms.items() if different_tensors(network, point.snapshot)}
    check("U every action but none changes the network", changed == {"full", "dw", "neurons"}, str(sorted(changed)))

    def addresses(network: Any) -> set[int]:
        return {tensor.untyped_storage().data_ptr() for _name, tensor in tensors_of(network) if tensor.numel()}

    owners = {"original": original, "snapshot": point.snapshot, **point.installed}
    problems = [f"{action} shares tensors with {name}" for action, network in arms.items()
                for name, owner in owners.items() if addresses(network) & addresses(owner)]
    problems += [f"{action} tracks channels of another network" for action, network in arms.items()
                 for _event, layer, _start, _end in network.tracked_channels
                 if not any(layer is candidate for candidate in network.model.modules())]
    modules = {id(part): name for name, owner in owners.items() for part in owner.model.modules()}
    problems += [f"{action} uses modules of {', '.join(used)}" for action, network in arms.items()
                 if (used := modules_used(network, modules))]
    report("U the arms share nothing with the branch point", problems)
    leaking = copy.deepcopy(point.snapshot.model)
    check("U a plain deepcopy would share modules, and that is found",
          modules_used(harness.Network(leaking, [], {}), modules) == ["snapshot"])

    moved = arms["none"]
    with torch.no_grad():
        weight = harness.existing_layer(point, moved).weight
        weight[:, : point.width] += (0.3 * point.direction.delta).to(weight.dtype)
    meter = harness.ArmMeter(point, "none-R", harness.BranchArm("single", "reset", "none"), moved)
    update = meter.measure(0)["update"]
    check("U the share of a known change", abs(update["share"] - 0.3) < 1e-4 and abs(update["size"] - 0.3) < 1e-4
          and update["cosine"] > 1 - 1e-6, f"share {update['share']:.6f}, size {update['size']:.6f}")


def continued(harness: Any, captured: dict[str, Any], data: dict[str, Any], record: dict[str, Any],
              edit: Callable[[Any], None] | None = None) -> tuple[list[float], dict[str, str]]:
    """Train a copy of the original network and optimizer to the next event, with a loop written out here.

    ``edit`` may change the network in place first.

    Returns
    -------
    tuple[list[float], dict[str, str]]
        every step's loss, and the digests of the final network
    """
    import torch

    model, optimizer = copy.deepcopy(captured["state"])
    if edit is not None:
        edit(model)
    config, first, losses = record["config"], record["branch"]["epoch"], []
    generator = torch.Generator()
    generator.set_state(captured["generator"])
    for epoch in range(first, first + config["growth_every"]):
        for group in optimizer.param_groups:
            group["lr"] = config["adam_lr"] * 0.5 * (1.0 + math.cos(math.pi * epoch / config["epochs"]))
        model.train()
        batches = harness.training_batches(data, config["batch_size"], generator, config["limit_train_batches"])
        for images, labels in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    return losses, harness.network_digests(harness.Network(model, [], {}))


def unit_regrowth(_old_harness: Path | None) -> None:
    """A branch at a regrowth: repeats the unbranched run, continues the optimizer, and starts where it should."""
    import torch

    data_seed, references = unbranched(UNIT_REGROWTH, events=2)
    reference = references["single"]
    harness = prepared(HARNESS, "harness_regrowth", data_seed)
    captured: dict[str, Any] = {}
    run_branches, run_arm = harness.run_branches, harness.run_arm

    def keep_state(original: Any, optimizer: Any, arguments: Any, data: Any, inputs: Any, images: Any,
                   generators: Any, *rest: Any) -> None:
        # Activations left by the last event may not be leaves, and nothing reads them again.
        activations = {id(value): None for part in original.model.modules() for value in vars(part).values()
                       if torch.is_tensor(value) and not value.is_leaf}
        captured.update(original=original, state=copy.deepcopy((original.model, optimizer), activations),
                        generator=generators["training"].get_state().clone())
        run_branches(original, optimizer, arguments, data, inputs, images, generators, *rest)

    def keep_point(point: Any, name: str, arm: Any) -> dict[str, Any]:
        captured["point"] = point
        return run_arm(point, name, arm)

    harness.run_branches, harness.run_arm = keep_state, keep_point
    record, error = run(harness, [*BRANCH_REGROWTH, "--branch-set", "placement"])
    report("U a branch at a regrowth agrees with itself", [error] if error else health.internal_problems(record))
    if error:
        return
    report("U a branch at a regrowth repeats the unbranched run",
           health.reference_problems(record, {"single": reference}))
    check("U the next choice of a block was compared", len(reference["growth"]) == 3
          and "next_selection" in record["branch"]["arms"]["full-R"])
    point = captured["point"]

    def add_update(model: Any) -> None:
        weight = model.get_submodule(point.layer).weight
        installed = harness.existing_layer(point, point.installed["single"]).weight
        weight.data[:, : point.width] = installed.data[:, : point.width]

    for name, edit in (("none-K", None), ("dw-K", add_update)):
        losses, digests = continued(harness, captured, synthetic_images(data_seed), record, edit)
        arm = record["branch"]["arms"][name]
        differing = sum(one != other for one, other in zip(losses, arm["steps"]["loss"], strict=True))
        check(f"U {name} continues the original network and optimizer", not differing and digests == arm["end"],
              f"{differing} of {len(losses)} losses differ")
    for name, network in (("none-K", point.snapshot), ("full-R", point.installed["single"])):
        ours = record["branch"]["arms"][name]["marks"][0]["recalibrated"]["train_probe_eval"]
        theirs = recalibrated_by_hand(harness, point, network)
        check(f"U the recalibrated loss of {name} at its start", abs(ours - theirs) < 1e-9, f"{ours - theirs:.1e}")
    unit_splices(harness, point, captured["original"])


def unit_capped(_old_harness: Path | None) -> None:
    """A regrowth chosen by the capped scores, as in the stage, and an event that is not a regrowth.

    The only growable block is chosen at every event of the first.
    """
    data_seed, references = unbranched(UNIT_CAPPED, events=2, growable=1)
    record, error = run(prepared(HARNESS, "harness_capped", data_seed, growable=1), BRANCH_CAPPED)
    report("U a branch at a capped regrowth", [error] if error else [
        *health.internal_problems(record), *health.reference_problems(record, references)])
    check("U the next choice of a block is by the capped scores", not error
          and "capped_selection" in record["branch"]["arms"]["full-R"]["next_selection"])
    record, error = run(prepared(HARNESS, "harness_unfit", data_seed), BRANCH_UNFIT)
    check("U an event that is not a regrowth ends the run before any arm", not error and record["status"] == "unfit"
          and record["branch"]["installs"]["single"]["layer_index"] == 1 and not record["branch"]["arms"],
          error or f"{record['status']}: {record.get('error')}")


def recalibrated_by_hand(harness: Any, point: Any, network: Any) -> float:
    """Eval loss on the train probe after re-estimating the statistics, with a loop written out here."""
    import torch

    model = harness.copy_network(network).model
    norms = [part for part in model.modules() if isinstance(part, torch.nn.modules.batchnorm._BatchNorm)]
    for norm in norms:
        norm.reset_running_stats()
        norm.momentum = None
    arguments = point.arguments
    generator = torch.Generator().manual_seed(50_000 + arguments.seed)
    batches = harness.training_batches(point.data, arguments.batch_size, generator)
    model.train()
    with torch.no_grad():
        for _number, (images, _labels) in zip(range(arguments.ablation_recalibration_batches), batches):
            model(images)
        model.eval()
        losses = [(torch.nn.functional.cross_entropy(model(images), labels, reduction="sum").item(), len(labels))
                  for images, labels in point.probes["train_probe"]]
    return sum(loss for loss, _number in losses) / sum(number for _loss, number in losses)


def unfinished(record: dict[str, Any]) -> list[str]:
    """How a branch run ended, if not with its last arm: then it has nothing to compare."""
    return [] if record["status"] == "branched" else [f"status {record['status']}: {record.get('error')}"]


def first_problems(record: dict[str, Any], references: dict[str, Any]) -> list[str]:
    """Differences between the arms of a first growth and the unbranched runs, ``keep`` (carried state) included."""
    if unfinished(record):
        return unfinished(record)
    problems = health.internal_problems(record) + health.reference_problems(record, references)
    epoch, arm = record["branch"]["epoch"], record["branch"]["arms"]["single-K"]
    kept = [health.without(entry, "parameters_after_growth")
            for entry in references["keep"]["epochs"][epoch : epoch + len(arm["epochs"])]]
    return problems + health.summary("single-K and --keep-optimizer-state", health.differences(arm["epochs"], kept))


def unit_first(_old_harness: Path | None) -> None:
    """A branch at a first growth: single neurons, pairs and their half control, with every optimizer treatment."""
    data_seed, references = unbranched(UNIT_FIRST, events=1, variants=FIRST_VARIANTS)
    record, error = run(prepared(HARNESS, "harness_first", data_seed), [*BRANCH_FIRST, "--branch-canary"])
    report("U a branch at a first growth", [error] if error else first_problems(record, references))


# ---------------------------------------------------------------------------
# Faulty copies
# ---------------------------------------------------------------------------


class Fault(NamedTuple):
    """A copy of the harness with one fault, and what must catch it."""

    #: Replacements in the source, each of a text that occurs once.
    edits: tuple[tuple[str, str], ...]
    #: Text that the error or one of the problems found must contain.
    caught_by: str
    #: Leave out the harness's own check of what the arms share, so that the health check must find it.
    unguarded: bool = True
    #: Branch at a first growth instead of a regrowth.
    first: bool = False


#: The harness's own check of the shared state, turned off.
SHARED_GUARD = (
    '        if changed:\n            raise RuntimeError(f"arm {name} changed',
    '        if changed and not name:\n            raise RuntimeError(f"arm {name} changed',
)
#: The harness's own check of the training mode, turned off.
MODE_GUARD = (
    '        if not model.training:\n            raise RuntimeError(f"a training step in eval mode',
    '        if model is None:\n            raise RuntimeError(f"a training step in eval mode',
)
#: Every arm draws from the generator of the unbranched run, one after the other.
ONE_GENERATOR = (
    ('        generator_state=generators["training"].get_state(),\n',
     '        generator_state=generators["training"],\n'),
    ("    generator = generator_from(point.generator_state, point.device)\n    meter",
     "    generator = point.generator_state\n    meter"),
    ("digest([point.generator_state])", "digest([point.generator_state.get_state()])"),
)
#: The arms are never put in training mode; the unbranched part still is.
NO_TRAINING_MODE = (
    ("    model.train()\n    for inputs, labels in batches:\n        if not",
     '    if not getattr(model, "is_arm", False):\n        model.train()\n'
     "    for inputs, labels in batches:\n        if not"),
    ("    network = arm_network(point, arm)\n    generator",
     "    network = arm_network(point, arm)\n    network.model.is_arm = True\n    generator"),
)
FAULTS: dict[str, dict[str, Fault]] = {
    "faults-random": {
        "arms on the main generator, stopped by the harness": Fault(
            ONE_GENERATOR, "changed what the arms share: generator_arms, generator_training", unguarded=False),
        "arms on the main generator": Fault(ONE_GENERATOR, "other minibatches"),
        "a reset that carries the optimizer's state": Fault(
            (('    if arm.mode != "keep":\n        return optimizer, None\n', ""),),
            "full-R: epochs after the event"),
    },
    "faults-mode": {
        "arms without model.train(), stopped by the harness": Fault(NO_TRAINING_MODE, "a training step in eval mode"),
        "arms without model.train()": Fault((*NO_TRAINING_MODE, MODE_GUARD), "full-R: epochs after the event"),
        "a probe that leaves eval mode": Fault(
            (("    model.train(was_training)\n    return losses\n", "    return losses\n"),),
            "a training step in eval mode"),
        "a recalibration that keeps its statistics": Fault(
            (("    for buffer, value in saved:\n        buffer.copy_(value)\n    model.train(was_training)\n",
              "    model.train(was_training)\n"),),
            "full-R: epochs after the event"),
        "recalibrated losses measured after the statistics are put back": Fault(
            (("    losses = probe_losses(model, point.probes, dict.fromkeys(point.probes, (\"eval\",)))\n"
              "    for buffer, value in saved:\n        buffer.copy_(value)\n",
              "    for buffer, value in saved:\n        buffer.copy_(value)\n"
              "    losses = probe_losses(model, point.probes, dict.fromkeys(point.probes, (\"eval\",)))\n"),),
            "recalibration changed no loss"),
    },
    "faults-copies": {
        "tracked channels copied apart from the model": Fault(
            (("    copied = Network(*copy.deepcopy(tuple(network), left_out))\n",
              "    copied = Network(*(copy.deepcopy(part, dict(left_out)) for part in network))\n"),),
            "full-R: neuron states"),
        "copied layers that still use the original's modules": Fault(
            (("    rebind_safe_forwards(copied.model)\n", ""),), "The input size of the layer", first=True),
        "a splice also written into the snapshot": Fault(
            (("    existing_layer(point, network).weight[:, : point.width] = columns\n",
              "    existing_layer(point, network).weight[:, : point.width] = columns\n"
              "    existing_layer(point, receiver).weight[:, : point.width] = columns\n"),),
            "shared state"),
        "a splice of the wrong columns": Fault(
            (('    receiver, donor = (point.snapshot, installed) if arm.action == "dw" else',
              '    receiver, donor = (point.snapshot, point.snapshot) if arm.action == "dw" else'),),
            "dw-K: starts with other existing_columns"),
    },
    "faults-state": {
        "arms that step the original optimizer's state": Fault(
            (("                key: value.clone() if torch.is_tensor(value) else value\n"
              "                for key, value in old_state.items()\n",
              "                key: value\n                for key, value in old_state.items()\n"),),
            "shared state"),
        "a probe batch changed in place": Fault(
            (("        point, model = self.point, self.network.model\n",
              "        point, model = self.point, self.network.model\n"
              '        point.probes["train_probe"][0][0].mul_(1.001)\n'),),
            "shared state"),
        "a damped group at the common learning rate": Fault(
            ((' * group.get("lr_scale", 1.0)', ""),), "the columns' first step is not 1/32", first=True),
    },
}


def faulty_copy(fault: Fault) -> str:
    """Source of the harness with the fault.

    Raises
    ------
    ValueError
        if a text to replace does not occur exactly once
    """
    source = HARNESS.read_text()
    for old, new in (*fault.edits, *([SHARED_GUARD] if fault.unguarded else [])):
        if source.count(old) != 1:
            raise ValueError(f"{source.count(old)} occurrences of {old!r}")
        source = source.replace(old, new)
    return source


def unit_faults(part: str, _old_harness: Path | None) -> None:
    """Every faulty copy of a part is caught, for the reason its fault causes."""
    faults, data_seeds, references = FAULTS[part], {}, {}
    for first in sorted({fault.first for fault in faults.values()}):
        data_seeds[first], references[first] = (
            unbranched(UNIT_FIRST, events=1, variants=FIRST_VARIANTS) if first
            else unbranched(UNIT_REGROWTH, events=2)
        )
    skipped = ["--branch-skip", "full-frozen,none-frozen,single-frozen"]
    for number, (name, fault) in enumerate(faults.items()):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / f"faulty_{number}.py"
            path.write_text(faulty_copy(fault))
            harness = prepared(path, f"faulty_{number}", data_seeds[fault.first])
            options = BRANCH_FIRST if fault.first else [*BRANCH_REGROWTH, "--branch-set", "regrowth"]
            record, error = run(harness, [*options, *skipped])
        problems = [error] if error else health.internal_problems(record)
        if not error and not fault.first:
            problems += health.reference_problems(record, references[False])
        caught = [problem for problem in problems if fault.caught_by in problem]
        check(f"U caught: {name}", bool(caught), (caught or problems or ["nothing found"])[0])


UNIT_PARTS: dict[str, Callable[[Path | None], None]] = {
    "arguments": unit_arguments, "first": unit_first, "regrowth": unit_regrowth, "capped": unit_capped,
    **{part: partial(unit_faults, part) for part in FAULTS},
}
assert tuple(UNIT_PARTS) == branch_runs.UNIT_PARTS, "branch_runs.py runs every unit part"


# ---------------------------------------------------------------------------
# Check runs
# ---------------------------------------------------------------------------


def r1() -> None:
    """Without the branching options, the harness writes the same records as c77df2d1."""
    defaults = {"branch_event": None, "branch_set": None, "branch_skip": "", "branch_canary": False,
                "replicate_tag": None, "hidden_widths": None, "growth_amounts": None, "control_image_order": None,
                "open_layers": None, "open_amounts": None, "open_dates": None, "open_start": None,
                "start_from_growing": False, "open_epochs": None, "restart_dates": None}
    for name in branch_runs.UNBRANCHED:
        old, new = load(f"r1_{name}_old"), load(f"r1_{name}_new")
        problems = health.summary("records", health.differences(
            health.without(new, "data_order"), old, "", health.VOLATILE | {"environment", "config"}))
        added = {key: value for key, value in new["config"].items() if key not in old["config"]}
        if added != defaults:
            problems.append(f"options added: {sorted(added)}")
        problems += health.summary("options", health.differences(
            health.without(new["config"], *added), old["config"], "", frozenset({"output_dir"})))
        if not new["growth"] or new["status"] not in ("done", "stopped"):
            problems.append(f"status {new['status']}, {len(new['growth'])} events")
        report(f"R1 {name}: same records as c77df2d1", problems)


#: The analysis's windows and marks, shortened to the 20 steps of the R2 arms.
SHORT = analysis.Schedule({"W1": (1, 2), "W2": (3, 4), "W3": (5, 6), "W4": (7, 10), "W5": (11, 20)}, (5, 7, 10), 10)


def analysis_problems(record: dict[str, Any], expected: tuple[str, ...]) -> list[str]:
    """What the analysis cannot read in a record of the harness: missing or non-finite numbers."""
    if unfinished(record):
        return unfinished(record)
    read = analysis.first_readouts if record["branch"]["set"] == "first" else analysis.regrowth_readouts
    values = read(record, SHORT)
    problems = [f"analysis: no {name}" for name in expected if name not in values]
    return problems + [f"analysis: {name} is {value}" for name, value in values.items() if not math.isfinite(value)]


def r2() -> None:
    """Branches on CIFAR-10 repeat the unbranched runs, with two epochs per arm, and the analysis can read them."""
    references = {name: load(f"r2_first_{name}") for name in ("single", "pair", "half", "keep")}
    record = load("r2_first_branch")
    report("R2 a branch at a first growth", first_problems(record, references))
    report("R2 the analysis reads a first growth", analysis_problems(
        record, ("single-K/none-K W5", "advantage over half, KD32 - K, scoring_train", "rho_out, half - pair",
                 "single gain, train_probe, recalibrated", "frozen gain at step 10, train_probe")))
    reference = load("r2_regrowth_single")
    for arms in ("regrowth", "placement"):
        record = load(f"r2_regrowth_{arms}")
        report(f"R2 a branch at a regrowth, set {arms}", unfinished(record) or [
            *health.internal_problems(record), *health.reference_problems(record, {"single": reference})])
        optional = ("empty-R/full-R W5", "neurons-own-K/none-K W5", "next block differs, dw-K and none-K")
        report(f"R2 the analysis reads a regrowth, set {arms}", analysis_problems(
            record, ("dw-K/none-K W5", "cost fades", "full gain, train_probe, recalibrated",
                     "frozen gain at step 10, train_probe", *(optional if arms == "placement" else ()))))


def r3() -> None:
    """The stage's indices run end to end with --smoke, and replicates repeat their originals.

    A smoke run may reject an install by chance, as it trains and scores on few
    images. That is no failure of the index, but every set of arms must be
    trained by some index, and some replicate must be compared.
    """
    harness = module(HARNESS, "harness_r3")
    records, trained = {}, dict.fromkeys(harness.BRANCH_ARMS, 0)
    for index in branch_runs.SMOKE_INDICES:
        records[index] = record = load(f"r3_index{index}")
        arguments = harness.parse_arguments(["--device", "cpu", "--smoke", "--followup-index", str(index)])
        problems = [] if record["run"] == harness.run_name(arguments) else [f"named {record['run']}"]
        rejected = any(text in (record.get("error") or "") for text in branch_runs.NO_INSTALL)
        if not rejected:
            problems += unfinished(record) or health.internal_problems(record)
            trained[arguments.branch_set] += not problems
        report(f"R3 index {index} {'stopped at a rejected install' if rejected else 'end to end'} ({record['run']})",
               problems)
    check("R3 some index trains every set of arms", all(trained.values()), str(trained))
    compared = 0
    for replicate, original in branch_runs.SMOKE_REPLICATES.items():
        ours, theirs = records[replicate], records[original]
        found = health.replicate_problems(ours, theirs)
        same = (found == ["the replicate ran on the original's node"]
                and (ours["status"], ours.get("error")) == (theirs["status"], theirs.get("error")))
        check(f"R3 replicate {replicate} repeats {original}", same, str(found))
        compared += same and not unfinished(ours)
    check("R3 some replicate trained its arms", compared > 0)


def unit_logs() -> None:
    """The unit parts that ran beside the check runs."""
    for part in branch_runs.UNIT_PARTS:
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
    parser.add_argument("--old-harness", type=Path, default=None, help="cifar_growth.py of commit c77df2d1")
    parsed = parser.parse_args()
    functions: dict[str, Callable[[], None]]
    if parsed.unit_part is not None:
        functions = {parsed.unit_part: partial(UNIT_PARTS[parsed.unit_part], parsed.old_harness)}
    elif parsed.runs_dir is not None:
        shared.OUT = Path(parsed.runs_dir)
        functions = {"unit parts": unit_logs, "r1": r1, "r2": r2, "r3": r3}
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
