"""CPU checks of the fixed-width networks (``--hidden-widths``): the comparisons.

Usage::

    PYTHONPATH=src python experiments/bn_growth/checks/width_compare.py <runs dir>
    PYTHONPATH=src python experiments/bn_growth/checks/width_compare.py --unit-part NAME --old-harness <file>

The first form reads the outputs of ``width_runs.py`` (one folder per check run)
and prints PASS or FAIL per check, then the count. The second one runs a part of
``UNIT_PARTS`` in-process, on synthetic images; ``<file>`` is ``cifar_growth.py``
of commit 59343374. Exit code 0 only if every check passes. The parts are
toy-sized: about a minute each on two threads.

The ``faults-*`` parts run copies of the harness with one fault each (``FAULTS``),
which ``width_health.py`` must catch, and for the reason that the fault causes.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sign_compare as shared  # noqa: E402
import width_analysis as analysis  # noqa: E402
import width_health as health  # noqa: E402
import width_runs  # noqa: E402
from branch_compare import prepared, refusal, report, run  # noqa: E402
from branch_health import VOLATILE, differences, summary, without  # noqa: E402


HARNESS = shared.HARNESS
check, load, module = shared.check, shared.load, shared.module
#: Two growth events, with an epoch without growth before each as in the stage, on few images.
UNIT = [
    "--device", "cpu", "--optimizer", "adam", "--epochs", "6", "--growth-every", "2", "--last-growth-epoch", "4",
    "--batch-size", "16", "--limit-train-batches", "4", "--stats-batches", "2", "--eval-batch-size", "100",
    "--ablation-recalibration-batches", "2", "--zero-width-bn-fix", "--final-ablation",
]
#: How the control grows: on one block, the first, as nothing here depends on where.
GROWN = [*UNIT, "--identity-gain-floor", "1", "--pair-records", "--selection-cap", "2", "--max-added-neurons", "4",
         "--scoring-batches", "2", "--scoring-batch-size", "64", "--amplitudes", "0,0.25,1"]
#: Different in every block, two of them empty, so that no two blocks can be exchanged unnoticed.
UNIT_WIDTHS = (3, 0, 5, 2, 0, 4, 1, 6)
#: The last options matter to a faulty copy that grows all the same.
FIXED = [*UNIT, "--hidden-widths", ",".join(map(str, UNIT_WIDTHS)), "--max-added-neurons", "1",
         "--scoring-batches", "1", "--scoring-batch-size", "16", "--amplitudes", "0,1"]
#: Test images of the unit runs, which they evaluate many times.
TEST_IMAGES = 60
#: Options that the harness has gained since 59343374, all off by default.
NEW_OPTIONS = {"hidden_widths": None, "growth_amounts": None, "control_image_order": None,
               "open_layers": None, "open_amounts": None, "open_dates": None, "open_start": None,
               "start_from_growing": False, "open_epochs": None, "restart_dates": None}
#: Parameters that the controls ended with (indices 315-324), copied from their records.
CONTROL_PARAMETERS = (2124930, 2014274, 2045396, 2066144, 2076518, 1827574, 2041938, 2090350, 1990068, 1986610)


# ---------------------------------------------------------------------------
# Unit parts
# ---------------------------------------------------------------------------


def index_problems(harness: Any, old: Any) -> list[str]:
    """Follow-up indices of 59343374 whose options or run name changed."""
    before, after = old.followup_configurations(), harness.followup_configurations()
    problems = [] if len(before) == 498 else [f"{len(before)} old indices"]
    for index, configuration in enumerate(before):
        options = ["--followup-index", str(index)]
        parsed, parsed_before = harness.parse_arguments(options), old.parse_arguments(options)
        if after[index] != configuration | NEW_OPTIONS:
            problems.append(f"options of {index}")
        if vars(parsed) != vars(parsed_before) | NEW_OPTIONS:
            problems.append(f"parsed options of {index}")
        if harness.run_name(parsed) != old.run_name(parsed_before):
            problems.append(f"name of {index}")
    return problems


def unit_arguments(old_harness: Path | None) -> None:
    """Follow-up indices, run names and refused options. Parses only."""
    harness = module(HARNESS, "harness_arguments")
    report("U indices 0-497 are those of 59343374",
           ["no old harness"] if old_harness is None else index_problems(harness, module(old_harness, "harness_old")))
    # A later stage follows, which ``procedure_compare.py`` checks.
    configurations = harness.followup_configurations()[:519]
    parsed = [harness.parse_arguments(["--followup-index", str(index)]) for index in range(len(configurations))]
    problems = []
    for seed in range(10):
        control, same, spread = parsed[315 + seed], parsed[498 + seed], parsed[508 + seed]
        grown = harness.GROWN_WIDTHS[seed]
        if analysis.parameters(grown) != CONTROL_PARAMETERS[seed]:
            problems.append(f"not the control's parameters in {498 + seed}")
        for index, arguments, widths in ((498 + seed, same, list(grown)), (508 + seed, spread, analysis.spread(grown))):
            if list(harness.fixed_widths(arguments) or ()) != widths:
                problems.append(f"widths of {index}")
            problems += [f"option {name} of {index}" for name in health.TRAINING_OPTIONS
                         if getattr(arguments, name) != getattr(control, name)]
            if arguments.replicate_tag is not None:
                problems.append(f"tag of {index}")
            size = analysis.parameters(widths) / analysis.parameters(grown)
            if abs(size - 1) > health.SPREAD_TOLERANCE:
                problems.append(f"{size:.4f} times the parameters in {index}")
    report("U indices 498-517 are the plan's", problems)
    check("U index 518 is index 315 with a tag", configurations[518] == configurations[315] | {"replicate_tag": 1})
    names = [harness.run_name(arguments) for arguments in parsed]
    check("U the new run names are new", len(set(names[498:])) == 21 and not set(names[498:]) & set(names[:498]))
    smoke = [harness.parse_arguments(["--smoke", "--followup-index", str(index)]) for index in (315, 498, 508)]
    check("U --smoke keeps the widths and the control's schedule", all(
        arguments.hidden_widths == parsed[index].hidden_widths
        and all(getattr(arguments, name) == getattr(smoke[0], name) for name in health.TRAINING_OPTIONS)
        for index, arguments in zip((498, 508), smoke[1:])))

    accepted = ["--hidden-widths", "1,0,2,0,3,0,4,5"]
    message = refusal(harness, accepted)
    check("U fixed widths are accepted", not message, message)
    refused = {
        "8 widths": [["--hidden-widths", text] for text in ("1,2,3", "1,1,1,1,1,1,1,1,1", "0,0,0,0,0,0,0,0",
                                                            "1,1,1,1,1,1,1,-1")],
        "must be integers": [["--hidden-widths", text] for text in ("", "a", "1.5,1,1,1,1,1,1,1")],
        "needs --model resnet18": [["--model", "resnet18post"]],
        "excludes": [["--pair-install"], ["--pair-records"], ["--line-search-all"], ["--sign-rule", "svd"],
                     ["--selection-cap", "4"], ["--keep-optimizer-state"], ["--identity-gain-floor", "1"],
                     ["--protect-regrowth-fanout", "0.5"], ["--force-layers", "0,0"], ["--force-from-run", "x"],
                     ["--optimizer", "adam", "--pair-records", "--branch-event", "0", "--branch-set", "first"]],
    }
    report("U wrong widths and combinations are refused", [
        f"{' '.join(options)}: {refusal(harness, [*accepted, *options]) or 'accepted'}"
        for text, lists in refused.items() for options in lists
        if text not in refusal(harness, [*accepted, *options])])


def measured(model: Any) -> tuple[list[int], int]:
    """Hidden widths, in the order of the growing layers, and multiply-adds of the blocks' convolutions on one image.

    Both come from what the convolutions receive and return, found by their
    place in the network rather than by gromo's list of growing layers.
    """
    import torch

    widths, total = {}, [0]
    hooks = []

    def count(layer: Any, inputs: tuple[Any, ...], output: Any) -> None:
        output = output[0] if isinstance(output, tuple) else output
        total[0] += inputs[0].shape[1] * layer.weight.shape[2] * layer.weight.shape[3] * output[0].numel()

    for name, layer in model.named_modules():
        place = re.search(r"Stage (\d) Block (\d)\((first|second)_layer\)", getattr(layer, "name", None) or "")
        if place is None or not hasattr(layer, "weight"):
            continue
        stage, block, part = int(place[1]), int(place[2]), place[3]
        if part == "first":
            widths[4 * block + stage] = layer.weight.shape[0]
        elif layer.weight.shape[1] != widths[4 * block + stage]:
            raise ValueError(f"{name}: {layer.weight.shape[1]} inputs")
        if layer.weight.numel():
            hooks.append(layer.register_forward_hook(count))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, 32, 32))
    for hook in hooks:
        hook.remove()
    return [widths[index] for index in sorted(widths)], total[0]


def unit_networks(_old_harness: Path | None) -> None:
    """The networks of the stage have the planned widths and sizes, and train wherever they have a width."""
    import torch

    harness = module(HARNESS, "harness_networks")
    cpu = torch.device("cpu")
    problems = []
    for index in range(498, 518):
        widths = harness.fixed_widths(harness.parse_arguments(["--followup-index", str(index)]))
        torch.manual_seed(0)
        model = harness.build_model("resnet18", cpu, widths)
        found, multiply_adds = measured(model)
        if found != list(widths) or [block.hidden_neurons for block in model._growable_layers] != found:
            problems.append(f"{index}: widths {found}")
        if harness.count_parameters(model) != analysis.parameters(widths):
            problems.append(f"{index}: {harness.count_parameters(model)} parameters")
        if multiply_adds != analysis.multiply_adds(widths):
            problems.append(f"{index}: {multiply_adds} multiply-adds")
    report("U built widths, parameters and multiply-adds are the plan's", problems)

    torch.manual_seed(0)
    model = harness.build_model("resnet18", cpu, UNIT_WIDTHS)
    model.train()
    torch.nn.functional.cross_entropy(model(torch.randn(8, 3, 32, 32)), torch.arange(8)).backward()
    idle = [name for name, value in model.named_parameters()
            if value.numel() and (value.grad is None or not value.grad.abs().sum() > 0)]
    empty = UNIT_WIDTHS.count(0)
    check("U every weight but the empty blocks' input BatchNorm gets a gradient",
          len(idle) == 2 * empty and all("pre_activation" in name for name in idle), str(idle))


class Trained(NamedTuple):
    """What a run trained on, recorded where the harness takes its steps."""

    record: dict[str, Any]
    error: str
    #: Digest of every training minibatch, images and labels, by epoch.
    images: list[list[str]]
    learning_rates: list[float]
    #: Number of optimizers that were built.
    optimizers: int
    #: Digest of every minibatch of growth statistics, by event.
    statistics: list[list[str]]


def trained(path: Path, options: list[str], growable: int, data_seed: int = 0) -> Trained:
    """Run a harness on synthetic images, of which ``growable`` blocks may grow, and record what it trains on."""
    harness = prepared(path, f"harness_{abs(hash((path, *options)))}", data_seed, growable)
    load_images = harness.load_cifar10

    def fewer_test_images(*arguments: Any) -> dict[str, Any]:
        return {name: images if name.startswith("train") else images[:TEST_IMAGES]
                for name, images in load_images(*arguments).items()}

    harness.load_cifar10 = fewer_test_images
    images: list[list[str]] = []
    learning_rates: list[float] = []
    built: list[Any] = []
    statistics: list[list[str]] = []
    training_steps, make_optimizer, grow_network = (
        harness.training_steps, harness.make_optimizer, harness.grow_network)

    def recorded_steps(model: Any, optimizer: Any, batches: Any, learning_rate: float, epoch: int) -> Any:
        images.append([])
        learning_rates.append(learning_rate)

        def recorded() -> Any:
            for batch in batches:
                images[-1].append(harness.digest(batch))
                yield batch

        return training_steps(model, optimizer, recorded(), learning_rate, epoch)

    def recorded_optimizer(*arguments: Any) -> Any:
        built.append(make_optimizer(*arguments))
        return built[-1]

    def recorded_growth(network: Any, arguments: Any, data: Any, inputs: Any, *others: Any) -> Any:
        statistics.append([harness.digest(batch) for batch in inputs.statistics])
        return grow_network(network, arguments, data, inputs, *others)

    harness.training_steps, harness.make_optimizer = recorded_steps, recorded_optimizer
    harness.grow_network = recorded_growth
    record, error = run(harness, options)
    return Trained(record, error, images, learning_rates, len(built), statistics)


def fixed_problems(record: dict[str, Any], control: dict[str, Any]) -> list[str]:
    """What ``width_health.py`` finds wrong with a fixed-width unit run."""
    return health.fixed_problems(record, control, UNIT_WIDTHS, [control])


def unit_training(_old_harness: Path | None) -> None:
    """A fixed-width network trains on the images of a growing run, in the same order, and never grows."""
    grown = trained(HARNESS, GROWN, growable=1)
    repeated = trained(HARNESS, [*GROWN, "--replicate-tag", "1"], growable=1)
    fixed = trained(HARNESS, FIXED, growable=8)
    other = trained(HARNESS, [*FIXED, "--seed", "1"], growable=8)
    report("U the runs finish", [run_.error for run_ in (grown, repeated, fixed, other) if run_.error])
    installs = sum(not event["rejected"] for event in grown.record["growth"])
    check("U the control grows", len(grown.record["growth"]) == 2 and installs > 0, f"{installs} installs")
    check("U the training images are the control's, in its order",
          fixed.images == grown.images and [len(epoch) for epoch in fixed.images] == [4] * 6)
    distinct = {image for epoch in fixed.images for image in epoch}
    check("U no minibatch comes twice, and another seed has others",
          len(distinct) == 24 and not distinct & {image for epoch in other.images for image in epoch})
    check("U the learning rates are the control's", fixed.learning_rates == grown.learning_rates)
    check("U one optimizer, where the control has one more per event", (fixed.optimizers, grown.optimizers) == (1, 3),
          f"{fixed.optimizers} and {grown.optimizers}")
    report("U the health check passes a fixed-width run", fixed_problems(fixed.record, grown.record))
    report("U the health check sees another seed's images", [] if any(
        "data order: not that of" in problem for problem in fixed_problems(other.record, grown.record)) else ["missed"])
    problems = health.repeat_problems(repeated.record, grown.record)
    check("U the health check passes a repeat", problems == ["the repeat ran on the control's node"], str(problems))


class Fault(NamedTuple):
    """A fault of the harness: texts to replace, and what must be reported."""

    edits: tuple[tuple[str, str], ...]
    caught_by: str


UNUSED_DRAW = "            if grows:\n                statistics_batches = list("
BUILT_GUARD = ('            if payload["hidden_widths"] != list(widths):\n', "            if False:\n")
PAIRED = "hidden_channels = tuple(zip(widths[:4], widths[4:], strict=True))"
BY_STAGE = (PAIRED, "hidden_channels = tuple(zip(widths[::2], widths[1::2], strict=True))")
RATE = "            learning_rate = cosine_learning_rate(base_lr, epoch, arguments.epochs)\n"
USED = "        if widths is not None:\n            # From block 0"
FAULTS: dict[str, dict[str, Fault]] = {
    "faults-images": {
        "statistics batches that are not drawn": Fault(
            ((UNUSED_DRAW, UNUSED_DRAW.replace("if grows:", "if grows and widths is None:")),
             ("                del statistics_batches\n            elif", "                pass\n            elif")),
            "data order: not that of"),
        "one statistics batch too many": Fault(
            ((UNUSED_DRAW, "            if grows and widths is not None:\n                arguments.stats_batches = 3\n"
              + UNUSED_DRAW),), "data order: not that of"),
    },
    "faults-schedule": {
        "statistics batches drawn after epochs without growth too": Fault(
            ((UNUSED_DRAW, UNUSED_DRAW.replace(
                "if grows:", "if grows or (widths is not None and epoch + 1 <= arguments.last_growth_epoch):")),
             ("            if grows and widths is not None:\n", "            if widths is not None:\n"),
             ("                del statistics_batches\n            elif", "                pass\n            elif")),
            "data order: not that of"),
        "another learning rate": Fault(
            ((RATE, RATE.replace("arguments.epochs)", "arguments.epochs + (widths is not None))")),), "learning rates"),
    },
    "faults-widths": {
        "a fixed-width network that grows": Fault(
            (("            if grows and widths is not None:\n", "            if False:\n"),), "the network grew"),
        "widths by stage instead of by block, stopped by the harness": Fault(
            (BY_STAGE,), "--hidden-widths: built"),
        "widths by stage instead of by block": Fault(
            (BY_STAGE, BUILT_GUARD), "widths"),
        "widths that are not used": Fault(
            ((USED, USED.replace("widths is not None", "False")), BUILT_GUARD), "parameters"),
    },
}


def unit_faults(part: str, _old_harness: Path | None) -> None:
    """Every faulty copy of a part is caught, for the reason its fault causes."""
    control = trained(HARNESS, GROWN, growable=1).record
    source = HARNESS.read_text()
    for name, fault in FAULTS[part].items():
        faulty = source
        for old, new in fault.edits:
            if faulty.count(old) != 1:
                raise ValueError(f"{name}: {faulty.count(old)} occurrences of {old!r}")
            faulty = faulty.replace(old, new)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "faulty.py"
            path.write_text(faulty)
            result = trained(path, FIXED, growable=8)
        problems = [result.error] if result.error else fixed_problems(result.record, control)
        caught = [problem for problem in problems if fault.caught_by in problem]
        check(f"U caught: {name}", bool(caught), (caught or problems or ["nothing found"])[0])


UNIT_PARTS: dict[str, Callable[[Path | None], None]] = {
    "arguments": unit_arguments, "networks": unit_networks, "training": unit_training,
    **{part: partial(unit_faults, part) for part in FAULTS},
}
assert tuple(UNIT_PARTS) == width_runs.UNIT_PARTS, "width_runs.py runs every unit part"


# ---------------------------------------------------------------------------
# Check runs
# ---------------------------------------------------------------------------


def w1() -> None:
    """Without the option, the harness writes the same records as 59343374."""
    for name in width_runs.UNCHANGED:
        old, new = load(f"w1_{name}_old"), load(f"w1_{name}_new")
        problems = summary("records", differences(
            without(new, "data_order"), old, "", VOLATILE | {"environment", "config"}))
        problems += summary("options", differences(
            new["config"], old["config"] | NEW_OPTIONS, "", frozenset({"output_dir"})))
        if new["status"] not in ("done", "stopped", "branched") or not (new["growth"] or "branch" in new):
            problems.append(f"status {new['status']}, {len(new['growth'])} events")
        report(f"W1 {name}: same records as 59343374", problems)


def w2() -> None:
    """The stage's indices run end to end with --smoke, on the images of the control of their seed."""
    harness = module(HARNESS, "harness_w2")
    for group in width_runs.SMOKE_GROUPS:
        records = {index: load(f"w2_index{index}") for index in group}
        control = records[group[0]]
        check(f"W2 the control {group[0]} grows", control["status"] == "done" and len(control["growth"]) == 2
              and not all(event["rejected"] for event in control["growth"]), control["status"])
        for index in group[1:]:
            record = records[index]
            arguments = harness.parse_arguments([*width_runs.SMOKE, "--followup-index", str(index)])
            problems = [] if record["run"] == harness.run_name(arguments) else [f"named {record['run']}"]
            problems += [] if record["status"] == "done" else [f"status {record['status']}"]
            if index == health.REPEAT_INDEX:
                found = health.repeat_problems(record, control)
                problems += [problem for problem in found if problem != "the repeat ran on the control's node"]
            else:
                others = [other for other in records.values() if other is not record]
                problems += health.fixed_problems(record, control, harness.fixed_widths(arguments), others)
            report(f"W2 index {index} end to end ({record['run']})", problems)


def unit_logs() -> None:
    """The unit parts that ran beside the check runs."""
    for part in width_runs.UNIT_PARTS:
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
    parser.add_argument("--old-harness", type=Path, default=None, help="cifar_growth.py of commit 59343374")
    parsed = parser.parse_args()
    functions: dict[str, Callable[[], None]]
    if parsed.unit_part is not None:
        functions = {parsed.unit_part: partial(UNIT_PARTS[parsed.unit_part], parsed.old_harness)}
    elif parsed.runs_dir is not None:
        shared.OUT = Path(parsed.runs_dir)
        functions = {"unit parts": unit_logs, "w1": w1, "w2": w2}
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
