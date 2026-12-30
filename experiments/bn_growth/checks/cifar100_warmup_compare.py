"""CPU checks of the warm-up runs on CIFAR-100 (follow-up indices 782-792), on small random images.

Usage::

    PYTHONPATH=src python experiments/bn_growth/checks/cifar100_warmup_compare.py --old-harness <file> [--part NAME]

``<file>`` is ``cifar_growth.py`` of commit b9d26b54, which made the finished runs 771-781. Without ``--part``, every
entry of ``PARTS`` runs in turn; the parts do not depend on each other. Exit code 0 only if every check passes.

* ``arguments`` trains nothing: only the planned statements changed in the harness, indices 0-781 keep their options
  and names, the new ones are the plan's, and options that do not belong together are refused.
* ``rates`` trains a toy network only: the learning rates of all 19,500 steps of a real run, against the plan's
  formula.
* ``old-R`` and ``old-RB`` run a finished arm with both harnesses: every weight and every record is the same.
* ``seed*`` run ``R`` and ``RW`` of a seed at their real widths: ``RW`` is healthy, starts from R's tensors, sees the
  same images, and every step uses the planned learning rate.
* ``only-rate`` shows that ``RW`` differs from ``R`` by nothing but these rates: with R's, it is R, bit for bit.
* ``repeat`` runs index 792 and the run that it repeats.
* ``faults`` runs copies of the harness with one fault each, which the checks of ``seed*`` must catch.
"""

from __future__ import annotations

import argparse
import ast
import math
import sys
import tempfile
import traceback
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cause_compare as cause  # noqa: E402
import cifar100_compare as stage  # noqa: E402
import cifar100_warmup_analysis as analysis  # noqa: E402
import cifar100_warmup_health as health  # noqa: E402
import early_blocks_compare as blocks  # noqa: E402
import sign_compare as shared  # noqa: E402
import tiny_widths_compare as small  # noqa: E402
from branch_compare import refusal, report  # noqa: E402
from branch_health import VOLATILE, differences, index_list, summary, without  # noqa: E402
from cifar100_compare import HARNESS, ROOT, Run  # noqa: E402
from early_blocks_compare import FULL_BATCHES, FULL_EPOCHS  # noqa: E402
from width_compare import Fault  # noqa: E402

check, module = shared.check, shared.module
#: First new index, the number of all indices, and the first follow-up index of ``R``.
FIRST, INDICES, EVEN = 782, 793, 709
#: What may differ between the two harnesses.
CHANGED = {"parse_arguments", "check_warmup_arguments", "followup_configurations", "cifar100_warmup_configurations",
           "EVEN_SPLIT_FIXED", "EVEN_SPLIT_GROWN", "WARMUP_EPOCHS", "run_name", "batches_per_epoch",
           "training_batches", "warmed_up", "main"}
#: The array ranges that ``run_followup.sbatch`` names: the arm, the GPU check, and the other runs.
RANGES = ("782-791", "782,792", "783-791")


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------


def statements(path: Path) -> dict[str, str]:
    """The statements of a harness by name, without the comments and the first text."""
    found = {}
    for number, node in enumerate(ast.parse(path.read_text()).body[1:]):
        target = node.targets[0] if isinstance(node, ast.Assign) else node
        names = [element.id for element in target.elts] if isinstance(target, ast.Tuple) else [
            getattr(target, "id", None) or getattr(target, "name", None) or f"{type(node).__name__} {ast.dump(node)}"]
        found |= {name: ast.dump(node) for name in names} if names else {str(number): ast.dump(node)}
    return found


def index_problems(harness: Any, old: Any) -> list[str]:
    """Finished follow-up indices whose configuration, options or run name changed."""
    before, after = old.followup_configurations(), harness.followup_configurations()
    off = {"warmup_epochs": None}
    problems = [] if len(before) == FIRST and [known | off for known in before] == after[:FIRST] else [
        "the list of the finished runs"]
    for index in range(FIRST):
        # A value on the command line must not leak into a finished run.
        ours = harness.parse_arguments(["--followup-index", str(index), *ROOT, "--warmup-epochs", "3"])
        theirs = old.parse_arguments(["--followup-index", str(index), *ROOT])
        if vars(ours) != vars(theirs) | off or harness.run_name(ours) != old.run_name(theirs):
            problems.append(f"options or name of {index}")
    return problems


def check_arguments(old_harness: Path) -> None:
    """The unchanged code, the finished indices, the new ones, the refusals and the job script. Trains nothing."""
    ours, theirs = statements(HARNESS), statements(old_harness)
    changed = {name for name in ours.keys() | theirs.keys() if ours.get(name) != theirs.get(name)}
    check("only the planned statements changed in the harness", changed == CHANGED, str(sorted(changed ^ CHANGED)))
    harness, old = module(HARNESS, "harness_arguments"), module(old_harness, "harness_old")
    report("indices 0-781 are unchanged, names included", index_problems(harness, old))
    number = len(harness.followup_configurations())
    check("the last index is 792", number == INDICES, f"{number} indices")
    parsed = [harness.parse_arguments(["--followup-index", str(index), *ROOT]) for index in range(number)]

    def planned(index: int) -> dict[str, Any]:
        repeats = index in analysis.REPEATS
        known = vars(old.parse_arguments(["--followup-index", str(EVEN if repeats else EVEN + index - FIRST), *ROOT]))
        return known | {"followup_index": index, "warmup_epochs": None if repeats else 5} | (
            {"stop_after_epoch": 9} if repeats else {})

    report("indices 782-792 are the plan's", [
        f"{index}: other options" for index in range(FIRST, INDICES) if vars(parsed[index]) != planned(index)])
    arms = [(analysis.arm_of({"config": vars(arguments)}), arguments.seed) for arguments in parsed[FIRST:]]
    check("they are ten seeds of the new arm and a repeat", arms == [
        *((analysis.WARM, seed) for seed in range(10)), (None, 0)])
    names = [harness.run_name(arguments) for arguments in parsed]
    check("the eleven new run names are new",
          len(set(names[FIRST:])) == INDICES - FIRST and not set(names[FIRST:]) & set(names[:FIRST]))
    fixed = ["--model", "resnet18", "--optimizer", "adam", "--hidden-widths", "4,4,4,4,4,4,4,4"]
    warm = [*fixed, "--warmup-epochs", "5"]
    refused = {
        "a growing network": ["--model", "resnet18", "--optimizer", "adam", "--warmup-epochs", "5"],
        "SGD": ["--model", "resnet18", "--optimizer", "sgd", *fixed[4:], "--warmup-epochs", "5"],
        "restarts": [*warm, "--restart-dates", "1,4"], "copied tensors": [*warm, "--start-from-growing"],
        "channels that open": [*warm, "--open-layers", "0,1,2,3,4,5,6,7", "--open-amounts", "4,4,4,4,4,4,4,4",
                               "--open-epochs", "0,0,0,0,1,2,3,4", "--open-start", "default"],
        "no epoch": [*fixed, "--warmup-epochs", "0"], "more epochs than the run has": [*warm, "--epochs", "4"]}
    report("a warm-up is refused where it was not tried", [
        name for name, options in refused.items() if "--warmup-epochs" not in refusal(harness, options)])
    check("a warm-up of fixed widths is accepted, also as long as the run and with --smoke", not any(
        refusal(harness, options) for options in (warm, [*warm, "--epochs", "5"], [*warm, "--smoke"])))
    script = (HARNESS.parent / "run_followup.sbatch").read_text()
    arm, trial, rest = (index_list(ranges) for ranges in RANGES)
    check("the job script names the runs", all(f"--array={ranges}" in script for ranges in RANGES)
          and sorted(trial + rest) == [*arm, *analysis.REPEATS] == list(range(FIRST, INDICES)))


# ---------------------------------------------------------------------------
# Learning rates
# ---------------------------------------------------------------------------


def planned_rates(steps: int, epochs: int, warmup: int) -> list[float]:
    """The learning rate of every step of a run by the plan: Adam's 0.001 along a cosine, once per epoch, and in the
    first ``warmup`` epochs times the step's number over that of all their steps.
    """
    return [0.0005 * (1 + math.cos(math.pi * (step // steps) / epochs)) * min(1.0, (step + 1) / (warmup * steps))
            for step in range(steps * epochs)]


def rates_differ(found: Sequence[float], planned: Sequence[float]) -> list[str]:
    """Steps at another learning rate than the planned one."""
    if len(found) != len(planned):
        return [f"{len(found)} steps, not {len(planned)}"]
    return [f"step {step}: {one}, not {other}" for step, (one, other) in enumerate(zip(found, planned, strict=True), 1)
            if not math.isclose(one, other, rel_tol=1e-12)]


def check_rates(_old_harness: Path) -> None:
    """The harness's own functions on a run of the real length, with a network of four parameters."""
    harness = module(HARNESS, "harness_rates")
    data = {"train_x": torch.zeros(50_000, 1)}
    steps = harness.batches_per_epoch(data, 128)
    check("an epoch has 390 steps, and fewer if limited", (steps, harness.batches_per_epoch(data, 128, 7),
                                                           harness.batches_per_epoch(data, 128, 1000)) == (390, 7, 390))
    model = torch.nn.Linear(1, 2)
    optimizer = harness.make_optimizer(model, argparse.Namespace(optimizer="adam"), 0.001)
    images = [(torch.ones(2, 1), torch.tensor([0, 1]))] * steps
    found: list[float] = []
    for epoch in range(50):
        rate, used = harness.cosine_learning_rate(0.001, epoch, 50), []
        batches = harness.warmed_up(images, optimizer, epoch * steps, 5 * steps, used)
        for _result in harness.training_steps(model, optimizer, batches, rate, epoch):
            pass
        found += used
        if epoch >= 5 and set(used) != {rate}:
            check(f"epoch {epoch + 1} uses exactly the epoch's rate", False)
    planned = planned_rates(390, 50, 5)
    report("all 19,500 steps use the planned learning rate", rates_differ(found, planned))
    check("the first step, the last of the warm-up and the next one", (
        math.isclose(found[0], 0.001 / 1950), found[1949] == harness.cosine_learning_rate(0.001, 4, 50),
        found[1950] == harness.cosine_learning_rate(0.001, 5, 50)) == (True,) * 3)
    whole = sum(planned_rates(390, 50, 1)[390:]) + 390 * 0.001
    check("the rates add up to 90% of R's", round(sum(found) / whole, 3) == 0.902, f"{sum(found) / whole:.4f}")


# ---------------------------------------------------------------------------
# Runs at the real widths
# ---------------------------------------------------------------------------


class Timed(NamedTuple):
    """A run, and the learning rate that Adam used at every step."""

    run: Run
    rates: list[float]


def timed(index: int, path: Path = HARNESS) -> Timed:
    """The run of a follow-up index without restarts. The rates are read inside Adam's step, not by the harness."""
    rates: list[float] = []
    step = torch.optim.Adam.step

    def recorded(self: torch.optim.Adam, *arguments: Any, **others: Any) -> Any:
        rates.extend({group["lr"] for group in self.param_groups})
        return step(self, *arguments, **others)

    with mock.patch.object(torch.optim.Adam, "step", recorded):
        run = stage.indexed_run(index, (), path)
    return Timed(run, rates)


def warmup_problems(found: Timed, even: Run, seed: int) -> list[str]:
    """What the health check, ``watched``, the final weights and the used rates say against a warm-up run.

    These runs see a few batches of noise, so they need not learn.
    """
    run = found.run
    if run.watched.error:
        return [run.watched.error, *run.watched.problems]
    with tempfile.TemporaryDirectory() as temporary, mock.patch.multiple(
            health.stage, OUTPUT_SHAPE=(stage.TEST_IMAGES, stage.CLASSES), TRAINING_IMAGES=stage.TRAIN_IMAGES):
        folder = Path(temporary)
        if run.outputs is not None:
            np.save(folder / run.file, run.outputs)
        problems = health.warmup_problems(run.watched.record, {"R": {seed: even.watched.record}}, [], folder,
                                          stage.hundred_classes()["test_y"].numpy())
    steps = rates_differ(found.rates, planned_rates(FULL_BATCHES, FULL_EPOCHS, 5))
    return problems + summary("steps", steps) + run.watched.problems + stage.final_numbers(run)


def check_old(arm: str, old_harness: Path) -> None:
    """A finished arm is the old harness's, bit for bit, with the outputs that it saves."""
    index, restarts = (EVEN, ()) if arm == "R" else (719, health.stage.RESTARTS)
    runs = stage.together({path: (stage.indexed_run, index, restarts, path) for path in (HARNESS, old_harness)})
    ours, theirs = runs[HARNESS], runs[old_harness]
    report(f"{arm}: both runs finish", [run.watched.error for run in (ours, theirs) if run.watched.error])
    check(f"{arm}: every weight is the old harness's, in every epoch",
          blocks.same_epochs(ours.watched, theirs.watched) == FULL_EPOCHS)
    check(f"{arm}: the images and the saved outputs, too", bool(ours.batches) and ours.batches == theirs.batches
          and np.array_equal(ours.outputs, theirs.outputs))
    report(f"{arm}: every record, too", summary("record", differences(
        without(ours.watched.record, "environment", "config"), without(theirs.watched.record, "environment", "config"),
        "", VOLATILE)))
    before, after = (run.watched.record["config"] for run in (theirs, ours))
    check(f"{arm}: the only new option is off", without(after, "output_dir", "data_root") == without(
        before, "output_dir", "data_root") | {"warmup_epochs": None})


def check_seed(seed: int, _old_harness: Path) -> None:
    """The warm-up run of a seed: healthy, from R's weights, on R's images, at the planned rate at every step."""
    runs = stage.together({"R": (timed, EVEN + seed), analysis.WARM: (timed, FIRST + seed)})
    even, warm = runs["R"].run, runs[analysis.WARM].run
    report(f"seed {seed}: R finishes", [even.watched.error, *even.watched.problems] if even.watched.error else [])
    report(f"seed {seed}: RW is healthy", warmup_problems(runs[analysis.WARM], even, seed))
    check(f"seed {seed}: RW sees the images and labels of R, in the same order",
          bool(warm.batches) and warm.batches == even.batches, f"{len(warm.batches)} batches")
    check(f"seed {seed}: RW starts from R's tensors, every one of them", stage.moved(warm.watched, even.watched) == [])
    check(f"seed {seed}: they part in the first epoch", blocks.same_epochs(warm.watched, even.watched) == 0)
    steps = 5 * FULL_BATCHES
    check(f"seed {seed}: from the last step of the warm-up on, both use the same rates, bit for bit, and not before",
          runs["R"].rates[steps - 1:] == runs[analysis.WARM].rates[steps - 1:] and not any(
              one == other for one, other in zip(*(run.rates[:steps - 1] for run in runs.values()), strict=True)))
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        for run in (even, warm):
            np.save(folder / run.watched.record["test_outputs"], run.outputs)
        # The rule needs a gain, which these runs do not have: RB is R with a higher final accuracy.
        higher = even.watched.record | {"final_test": even.watched.record["final_test"] | {"accuracy": 1.0}}
        records = {arm: dict.fromkeys(range(10), even.watched.record) for arm in analysis.ARMS} | {
            analysis.WARM: dict.fromkeys(range(10), warm.watched.record), "RB": dict.fromkeys(range(10), higher)}
        with mock.patch.object(analysis, "EPOCHS", (1, 5, FULL_EPOCHS)):
            text = analysis.report(analysis.analyse(
                records, dict.fromkeys(analysis.ARMS, folder), stage.hundred_classes()["test_y"].numpy()))
        check(f"seed {seed}: the analysis reads the records", "RB - RW: " in text and "after epoch 5," in text)


SCALED = 'group["lr"] = rate * min(step / warmup_steps, 1.0)'


def check_only_rate(_old_harness: Path) -> None:
    """With the epoch's rate at every step, a warm-up run is R: the option changes nothing else."""
    with tempfile.TemporaryDirectory() as temporary:
        path = cause.edited(Path(temporary), ((SCALED, 'group["lr"] = rate'),))
        runs = stage.together({"R": (stage.indexed_run, EVEN, ()), "RW": (stage.indexed_run, FIRST, (), path)})
    report("both runs finish", [run.watched.error for run in runs.values() if run.watched.error])
    even, warm = runs["R"], runs["RW"]
    check("with R's rates, RW is R in every epoch", blocks.same_epochs(warm.watched, even.watched) == FULL_EPOCHS)
    check("the images and the saved outputs are the same",
          warm.batches == even.batches and np.array_equal(warm.outputs, even.outputs))
    epochs = [without(epoch, "lr_used") for epoch in warm.watched.record["epochs"]]
    report("the records are the same but for the used rates", summary("record", differences(
        without(warm.watched.record, "environment", "config", "run", "test_outputs") | {"epochs": epochs},
        without(even.watched.record, "environment", "config", "run", "test_outputs"), "", VOLATILE)))


def check_repeat(_old_harness: Path) -> None:
    """Index 792 repeats the first nine epochs of 709, and its check finds a change of the last digit."""
    runs = stage.together({"R": (stage.indexed_run, EVEN, ()), 792: (stage.indexed_run, 792, ())})
    whole, first = runs["R"].watched, runs[792].watched
    report("both runs finish", [run.error for run in (whole, first) if run.error])
    report("792 repeats 709", health.control.repeat_problems(first.record, whole.record))
    check("every weight is 709's through epoch 9", len(first.states) == 10 and all(
        map(small.same_tensors, first.states, whole.states[:10])), f"{len(first.states)} states")
    epochs = [dict(epoch) for epoch in first.record["epochs"]]
    epochs[8]["train_loss"] = float(np.nextafter(epochs[8]["train_loss"], np.inf))
    check("a change of the last digit is found", bool(
        health.control.repeat_problems(first.record | {"epochs": epochs}, whole.record)))


# ---------------------------------------------------------------------------
# Faults
# ---------------------------------------------------------------------------

STARTED = "batches = warmed_up(batches, optimizer, epoch * steps, arguments.warmup_epochs * steps, used_rates)"
OTHER_RATES, OTHER_STEPS = "other learning rates than the plan's", "steps: "
FAULTS: dict[str, Fault] = {
    "R under the warm-up's name": Fault(((SCALED, 'group["lr"] = rate'),), "training losses of index 709"),
    "one rate per epoch": Fault(((SCALED, 'group["lr"] = rate * min((steps_before + 1) / warmup_steps, 1.0)'),),
                                OTHER_RATES),
    "a first step at rate 0": Fault((("start=steps_before + 1", "start=steps_before"),), OTHER_RATES),
    "a warm-up of four epochs": Fault(((STARTED, STARTED.replace("arguments.warmup_epochs", "4")),), OTHER_RATES),
    "a warm-up that starts again in every epoch": Fault(((STARTED, STARTED.replace("epoch * steps", "0")),),
                                                        OTHER_RATES),
    "a warm-up that goes on rising": Fault(((SCALED, 'group["lr"] = rate * step / warmup_steps'),), OTHER_RATES),
    # The records hold two rates per epoch, and these runs have two steps per epoch: only a rate that is recorded
    # and then changed can escape the health check here.
    "a rate that is recorded, not used": Fault(
        ((SCALED, SCALED + "\n        used = rate * min(step / warmup_steps, 1.0)\n"
                           '        optimizer.param_groups[0]["lr"] = rate / 2'),
         ('used_rates.append(optimizer.param_groups[0]["lr"])', "used_rates.append(used)")), OTHER_STEPS),
    "the weights of another seed": Fault((("\n    torch.manual_seed(arguments.seed)\n",
                                           "\n    torch.manual_seed(arguments.seed + 1)\n"),), "another first test"),
    "other images": Fault((("        generator.manual_seed(arguments.seed)\n",
                            "        generator.manual_seed(arguments.seed + 1)\n"),), "data order: not that of index"),
}


def check_faults(_old_harness: Path) -> None:
    """Every faulty copy is caught, for the reason its fault causes. ``check_seed`` shows that the harness passes."""
    with tempfile.TemporaryDirectory() as temporary:
        copies = {}
        for number, (name, fault) in enumerate(FAULTS.items()):
            folder = Path(temporary) / str(number)
            folder.mkdir()
            copies[name] = (timed, FIRST, cause.edited(folder, fault.edits))
        results = stage.together({"R": (timed, EVEN), **copies})
    for name, fault in FAULTS.items():
        cause.caught(name, fault, warmup_problems(results[name], results["R"].run, 0))


PARTS: Mapping[str, Callable[[Path], None]] = {
    "arguments": check_arguments, "rates": check_rates,
    "old-R": partial(check_old, "R"), "old-RB": partial(check_old, "RB"),
    **{f"seed{seed}": partial(check_seed, seed) for seed in (0, 4, 9)},
    "only-rate": check_only_rate, "repeat": check_repeat, "faults": check_faults,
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
    parser.add_argument("--old-harness", type=Path, required=True, help="cifar_growth.py of commit b9d26b54")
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
