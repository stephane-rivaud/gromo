"""CPU checks of the control of the CIFAR-100 runs (follow-up indices 771-781), on small random images.

Usage::

    PYTHONPATH=src python experiments/bn_growth/checks/cifar100_control_compare.py --old-harness <file> [--part NAME]

``<file>`` is ``cifar_growth.py`` of commit 8695729c, which made the finished runs 689-730. Without ``--part``, every
entry of ``PARTS`` runs in turn; the parts do not depend on each other. Exit code 0 only if every check passes.

* ``arguments`` trains nothing: only the list of runs changed in the harness, indices 0-770 keep their options and
  names, and the new ones are the plan's.
* ``seed*`` run ``R``, ``RB`` and ``RR`` of a seed at their real widths: ``RR`` is healthy, starts from RB's tensors,
  has every channel open in every epoch, and sees the same images.
* ``only-two`` shows that ``RR`` differs from ``R`` by nothing but the copied tensors and the restarts: without both, it
  is R, bit for bit.
* ``repeat`` runs index 781 and the run that it repeats.
* ``faults`` runs copies of the harness with one fault each, which the checks of ``seed*`` must catch.
"""

from __future__ import annotations

import argparse
import ast
import sys
import tempfile
import traceback
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cause_compare as cause  # noqa: E402
import cifar100_compare as stage  # noqa: E402
import cifar100_control_analysis as analysis  # noqa: E402
import cifar100_control_health as health  # noqa: E402
import early_blocks_compare as blocks  # noqa: E402
import sign_compare as shared  # noqa: E402
import tiny_widths_compare as small  # noqa: E402
from branch_compare import report  # noqa: E402
from branch_health import index_list  # noqa: E402
from cifar100_compare import HARNESS, ROOT, Run  # noqa: E402
from early_blocks_compare import FULL_EPOCHS  # noqa: E402
from early_widening_compare import COPIED  # noqa: E402
from width_compare import Fault  # noqa: E402

check, module = shared.check, shared.module
#: First new index, and the number of all indices.
FIRST, INDICES = 771, 782
#: First follow-up indices of the finished arms that the control is compared with.
FINISHED = {"R": 709, "RB": 719}
RESTARTS = health.RESTARTS
#: What may differ between the two harnesses: the functions that list the runs, and the constant that they use.
LISTS = {"followup_configurations", "cifar100_control_configurations", "EVEN_SPLIT_GROWN"}
#: The array ranges that ``run_followup.sbatch`` names: the arm, the GPU check, and the other runs.
RANGES = ("771-780", "771,781", "772-780")


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------


def statements(path: Path) -> list[str]:
    """The statements of a harness, but for those of ``LISTS``."""
    def name_of(node: ast.stmt) -> str | None:
        if isinstance(node, ast.Assign):
            return getattr(node.targets[0], "id", None)
        return getattr(node, "name", None)

    return [ast.dump(node) for node in ast.parse(path.read_text()).body if name_of(node) not in LISTS]


def index_problems(harness: Any, old: Any) -> list[str]:
    """Finished follow-up indices whose configuration, options or run name changed."""
    before, after = old.followup_configurations(), harness.followup_configurations()
    problems = [] if len(before) == FIRST and before == after[:FIRST] else ["the list of the finished runs"]
    for index in range(FIRST):
        ours, theirs = (one.parse_arguments(["--followup-index", str(index), *ROOT]) for one in (harness, old))
        if vars(ours) != vars(theirs) or harness.run_name(ours) != old.run_name(theirs):
            problems.append(f"options or name of {index}")
    return problems


def planned_options(index: int, old: Any) -> dict[str, Any]:
    """The options that a new index must have, from those of the finished runs and the plan.

    ``RR`` is built from R here, and the harness builds it from RB.
    """
    def finished(arm: str, seed: int) -> dict[str, Any]:
        return vars(old.parse_arguments(["--followup-index", str(FINISHED[arm] + seed), *ROOT]))

    if index in analysis.REPEATS:
        return finished("RB", 0) | {"stop_after_epoch": 9}
    even, grown = (finished(arm, index - FIRST) for arm in ("R", "RB"))
    return even | {name: grown[name] for name in ("open_layers", "open_amounts")} | {
        "open_epochs": ",".join(["0"] * 16), "open_start": "default", "start_from_growing": True,
        "restart_dates": "1,20"}


def check_arguments(old_harness: Path) -> None:
    """The unchanged code, the finished indices, the new ones and the job script. Trains nothing."""
    ours, theirs = statements(HARNESS), statements(old_harness)
    check("only the list of runs changed in the harness", ours == theirs,
          f"{len(set(ours) ^ set(theirs))} statements differ")
    harness, old = module(HARNESS, "harness_arguments"), module(old_harness, "harness_old")
    report("indices 0-770 are unchanged, names included", index_problems(harness, old))
    number = len(harness.followup_configurations())
    check("the last index is 781", number == INDICES, f"{number} indices")
    parsed = [harness.parse_arguments(["--followup-index", str(index), *ROOT]) for index in range(number)]
    report("indices 771-781 are the plan's", [
        f"{index}: option {name}" for index in range(FIRST, INDICES) for name, value in vars(parsed[index]).items()
        if value != (planned_options(index, old) | {"followup_index": index})[name]])
    arms = [(analysis.arm_of({"config": vars(arguments)}), arguments.seed) for arguments in parsed[FIRST:]]
    check("they are ten seeds of the control and a repeat", arms == [
        *((analysis.CONTROL, seed) for seed in range(10)), (None, 0)])
    names = [harness.run_name(arguments) for arguments in parsed]
    check("the eleven new run names are new",
          len(set(names[FIRST:])) == INDICES - FIRST and not set(names[FIRST:]) & set(names[:FIRST]))
    script = (HARNESS.parent / "run_followup.sbatch").read_text()
    arm, trial, rest = (index_list(ranges) for ranges in RANGES)
    check("the job script names the runs", all(f"--array={ranges}" in script for ranges in RANGES)
          and sorted(trial + rest) == [*arm, *analysis.REPEATS] == list(range(FIRST, INDICES)))


# ---------------------------------------------------------------------------
# Runs at the real widths
# ---------------------------------------------------------------------------


def three_runs(seed: int) -> dict[str, tuple[Any, ...]]:
    """The calls that run ``R``, ``RB`` and ``RR`` of a seed."""
    return {"R": (stage.arm_run, "R", seed), "RB": (stage.arm_run, "RB", seed),
            analysis.CONTROL: (stage.indexed_run, FIRST + seed, RESTARTS)}


def control_problems(run: Run, finished: Mapping[str, Run], seed: int) -> list[str]:
    """What the health check, ``watched`` and the final weights say against a run of the control.

    These runs see a few batches of noise, so they need not learn.
    """
    if run.watched.error:
        return [run.watched.error, *run.watched.problems]
    known = {arm: {seed: other.watched.record} for arm, other in finished.items()}
    with tempfile.TemporaryDirectory() as temporary, mock.patch.multiple(
            health.stage, OUTPUT_SHAPE=(stage.TEST_IMAGES, stage.CLASSES), TRAINING_IMAGES=stage.TRAIN_IMAGES):
        folder = Path(temporary)
        if run.outputs is not None:
            np.save(folder / run.file, run.outputs)
        problems = health.control_problems(run.watched.record, known, [], folder,
                                           stage.hundred_classes()["test_y"].numpy())
    problems = [problem for problem in problems if not any(noise in problem for noise in stage.UNTRAINED_HERE)]
    return problems + run.watched.problems + stage.final_numbers(run)


def check_seed(seed: int, _old_harness: Path) -> None:
    """The control of a seed: healthy, on the same images as R and RB, and started and opened as planned."""
    runs = stage.together(three_runs(seed))
    control = runs.pop(analysis.CONTROL)
    report(f"seed {seed}: R and RB finish", [run.watched.error for run in runs.values() if run.watched.error])
    report(f"seed {seed}: RR is healthy", control_problems(control, runs, seed))
    check(f"seed {seed}: RR sees the images and labels of R and RB, in the same order", bool(control.batches) and all(
        run.batches == control.batches for run in runs.values()), f"{len(control.batches)} batches")
    check(f"seed {seed}: RR starts from RB's tensors, every one of them",
          stage.moved(control.watched, runs["RB"].watched) == [])
    found = stage.moved(control.watched, runs["R"].watched)
    check(f"seed {seed}: RR starts from R's tensors but for the five that are copied", found == sorted(COPIED),
          str(found))
    widths = runs["R"].watched.record["hidden_widths"]
    check(f"seed {seed}: every channel is open in every epoch",
          control.watched.open_channels == [widths] * (FULL_EPOCHS + 1))
    # A test of the test: RB's closed channels leave a trace in the first epoch, so RR is not RB by another name.
    check(f"seed {seed}: RR and RB part in the first epoch",
          blocks.same_epochs(control.watched, runs["RB"].watched) == 0)
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        for run in (control, *runs.values()):
            np.save(folder / run.watched.record["test_outputs"], run.outputs)
        records = {arm: dict.fromkeys(range(10), run.watched.record)
                   for arm, run in {"E": runs["R"], **runs, analysis.CONTROL: control}.items()}
        with mock.patch.object(analysis, "EPOCHS", (1, FULL_EPOCHS)):
            text = analysis.report(analysis.analyse(
                records, dict.fromkeys(analysis.ARMS, folder), stage.hundred_classes()["test_y"].numpy()))
        check(f"seed {seed}: the analysis reads the records", "RB - RR: " in text and "after epoch 1," in text)


ALWAYS_OPEN = '        return grown | {"open_epochs": ",".join("0" for _block in grown["open_layers"].split(","))}\n'


def check_only_two(_old_harness: Path) -> None:
    """Without the copied tensors and the restarts, the control is R: the gates of open channels change nothing."""
    without_both = ALWAYS_OPEN.replace('"open_epochs": ', '"open_start": None, "start_from_growing": False, '
                                       '"restart_dates": None, "open_epochs": None, "force_from_run": ')
    without_both = without_both.replace('",".join("0" for _block in grown["open_layers"].split(","))', "None")
    with tempfile.TemporaryDirectory() as temporary:
        path = cause.edited(Path(temporary), ((ALWAYS_OPEN, without_both),))
        runs = stage.together({"R": (stage.arm_run, "R", 0), "RR": (stage.indexed_run, FIRST, (), path)})
    report("both runs finish", [run.watched.error for run in runs.values() if run.watched.error])
    first, second = (runs[arm].watched for arm in ("R", "RR"))
    check("the run opened every channel by gates", second.record["open_channels"] == first.record["hidden_widths"])
    check("without the copied tensors and the restarts, RR is R in every epoch",
          blocks.same_epochs(first, second) == FULL_EPOCHS, f"{blocks.same_epochs(first, second)} epochs")
    check("the saved outputs are the same", np.array_equal(runs["R"].outputs, runs["RR"].outputs))


def check_repeat(_old_harness: Path) -> None:
    """Index 781 repeats the first nine epochs of 719, and its check finds a change of the last digit."""
    runs = stage.together({"RB": (stage.arm_run, "RB", 0),
                           781: (stage.indexed_run, 781, tuple(epoch for epoch in RESTARTS if epoch <= 9))})
    whole, first = runs["RB"].watched, runs[781].watched
    report("both runs finish", [run.error for run in (whole, first) if run.error])
    report("781 repeats 719", health.repeat_problems(first.record, whole.record))
    check("every weight is 719's through epoch 9", len(first.states) == 10 and all(
        map(small.same_tensors, first.states, whole.states[:10])), f"{len(first.states)} states")
    epochs = [dict(epoch) for epoch in first.record["epochs"]]
    epochs[8]["train_loss"] = float(np.nextafter(epochs[8]["train_loss"], np.inf))
    check("a change of the last digit is found", bool(
        health.repeat_problems(first.record | {"epochs": epochs}, whole.record)))


# ---------------------------------------------------------------------------
# Faults
# ---------------------------------------------------------------------------

COPIED_FROM = "                model, arguments.model, device, arguments.seed, classes)\n"
FAULTS: dict[str, Fault] = {
    "RB under the control's name": Fault(((ALWAYS_OPEN, "        return dict(grown)\n"),),
                                         "dates, blocks or amounts"),
    "one block that opens after the first epoch": Fault(
        ((ALWAYS_OPEN, ALWAYS_OPEN.replace('split(","))}', 'split(","))[:-1] + "1"}')),), "dates, blocks or amounts"),
    "no restarts": Fault(((blocks.RESTART, ""),), blocks.STEPS),
    "the copied tensors of another seed": Fault(
        ((COPIED_FROM, COPIED_FROM.replace("arguments.seed", "arguments.seed + 1")),),
        "other copied tensors than RB's"),
    "other outgoing weights of the hidden channels": Fault(
        ((blocks.CLOSE, "        for block in model._growable_layers:\n"
                        "            block.second_layer.weight.data *= 1.01\n" + blocks.CLOSE),),
        "channels that start with other weights than RB's"),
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
            copies[name] = (stage.indexed_run, FIRST, RESTARTS, cause.edited(folder, fault.edits))
        known = {arm: call for arm, call in three_runs(0).items() if arm != analysis.CONTROL}
        results = stage.together(known | copies)
    finished = {arm: results[arm] for arm in known}
    for name, fault in FAULTS.items():
        cause.caught(name, fault, control_problems(results[name], finished, 0))


PARTS: dict[str, Callable[[Path], None]] = {
    "arguments": check_arguments, **{f"seed{seed}": partial(check_seed, seed) for seed in (0, 4, 9)},
    "only-two": check_only_two, "repeat": check_repeat, "faults": check_faults,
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
    parser.add_argument("--old-harness", type=Path, required=True, help="cifar_growth.py of commit 8695729c")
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
