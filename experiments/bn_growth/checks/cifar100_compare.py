"""CPU checks of the CIFAR-100 runs (follow-up indices 689-770), on small random images.

Usage::

    PYTHONPATH=src python experiments/bn_growth/checks/cifar100_compare.py --old-harness <file> [--cifar100 FOLDER]
        [--part NAME]

``<file>`` is ``cifar_growth.py`` of commit ed70e79e, which made the last finished runs. Without ``--part``, every entry
of ``PARTS`` runs in turn; the parts do not depend on each other. Exit code 0 only if every check passes. Only ``data``
needs a data set: ``FOLDER`` holds ``cifar-100-python``. ``arguments`` holds for the commit that added these runs only:
it pins the last index.

* ``arguments`` parses only: indices 0-688 keep their options and names, the new ones are the plan's, and options that
  do not belong together are refused.
* ``old-*`` train small networks of most kinds that finished since the fixed-width runs with both harnesses: every
  weight is the same. The kinds left out are ``--keep-optimizer-state`` and ``--open-dates``.
* ``trial`` repeats the first nine epochs of runs 508 and 609, as 729 and 730 do.
* ``pairs`` shows that every training image keeps its label.
* ``data`` compares what the harness reads with another reading of the files, trains a toy network on a few of these
  images, and shows that wrong files and faulty readings are found.
* ``seed*`` run the four arms of a seed at their real widths: healthy, on the same images and labels, from the planned
  starting weights, with the planned channels open. The numbers on the training images and the saved outputs are
  computed again. ``seed10`` does it for a seed that runs only if the check of the spread asks for it.
* ``faults-*`` run copies of the harness with one fault each, which the checks of ``seed*`` must catch.
"""

from __future__ import annotations

import argparse
import multiprocessing
import pickle
import sys
import tempfile
import traceback
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import branch_compare  # noqa: E402
import cause_compare as cause  # noqa: E402
import cifar100_analysis as analysis  # noqa: E402
import cifar100_health as health  # noqa: E402
import early_blocks_compare as blocks  # noqa: E402
import sign_compare as shared  # noqa: E402
import tiny_widths_compare as small  # noqa: E402
from branch_compare import refusal, report  # noqa: E402
from branch_health import index_list  # noqa: E402
from early_blocks_compare import FULL, FULL_BATCHES, FULL_EPOCHS, SIDE, UNTRAINED, Watched  # noqa: E402
from early_widening_compare import COPIED  # noqa: E402
from width_compare import Fault  # noqa: E402

HARNESS = shared.HARNESS
check, module = shared.check, shared.module
#: First new index, and the number of all indices.
FIRST, INDICES = 689, 771
#: Follow-up indices of the finished runs with the widths of an arm, for seed 0.
FINISHED = {"E": 508, "BW": 609, "R": 643}
#: Options that the harness has gained since ed70e79e, at their defaults.
NEW_OPTIONS = {"cifar100": False, "cifar100_root": None}
#: The folder that the job script names for every run.
ROOT = ["--cifar100-root", "somewhere"]
#: The array ranges that ``run_followup.sbatch`` names: the stage, its GPU check, the other runs, and the added seeds.
RANGES = ("689-728", "689,699,709,719,729,730", "690-698,700-708,710-718,720-728", "731-770")
#: Tensors that start otherwise with another number of outputs: the last layer, and the hidden weights that are drawn
#: after it, those of the second block of each stage.
AFTER_CLASSES = sorted(["post_net.4.bias", "post_net.4.weight", *(
    f"stages.{stage}.1.{layer}_layer.layer.weight" for stage in range(4) for layer in ("first", "second"))])
CLASSES, TRAIN_IMAGES, TEST_IMAGES = 100, 800, 60
#: Runs at the same time, each in a process of its own.
WORKERS = 4
#: Options of the runs at real widths: the test images take several batches.
WIDE = [*FULL, "--eval-batch-size", "25"]
#: What runs on a few batches of noise need not do.
UNTRAINED_HERE = (UNTRAINED, "did not learn")


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------


def index_problems(harness: Any, old: Any) -> list[str]:
    """Finished follow-up indices whose options or run name changed, with and without ``--smoke``, which both harnesses
    must refuse for the same runs.
    """
    before, after = old.followup_configurations(), harness.followup_configurations()
    problems = [] if len(before) == FIRST else [f"{len(before)} old indices"]
    for index, configuration in enumerate(before):
        if after[index] != configuration:
            problems.append(f"configuration {index}")
        for smoke in ([], ["--smoke"]):
            options = [*smoke, "--followup-index", str(index)]
            if smoke and refusal(old, options):
                problems += [] if refusal(harness, options) else [f"{index}: --smoke is no longer refused"]
                continue
            parsed, parsed_before = harness.parse_arguments([*options, *ROOT]), old.parse_arguments(options)
            if vars(parsed) != vars(parsed_before) | NEW_OPTIONS or harness.run_name(parsed) != old.run_name(
                    parsed_before):
                problems.append(f"options or name of {index} {smoke}")
    return problems


def planned_options(index: int, old: Any) -> dict[str, Any]:
    """The options that a new index must have, from those of the finished runs and the plan."""
    if index in analysis.REPEATS:
        original = vars(old.parse_arguments(["--followup-index", str(analysis.REPEATS[index])]))
        return original | NEW_OPTIONS | {"replicate_tag": 3, "stop_after_epoch": 9}
    place, seed = divmod(index - FIRST if index < 729 else index - 731, 10)
    arm = analysis.ARMS[place]
    known = {name: vars(old.parse_arguments(["--followup-index", str(first + seed)]))
             for name, first in FINISHED.items()}
    found = known["R" if arm == "RB" else arm] | {"cifar100": True, "cifar100_root": ROOT[1],
                                                  "seed": seed + 10 * (index > 730)}
    if arm in health.GROWN:
        equal, widths = ([int(width) for width in options["hidden_widths"].split(",")]
                         for options in (known["E"], found))
        found |= health.planned(health.spread_amounts(equal)[:health.BLOCKS], widths).options
    return found


def check_arguments(old_harness: Path, _folder: Path | None) -> None:
    """The finished indices, the new ones, the refusals and the submit script. Trains nothing."""
    harness, old = module(HARNESS, "harness_arguments"), module(old_harness, "harness_old")
    report("indices 0-688 are unchanged, names included", index_problems(harness, old))
    number = len(harness.followup_configurations())
    check("the last index is 770", number == INDICES, f"{number} indices")
    parsed = [harness.parse_arguments(["--followup-index", str(index), *ROOT]) for index in range(number)]
    report("indices 689-770 are the plan's", [
        f"{index}: option {name}" for index in range(FIRST, INDICES)
        for name, value in (planned_options(index, old) | {"followup_index": index}).items()
        if vars(parsed[index])[name] != value])
    arms = [(analysis.arm_of({"config": vars(arguments)}), arguments.seed) for arguments in parsed[FIRST:]]
    check("they are four arms of ten seeds, two repeats, and the arms again with the next ten seeds", arms == [
        *((arm, seed) for arm in analysis.ARMS for seed in range(10)), (None, 0), (None, 0),
        *((arm, seed) for arm in analysis.ARMS for seed in range(10, 20))])
    names = [harness.run_name(arguments) for arguments in parsed]
    check("the 82 new run names are new",
          len(set(names[FIRST:])) == INDICES - FIRST and not set(names[FIRST:]) & set(names[:FIRST]))
    refused = {
        "CIFAR-100 for a growing network": ["--followup-index", "0", "--cifar100", *ROOT],
        "CIFAR-100 for TINY's thin start": ["--followup-index", "623", "--cifar100", *ROOT],
        "CIFAR-100 for a copy of a growing run": ["--followup-index", "666", "--cifar100", *ROOT],
        "CIFAR-100 without its folder": ["--followup-index", "689"],
        "CIFAR-100 with a download": ["--followup-index", "689", *ROOT, "--download"],
    }
    report("options that do not belong together are refused",
           [name for name, options in refused.items() if not refusal(harness, options)])
    script = (HARNESS.parent / "run_followup.sbatch").read_text()
    stage, trial, rest, added = (index_list(ranges) for ranges in RANGES)
    check("the submit script names the runs and gives the folder", all(ranges in script for ranges in RANGES)
          and sorted(trial + rest) == [*stage, 729, 730] and [*stage, 729, 730, *added] == list(range(FIRST, INDICES))
          and '--cifar100-root "${CIFAR100_DATA_ROOT}"' in script)


# ---------------------------------------------------------------------------
# Finished kinds of runs
# ---------------------------------------------------------------------------


def check_old_copies(old_harness: Path, _folder: Path | None) -> None:
    """A copy of TINY's run with random channels is the old harness's, bit for bit."""
    small.SHORT.apply()
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        grown = cause.indexed(folder, small.grown_run(HARNESS, small.SHORT, folder=folder).record, cause.GROWN)
        cause.compared("Q: the old harness's run, every weight and record", cause.copy_of(grown, folder),
                       cause.copy_of(grown, folder, path=old_harness))


def check_trial(old_harness: Path, _folder: Path | None) -> None:
    """Indices 729 and 730 repeat the first nine epochs of the old harness's 508 and 609, on the same images."""
    for index, original in analysis.REPEATS.items():
        restarts = () if original == FINISHED["E"] else health.RESTARTS
        whole = blocks.watched(old_harness, [*FULL, "--followup-index", str(original)], restarts, FULL_BATCHES, SIDE)
        first = blocks.watched(HARNESS, [*FULL, *ROOT, "--followup-index", str(index)],
                               [epoch for epoch in restarts if epoch <= 9], FULL_BATCHES, SIDE)
        report(f"{index}: the runs finish", [run.error for run in (whole, first) if run.error])
        report(f"{index} repeats {original}", health.tiny.repeat_problems(
            first.record, whole.record, health.REPEAT_OPTIONS))
        check(f"{index}: every weight is {original}'s through epoch 9", len(first.states) == 10 and all(
            map(small.same_tensors, first.states, whole.states[:10])), f"{len(first.states)} states")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def read_alone(folder: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Images (number, row, column, colour; 0 to 255) and fine labels, by file: the first 1024 bytes of an image are
    the red values, row by row.
    """
    result = {}
    for name in ("train", "test"):
        content = pickle.loads((folder / "cifar-100-python" / name).read_bytes(), encoding="latin1")
        flat = content["data"]
        images = np.stack([flat[:, 1024 * colour:1024 * (colour + 1)].reshape(-1, 32, 32) for colour in range(3)], 3)
        result[name] = images, np.array(content["fine_labels"])
    return result


def reading_problems(harness: Any, folder: Path, expected: Mapping[str, tuple[np.ndarray, np.ndarray]]) -> list[str]:
    """Images and labels of the harness that are not those read here, or that are not normalised as the plan says."""
    data = harness.load_cifar100(harness.find_cifar100(str(folder)), torch.device("cpu"))
    mean, deviation = (np.array(values) for values in ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)))
    problems = []
    for name, (images, labels) in expected.items():
        found = data[f"{name}_x"].permute(0, 2, 3, 1).numpy()
        if found.shape != images.shape or found.dtype != np.float32:
            return [f"{name}: {found.shape}, {found.dtype}"]
        restored = 255 * (found * deviation + mean)
        if np.abs(restored - images).max() > 0.001:
            problems.append(f"{name}: other images, or another normalisation")
        if data[f"{name}_y"].dtype != torch.int64 or not np.array_equal(data[f"{name}_y"].numpy(), labels):
            problems.append(f"{name}: other labels")
    return problems


READING_FAULTS = {
    "coarse labels": (('batch[b"fine_labels"]', 'batch[b"coarse_labels"]'),),
    "the statistics of CIFAR-10": (("for values in (CIFAR100_MEAN, CIFAR100_STD))",
                                    "for values in (CIFAR10_MEAN, CIFAR10_STD))"),),
    "another order of rows and columns": ((
        'torch.from_numpy(np.asarray(batch[b"data"])).to(device).view(-1, 3, 32, 32)',
        'torch.from_numpy(np.asarray(batch[b"data"])).to(device).view(-1, 3, 32, 32).transpose(2, 3)'),),
}


def check_pairs(_old_harness: Path, _folder: Path | None) -> None:
    """Images that show their own number keep it as their label through shuffling and augmentation, and an epoch takes
    each once.
    """
    harness = module(HARNESS, "harness_pairs")
    labels = torch.arange(TRAIN_IMAGES)
    images = labels.float().view(-1, 1, 1, 1).expand(-1, 3, SIDE, SIDE)
    batches = list(harness.training_batches(
        {"train_x": images, "train_y": labels}, 16, torch.Generator().manual_seed(0)))
    check("every augmented training image keeps its label", len(batches) == TRAIN_IMAGES // 16 and all(
        torch.equal(inputs, found.float().view(-1, 1, 1, 1).expand_as(inputs)) for inputs, found in batches))
    check("an epoch takes every image once", torch.equal(
        torch.cat([found for _inputs, found in batches]).sort().values, labels.sort().values))


def check_data(_old_harness: Path, folder: Path | None) -> None:
    """The harness reads the published images and labels, and refuses other files."""
    if folder is None:
        raise ValueError("this part needs --cifar100")
    harness, expected = module(HARNESS, "harness_data"), read_alone(folder)
    report("images and labels are those of another reading", reading_problems(harness, folder, expected))
    sizes = {name: (len(images), set(np.bincount(labels, minlength=CLASSES))) for name, (images, labels)
             in expected.items()}
    check("500 training and 100 test images per class", sizes == {"train": (50_000, {500}), "test": (10_000, {100})},
          str(sizes))
    pixels = expected["train"][0].reshape(-1, 3) / 255
    found = [tuple(np.round(value, 4)) for value in (pixels.mean(axis=0), pixels.std(axis=0))]
    check("mean and deviation are those of the training images",
          found == [harness.CIFAR100_MEAN, harness.CIFAR100_STD], str(found))
    check("the analysis reads the same labels", np.array_equal(analysis.label_file(folder), expected["test"][1]))
    with tempfile.TemporaryDirectory() as temporary:
        other = Path(temporary)
        for name, edits in READING_FAULTS.items():
            faulty = module(cause.edited(other, edits), f"harness_{abs(hash(name))}")
            check(f"caught: {name}", bool(reading_problems(faulty, folder, expected)))
        (other / "cifar-100-python").mkdir()
        (other / "cifar-100-python/train").write_bytes(b"other content")
        for error, when in ((ValueError, "another file"), (FileNotFoundError, "a missing file")):
            if error is FileNotFoundError:
                (other / "cifar-100-python/train").unlink()
            try:
                harness.find_cifar100(str(other))
                check(f"{when} is refused", False)
            except error as raised:
                check(f"{when} is refused", True, str(raised)[:60])
    with tempfile.TemporaryDirectory() as temporary:
        other = Path(temporary) / "cifar-100-python"
        other.mkdir()
        (other / "train").symlink_to(folder.resolve() / "cifar-100-python/train")
        (other / "test").write_bytes(b"other content")
        try:
            harness.find_cifar100(temporary)
            check("another test file beside the right training file is refused", False)
        except ValueError as raised:
            check("another test file beside the right training file is refused", "/test: checksum" in str(raised))
    toy = toy_on_files(folder)
    check("a toy network trains on a few of the images", toy["status"] == "done" and toy["dataset"] == health.DATASET
          and toy["final_parameters"] == toy["initial_parameters"], str(toy.get("error")))


def toy_on_files(folder: Path) -> dict[str, Any]:
    """The record of a network with a few channels, trained for three epochs of two steps on 800 images of the files."""
    harness = module(HARNESS, "harness_toy")
    load = harness.load_cifar100

    def few(*arguments: Any) -> dict[str, torch.Tensor]:
        return {name: value[:TRAIN_IMAGES if name.startswith("train") else TEST_IMAGES, ...]
                for name, value in load(*arguments).items()}

    harness.load_cifar100 = few
    record, error = branch_compare.run(harness, [
        *small.SMALL, *small.OLD_KINDS["fixed widths"], "--epochs", "3", "--cifar100", "--cifar100-root", str(folder)])
    return record | {"error": error}


# ---------------------------------------------------------------------------
# The arms at their real widths
# ---------------------------------------------------------------------------


def hundred_classes() -> dict[str, torch.Tensor]:
    """Small random images with 100 classes, in the layout of ``load_cifar100``."""
    generator = torch.Generator().manual_seed(0)
    patterns = torch.randn(CLASSES, 3, SIDE, SIDE, generator=generator)
    data = {}
    for name, number in (("train", TRAIN_IMAGES), ("test", TEST_IMAGES)):
        labels = torch.randint(0, CLASSES, (number,), generator=generator)
        data[f"{name}_x"] = 0.5 * patterns[labels] + torch.randn(number, 3, SIDE, SIDE, generator=generator)
        data[f"{name}_y"] = labels
    return data


class Run(NamedTuple):
    """A run of an arm on ``hundred_classes``."""

    watched: Watched
    #: The test outputs that it saved.
    outputs: np.ndarray | None
    #: A digest of every batch of augmented images and labels until the end of training, in order.
    batches: list[str]
    #: The name of the file with the outputs.
    file: str | None


def arm_run(arm: str, seed: int, path: Path = HARNESS) -> Run:
    """A run of an arm at its real widths, by its follow-up index."""
    index = (FIRST if seed < 10 else 731 - 10) + 10 * analysis.ARMS.index(arm) + seed
    return indexed_run(index, health.RESTARTS if arm in health.GROWN else (), path)


def indexed_run(index: int, restarts: Sequence[int], path: Path = HARNESS) -> Run:
    """The run of a follow-up index on ``hundred_classes``. ``restarts`` holds the epochs after which Adam must start
    again.
    """
    saved: list[np.ndarray] = []
    batches: list[str] = []
    #: The batches until the outputs are saved; the final ablation draws others.
    trained_on: list[str] = []
    files: list[str] = []

    def prepared(*options: Any) -> Any:
        harness = branch_compare.prepared(*options)
        save, draw = harness.save_test_outputs, harness.training_batches

        def recorded_save(model: Any, data: Any, batch_size: int, file: Path) -> None:
            save(model, data, batch_size, file)
            saved.append(np.load(file))
            trained_on.extend(batches)
            files.append(file.name)

        def recorded_batches(*drawn_from: Any, **others: Any) -> Any:
            for batch in draw(*drawn_from, **others):
                batches.append(harness.digest(batch))
                yield batch

        harness.find_cifar100 = lambda _root: Path(".")
        harness.load_cifar100 = lambda _directory, _device: hundred_classes()
        harness.save_test_outputs, harness.training_batches = recorded_save, recorded_batches
        return harness

    with mock.patch.object(blocks, "prepared", prepared):
        result = blocks.watched(path, [*WIDE, *ROOT, "--followup-index", str(index)], restarts, FULL_BATCHES, SIDE)
    return Run(result, saved[0] if saved else None, trained_on, files[0] if files else None)


def known_run(arm: str, seed: int) -> Watched:
    """The run of a finished arm on ten classes, with the widths of a seed (of seeds 0-9)."""
    return blocks.watched(HARNESS, [*WIDE, "--followup-index", str(FINISHED[arm] + seed % 10)],
                          health.RESTARTS if arm in health.GROWN else (), FULL_BATCHES, SIDE)


def together(calls: Mapping[Any, tuple[Any, ...]]) -> dict[Any, Any]:
    """The results of some calls (a function of this file and its arguments), by name, made ``WORKERS`` at a time."""
    with ProcessPoolExecutor(WORKERS, multiprocessing.get_context("spawn")) as pool:
        waiting = {name: pool.submit(*call) for name, call in calls.items()}
        return {name: result.result() for name, result in waiting.items()}


def growing_start(seed: int) -> dict[str, torch.Tensor]:
    """The tensors that the grown arms copy, from the growing network with 100 outputs, which this function builds."""
    harness = module(HARNESS, "harness_growing")
    torch.manual_seed(seed)
    network = harness.build_model("resnet18", torch.device("cpu"), None, CLASSES)
    return {name: network.state_dict()[name].clone() for name in COPIED}


def final_numbers(run: Run) -> list[str]:
    """Saved outputs, or numbers on the plain training images, that the final weights do not give."""
    record, state = run.watched.record, run.watched.states[-1]
    network = module(HARNESS, "harness_final").build_model(
        "resnet18", torch.device("cpu"), tuple(record["hidden_widths"]), CLASSES)
    network.load_state_dict(state)
    network.eval()
    data, problems = hundred_classes(), []
    with torch.no_grad():
        outputs, trained = network(data["test_x"]).numpy(), network(data["train_x"])
    if run.outputs is None or not np.allclose(outputs, run.outputs, rtol=0, atol=1e-4):
        problems.append("other test outputs than the final network's")
    loss = F.cross_entropy(trained, data["train_y"]).item()
    accuracy = (trained.argmax(1) == data["train_y"]).float().mean().item()
    if abs(loss - record["final_train"]["loss"]) > 1e-4 or abs(accuracy - record["final_train"]["accuracy"]) > 1e-6:
        problems.append("other numbers on the plain training images than the final network's")
    return problems


def arm_problems(arm: str, seed: int, run: Run, known: Mapping[str, Watched], others: Sequence[Run]) -> list[str]:
    """What the health check, ``watched`` and the final weights say against a run.

    These runs see a few batches of noise, so they need not learn.
    """
    if run.watched.error:
        return [run.watched.error, *run.watched.problems]
    finished = {name: {seed % 10: watched.record} for name, watched in known.items()}
    record = run.watched.record
    with tempfile.TemporaryDirectory() as temporary, mock.patch.multiple(
            health, OUTPUT_SHAPE=(TEST_IMAGES, CLASSES), TRAINING_IMAGES=TRAIN_IMAGES):
        folder = Path(temporary)
        if run.outputs is not None:
            # Under the name that the harness gave it, not the one that the record says.
            np.save(folder / run.file, run.outputs)
        problems = health.arm_problems(record, arm, finished, [other.watched.record for other in others], folder,
                                       hundred_classes()["test_y"].numpy())
    problems = [problem for problem in problems if not any(noise in problem for noise in UNTRAINED_HERE)]
    return problems + run.watched.problems + final_numbers(run)


def moved(one: Watched, other: Watched) -> list[str]:
    """The tensors that differ between the starts of two runs."""
    first, second = one.states[0], other.states[0]
    return sorted(name for name in first.keys() | second.keys()
                  if name not in first or name not in second or not torch.equal(first[name], second[name]))


def check_seed(seed: int, _old_harness: Path, _folder: Path | None) -> None:
    """The four arms of a seed: healthy, on the same images, and started and opened as planned."""
    results = together({(True, arm): (known_run, arm, seed) for arm in FINISHED}
                       | {(False, arm): (arm_run, arm, seed) for arm in analysis.ARMS})
    known = {arm: results[True, arm] for arm in FINISHED}
    runs = {arm: results[False, arm] for arm in analysis.ARMS}
    report(f"seed {seed}: the runs on ten classes finish", [run.error for run in known.values() if run.error])
    for arm, run in runs.items():
        others = [other for name, other in runs.items() if name != arm]
        report(f"seed {seed}: {arm} is healthy", arm_problems(arm, seed, run, known, others))
    check(f"seed {seed}: the four arms see the same augmented images and labels, in the same order", all(
        run.batches == runs["E"].batches for run in runs.values()) and len(set(runs["E"].batches)) >= (
            FULL_EPOCHS * FULL_BATCHES), f"{len(runs['E'].batches)} batches")
    for grown, whole in (("BW", "E"), ("RB", "R")):
        found = moved(runs[grown].watched, runs[whole].watched)
        check(f"seed {seed}: {grown} starts from {whole}'s tensors but for the five that are copied",
              found == sorted(COPIED), str(found))
    for arm, watched in known.items():
        found = moved(runs[arm].watched, watched)
        if seed < 10:
            check(f"seed {seed}: {arm} starts like on ten classes but for the last layer and what is drawn after it",
                  found == AFTER_CLASSES, str(found))
        else:
            weights = [name for name, tensor in runs[arm].watched.states[0].items() if tensor.dim() > 1]
            check(f"seed {seed}: {arm} shares no starting weights with the run of seed {seed % 10}",
                  set(weights) <= set(found), str(sorted(set(weights) - set(found))))
    start = growing_start(seed)
    check(f"seed {seed}: the copied tensors are the growing network's", all(
        torch.equal(runs[arm].watched.states[0][name], tensor) for arm in health.GROWN
        for name, tensor in start.items()))
    first = health.spread_amounts(runs["E"].watched.record["hidden_widths"])[:health.BLOCKS]
    for arm in health.GROWN:
        plan = health.planned(first, runs[arm].watched.record["hidden_widths"])
        expected = [[sum(amount for block, amount, date in zip(plan.blocks, plan.amounts, plan.dates)
                         if block == number and date < epoch) for number in range(health.BLOCKS)]
                    for epoch in (1, *range(1, FULL_EPOCHS + 1))]
        check(f"seed {seed}: {arm} has the planned channels open in every epoch",
              runs[arm].watched.open_channels == expected)
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        for run in runs.values():
            np.save(folder / run.watched.record["test_outputs"], run.outputs)
        records = {arm: dict.fromkeys(range(10), run.watched.record) for arm, run in runs.items()}
        text = analysis.report(analysis.analyse(records, folder, hundred_classes()["test_y"].numpy()))
        check(f"seed {seed}: the analysis reads the records", "widths:" in text and "growing:" in text)


# ---------------------------------------------------------------------------
# Faults
# ---------------------------------------------------------------------------

OPEN = "    gate[:, first:last] = 1.0\n"
DATED = "                openings.setdefault(date, []).append(event)\n"
SAVED = "    model.eval()\n    outputs = torch.cat("
BATCHES = 'for inputs in data["test_x"].split(batch_size)'
CLOSE = blocks.CLOSE
FAULTS: dict[str, dict[str, tuple[str, Fault]]] = {
    "faults-data": {
        "ten outputs in the network whose start is copied": ("RB", Fault(
            (("growing = build_model(name, device, None, classes)", "growing = build_model(name, device)"),),
            "no counterpart of post_net.4.weight")),
        "no record of the data set": ("E", Fault((('            payload["dataset"] = {', "            _unused = {"),),
                                                 "dataset: unreadable")),
        "other training images": ("RB", Fault((("        generator.manual_seed(arguments.seed)\n",
                                                "        generator.manual_seed(arguments.seed + 1)\n"),),
                                              "data order: not that of index")),
    },
    "faults-numbers": {
        "outputs in training mode": ("E", Fault(((SAVED, SAVED.replace("eval", "train")),),
                                                "do not give the recorded loss")),
        "outputs with fewer digits": ("E", Fault((("np.save(handle, outputs.numpy())",
                                                   "np.save(handle, outputs.numpy().astype(np.float16))"),),
                                                 "float16")),
        "the test images in place of the training images": ("E", Fault(
            (('{"test_x": data["train_x"], "test_y": data["train_y"]}', "data"),),
            "other numbers on the plain training images")),
    },
    "faults-files": {
        "batches of outputs in another order": ("E", Fault(
            ((BATCHES + "]", BATCHES + "[::-1]]"),),
            "do not give the recorded loss")),
        "one file name for every run": ("E", Fault(
            (('output_dir / payload["test_outputs"])', 'output_dir / "test_outputs.npy")'),), "no saved test outputs")),
        "a part of the training images": ("E", Fault(
            (('{"test_x": data["train_x"], "test_y": data["train_y"]}',
              '{"test_x": data["train_x"][:400], "test_y": data["train_y"][:400]}'),),
            "not every plain training image")),
    },
    "faults-openings": {
        "openings one epoch late": ("RB", Fault(((DATED, DATED.replace("(date,", "(date + 1,")),),
                                                "dates, blocks or amounts")),
        "channels that stay closed": ("RB", Fault(((OPEN, "    gate[:, first:last] = float(epoch == 0)\n"),),
                                                  "the channels that are open at the end")),
        "hidden channels of another size": ("BW", Fault(
            ((CLOSE, "        for block in model._growable_layers:\n"
                     "            block.second_layer.weight.data *= 1.01\n" + CLOSE),),
            "other weights than on CIFAR-10")),
    },
}


def check_faults(part: str, _old_harness: Path, _folder: Path | None) -> None:
    """Every faulty copy is caught, for the reason its fault causes. ``check_seed`` shows that the harness passes."""
    faults = FAULTS[part]
    with tempfile.TemporaryDirectory() as temporary:
        copies = {}
        for number, (name, (arm, fault)) in enumerate(faults.items()):
            folder = Path(temporary) / str(number)
            folder.mkdir()
            copies[name] = (arm_run, arm, 0, cause.edited(folder, fault.edits))
        results = together({arm: (known_run, arm, 0) for arm in FINISHED} | {None: (arm_run, "E", 0)} | copies)
    known = {arm: results[arm] for arm in FINISHED}
    for name, (arm, fault) in faults.items():
        others = [] if arm == "E" else [results[None]]
        cause.caught(name, fault, arm_problems(arm, 0, results[name], known, others))


def old_kinds(names: Sequence[str]) -> Callable[[Path, Path | None], None]:
    """The part that compares small runs of these finished kinds with the old harness's."""
    return lambda old_harness, _folder: cause.check_old_kinds(names, old_harness)


KINDS = tuple(small.OLD_KINDS)
PARTS: dict[str, Callable[[Path, Path | None], None]] = {
    "arguments": check_arguments, "old-choice": old_kinds(KINDS[:1]), "old-forced": old_kinds(KINDS[1:2]),
    "old-fixed": old_kinds(KINDS[2:]), "old-tiny": lambda old_harness, _folder: cause.check_old_grown(old_harness),
    "old-copies": check_old_copies, "trial": check_trial, "pairs": check_pairs, "data": check_data,
    **{f"seed{seed}": partial(check_seed, seed) for seed in (0, 5, 8, 10)},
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
    parser.add_argument("--old-harness", type=Path, required=True, help="cifar_growth.py of commit ed70e79e")
    parser.add_argument("--cifar100", type=Path, default=None, help="the folder that holds cifar-100-python")
    parsed = parser.parse_args()
    for name in PARTS if parsed.part is None else (parsed.part,):
        try:
            PARTS[name](parsed.old_harness, parsed.cifar100)
        except (Exception, SystemExit) as error:  # report and continue; the harness exits if it refuses options
            check(f"{name} raised", False, f"{type(error).__name__}: {error}")
            traceback.print_exc()
    passed = sum(ok for _name, ok in shared.results)
    sys.stderr.flush()
    print(f"\n{passed}/{len(shared.results)} checks passed", flush=True)
    return 0 if passed == len(shared.results) else 1


if __name__ == "__main__":
    sys.exit(main())
