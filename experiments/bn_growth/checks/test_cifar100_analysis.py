"""Tests of ``cifar100_analysis.py`` and ``cifar100_health.py`` on synthetic records. No model is built.

Usage::

    python -m pytest experiments/bn_growth/checks/test_cifar100_analysis.py

``cifar100_compare.py`` applies the same functions to the harness's own records, so that the layout assumed here cannot
drift from the real one.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import pickle
import re
import statistics
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cifar100_analysis as analysis  # noqa: E402
import cifar100_health as health  # noqa: E402
import test_early_blocks_analysis as blocks  # noqa: E402
import test_early_widening_analysis as widening  # noqa: E402
import test_tiny_widths_analysis as tiny  # noqa: E402
from branch_analysis import Estimate  # noqa: E402
from test_procedure_analysis import change, write  # noqa: E402
from test_width_analysis import UNIT_NOISE  # noqa: E402

ABOVE, BELOW, SMALL, UNDECIDED = analysis.ABOVE, analysis.BELOW, analysis.SMALL, analysis.UNDECIDED
SMALL_MEAN = "no gain of 0.4 or more on average"
#: Half-width of the 95% interval of ``UNIT_NOISE`` (t with 9 degrees of freedom).
UNIT_HALF_WIDTH = 2.262157 / math.sqrt(10)
ARMS = ("E", "BW", "R", "RB")
LEVELS = {"E": 70.0, "BW": 70.0, "R": 70.0, "RB": 70.0}
#: Follow-up indices of seed 0 and of seed 10, by arm.
FIRST_INDEX = {"E": (689, 731), "BW": (699, 741), "R": (709, 751), "RB": (719, 761)}
#: Test images of the synthetic runs, 70% of which are classified right, and the output of the chosen class.
IMAGES, RIGHT, CHOSEN = 200, 140, 3.0
LABELS = np.arange(IMAGES) % 100
#: RB's openings for seed 0, written out from the plan: block, first and last-plus-one channel, epoch.
RB_OPENINGS = [
    (0, 0, 11, 0), (1, 0, 23, 0), (2, 0, 23, 0), (3, 0, 32, 0), (4, 0, 11, 0), (5, 0, 23, 0), (6, 0, 23, 0),
    (7, 0, 32, 0), (0, 11, 132, 1), (1, 23, 103, 2), (2, 23, 63, 3), (3, 32, 52, 4), (4, 11, 132, 5), (5, 23, 83, 6),
    (6, 23, 53, 7), (7, 32, 47, 8)]
RB_OPTIONS = {
    "open_layers": "0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7",
    "open_amounts": "11,23,23,32,11,23,23,32,121,80,40,20,121,60,30,15",
    "open_epochs": "0,0,0,0,0,0,0,0,1,2,3,4,5,6,7,8", "open_dates": None, "open_start": "default",
    "start_from_growing": True, "restart_dates": "1,20"}


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("low", "high", "expected"), [
    (0.001, 0.1, ABOVE), (0.001, 0.9, ABOVE), (0.0, 0.399, SMALL), (-0.4, 0.0, SMALL), (-0.4, -0.001, BELOW),
    (0.0, 0.4, UNDECIDED), (-0.4, 0.9, UNDECIDED)])
def test_answers(low: float, high: float, expected: str) -> None:
    """The interval's ends decide: 0 is not above 0, and 0.4 is not below 0.4."""
    assert analysis.answer(Estimate((low + high) / 2, -9, 9, low, high, 0.5, 10)) == expected


def values(levels: Mapping[str, float], half_widths: Mapping[str, float] | None = None) -> dict[str, list[float]]:
    """Accuracies per arm and seed. An arm differs from one without noise with its half-width of the interval."""
    noise = {arm: width / UNIT_HALF_WIDTH for arm, width in (half_widths or {}).items()}
    return {arm: [level + 0.2 * seed + noise.get(arm, 0) * UNIT_NOISE[seed] for seed in range(10)]
            for arm, level in (LEVELS | levels).items()}


def test_contrasts_by_hand() -> None:
    """Every difference has the right arms and sign, and the mean is taken for each seed."""
    found = analysis.contrasts({"E": [1.0, 1.0], "BW": [2.0, 3.0], "R": [4.0, 4.0], "RB": [8.0, 5.0]})
    assert found == {"R - E": [3.0, 3.0], "RB - BW": [6.0, 2.0], "BW - E": [1.0, 2.0], "RB - R": [4.0, 1.0],
                     "mean of BW - E and RB - R": [2.5, 1.5]}


def test_every_combination_on_growing_is_read_as_planned() -> None:
    """All answers of the three contrasts: the first row of the plan's table that applies, and the control it names."""
    for equal, even, mean in itertools.product((ABOVE, BELOW, SMALL, UNDECIDED), repeat=3):
        row = analysis.growing_row({"BW - E": equal, "RB - R": even, "mean of BW - E and RB - R": mean})
        if ABOVE in (equal, even, mean):
            assert row["answer"] == ABOVE and row["reading"].startswith("growing with random channels helps")
            alone = ABOVE not in (equal, even)
            assert ("BW - E" in row["reading"], "RB - R" in row["reading"], "only the mean" in row["reading"]) == (
                equal == ABOVE, even == ABOVE, alone)
            assert ("ER" in row["next"], "RR" in row["next"]) == (equal == ABOVE or alone, even == ABOVE or alone)
        elif mean == UNDECIDED:
            assert row["answer"] == UNDECIDED and row["reading"].startswith("undecided")
            assert row["next"] == "no seeds are added; the user decides"
        else:
            assert row["answer"] == SMALL_MEAN and row["next"].startswith("stopping is recommended")
            assert ("can be missed" in row["next"]) == ((equal, even) != (BELOW, BELOW))
        harm = row["reading"].partition("; it costs accuracy ")[2]
        assert ("at equal shares" in harm, "at the even split" in harm, "on average" in harm) == (
            equal == BELOW, even == BELOW, mean == BELOW)


def test_growing_that_helps_at_one_width_and_harms_at_the_other() -> None:
    """The verdict is the plan's, and its sentence can be quoted alone."""
    row = analysis.growing_row({"BW - E": BELOW, "RB - R": ABOVE, "mean of BW - E and RB - R": BELOW})
    assert row["reading"] == ("growing with random channels helps on CIFAR-100 (at the even split, RB - R); it costs "
                              "accuracy at equal shares and on average")


def test_the_widths_are_read_as_the_plan_says() -> None:
    """The plan's table on the widths, written out."""
    assert analysis.WIDTHS_ROWS == {
        "above 0": ("the even split is better from the start, on both datasets",
                    "the user decides whether it is worth the extra computation, and whether better widths deserve a "
                    "plan"),
        "below 0": ("the gain of CIFAR-10 does not carry over", "equal shares stay the default"),
        "no gain of 0.4 or more": ("the even split is not better by 0.4 or more", "equal shares stay the default"),
        "undecided": ("undecided", "no seeds are added; the user decides")}


@pytest.mark.parametrize(("levels", "half_widths", "widths", "growing"), [
    ({}, {}, SMALL, SMALL_MEAN),
    ({"R": 70.3, "RB": 70.3}, {"R": 0.2, "RB": 0.2}, ABOVE, SMALL_MEAN),
    ({"R": 69.7, "RB": 69.7}, {"R": 0.2, "RB": 0.2}, BELOW, SMALL_MEAN),
    ({"R": 70.3, "RB": 70.3}, {"R": 0.35, "RB": 0.35}, UNDECIDED, SMALL_MEAN),
    ({"BW": 70.3}, {"BW": 0.2}, SMALL, ABOVE),
    ({"RB": 70.3}, {"RB": 0.2}, SMALL, ABOVE),
    # Neither width alone, but their mean: the noises of the two cancel.
    ({"BW": 70.3, "RB": 70.3}, {"BW": 0.5, "RB": -0.5}, SMALL, ABOVE),
    ({"BW": 70.3, "RB": 70.3}, {"BW": 0.35, "RB": 0.35}, SMALL, UNDECIDED),
    ({"BW": 69.5, "RB": 69.5}, {"BW": 0.2, "RB": 0.2}, SMALL, SMALL_MEAN),
])
def test_decisions(levels: Mapping[str, float], half_widths: Mapping[str, float], widths: str, growing: str) -> None:
    """Accuracies reach their rows. The widths are read from the networks trained from the start alone."""
    found = analysis.decide(values(levels, half_widths))
    assert (found["widths"]["answer"], found["growing"]["answer"]) == (widths, growing)
    assert found["widths"]["reading"], found["widths"]["next"]


@pytest.mark.parametrize(("arm", "level", "reading", "following", "answers"), [
    ("BW", 70.6, "(at equal shares, BW - E)", "the control ER, 10 runs each", (SMALL, BELOW, ABOVE, SMALL, ABOVE)),
    ("RB", 70.6, "(at the even split, RB - R)", "the control RR, 10 runs each", (SMALL, ABOVE, SMALL, ABOVE, ABOVE)),
    ("BW", 69.7, "it costs accuracy at equal shares and on average", "stopping is recommended",
     (SMALL, ABOVE, BELOW, SMALL, BELOW)),
    ("RB", 69.7, "it costs accuracy at the even split and on average", "stopping is recommended",
     (SMALL, BELOW, SMALL, BELOW, BELOW))])
def test_the_arm_that_differs_is_named(arm: str, level: float, reading: str, following: str,
                                       answers: tuple[str, ...]) -> None:
    """From accuracies to the sentence and to the answer of every contrast."""
    found = analysis.decide(values({arm: level}, {arm: 0.1}))
    assert found["growing"]["reading"].endswith(reading) and found["growing"]["next"].startswith(following)
    assert found["answers"] == dict(zip(
        ("R - E", "RB - BW", "BW - E", "RB - R", "mean of BW - E and RB - R"), answers, strict=True))


def test_the_widths_do_not_depend_on_the_grown_arms() -> None:
    """RB - BW has an answer, but the row of the widths is that of R - E."""
    found = analysis.decide(values({"RB": 72.0}))
    assert found["answers"]["RB - BW"] == ABOVE and found["widths"]["answer"] == SMALL


# ---------------------------------------------------------------------------
# Check of the spread
# ---------------------------------------------------------------------------


def test_the_check_of_the_spread_shows_no_result() -> None:
    """Two standard deviations, the same whatever the accuracies and the effects are, and no other number."""
    half_widths = {"R": 0.2, "RB": 0.1}
    plain, moved = (analysis.spread_report(values(levels, half_widths)) for levels in (
        {}, {"E": 60.0, "BW": 61.0, "R": 63.0, "RB": 50.0}))
    assert plain == moved
    # Noise of RB is half that of R: RB - R has half of R's, and the mean with BW - E a quarter.
    spread = 0.2 / UNIT_HALF_WIDTH
    assert re.findall(r"\d+\.\d+", plain) == [f"{spread:.3f}", f"{spread / 4:.3f}", "0.42"]
    assert plain.splitlines()[-1] == "none above 0.42: go on with these seeds" and "accuracy" not in plain


@pytest.mark.parametrize(("deviations", "wide"), [
    ({"R": 0.419}, []), ({"R": 0.421}, ["R - E"]), ({"R": 0.43, "RB": -0.43}, ["R - E", "mean of BW - E and RB - R"]),
    # BW and RB differ from E and R in the same way, so the mean is as noisy as each.
    ({"BW": 0.421, "RB": 0.421}, ["mean of BW - E and RB - R"]), ({"BW": 0.419, "RB": 0.419}, [])])
def test_who_is_asked(deviations: Mapping[str, float], wide: list[str]) -> None:
    """The user is asked if one of the two standard deviations is above 0.42 points."""
    ten = values({}, {arm: value * UNIT_HALF_WIDTH for arm, value in deviations.items()})
    assert analysis.spread_report(ten).splitlines()[-1] == (
        f"standard deviation above 0.42: {', '.join(wide)}: ask the user once about seeds 10-19" if wide
        else "none above 0.42: go on with these seeds")
    assert analysis.too_wide(ten) == wide
    twenty = {arm: per_seed * 2 for arm, per_seed in ten.items()}
    assert analysis.too_wide(twenty) == []
    assert analysis.spread_report(twenty).splitlines()[-1] == "seeds 10-19 are in: go on with the analysis"


# ---------------------------------------------------------------------------
# Saved outputs
# ---------------------------------------------------------------------------


def outputs_of(right: int = RIGHT, chosen: float = CHOSEN, images: int = IMAGES) -> np.ndarray:
    """Outputs of which ``right`` images are classified right, evenly over both halves: ``chosen`` for the class that
    is chosen, 0 for the others.
    """
    labels = np.arange(images) % 100
    # Every image and the next one, in the other half, are both right or both wrong.
    is_right = np.arange(images) // 2 < right // 2
    outputs = np.zeros((images, 100), dtype=np.float32)
    outputs[np.arange(images), np.where(is_right, labels, (labels + 1) % 100)] = chosen
    return outputs


def loss_by_hand(accuracy: float, chosen: float) -> float:
    """Mean cross-entropy of ``outputs_of``."""
    return math.log(math.exp(chosen) + 99) - accuracy * chosen


def test_loss_by_hand() -> None:
    """The mean loss of outputs, also after a factor and if exponentials would overflow."""
    found = analysis.output_losses(outputs_of(), LABELS)
    assert found.shape == (IMAGES,) and found.mean() == pytest.approx(loss_by_hand(0.7, 3.0), rel=1e-12)
    assert analysis.output_losses(outputs_of(), LABELS, 2.0).mean() == pytest.approx(loss_by_hand(0.7, 6.0), rel=1e-12)
    huge = analysis.output_losses(outputs_of(chosen=5000.0), LABELS)
    assert huge.mean() == pytest.approx(0.3 * 5000, rel=1e-6)


@pytest.mark.parametrize("chosen", [1.0, 3.0, 20.0])
def test_best_factor_by_hand(chosen: float) -> None:
    """The best network of this kind gives the chosen class the probability with which it is right."""
    best = math.log(0.7 / 0.3 * 99)
    assert analysis.best_factor(outputs_of(chosen=chosen), LABELS) == pytest.approx(best / chosen, rel=1e-6)
    corrected = analysis.corrected_loss(outputs_of(chosen=chosen), LABELS)
    assert corrected == pytest.approx(-0.7 * math.log(0.7) - 0.3 * math.log(0.3 / 99), rel=1e-9)


def test_each_half_is_read_with_the_factor_of_the_other() -> None:
    """If only one half of the images is classified right, the correction makes it worse, not better."""
    outputs = outputs_of(right=IMAGES)
    outputs[1::2] = np.roll(outputs[1::2], 1, axis=1)
    low, high = analysis.FACTORS
    always_wrong, always_right = math.log(math.exp(3 * low) + 99), math.log(math.exp(3 * high) + 99)
    # Factor fitted on the right half (the highest) and read on the wrong one, then the reverse (the lowest).
    expected = (always_right + always_wrong - 3 * low) / 2
    assert analysis.corrected_loss(outputs, LABELS) == pytest.approx(expected, rel=1e-6)


def label_folder(path: Path, monkeypatch: pytest.MonkeyPatch, content: bytes | None = None) -> Path:
    """A folder with a test file that has ``LABELS``, declared as the published one unless ``content`` replaces it."""
    folder = path / "cifar-100-python"
    folder.mkdir(parents=True)
    published = pickle.dumps({b"fine_labels": LABELS.tolist(), b"coarse_labels": [0] * IMAGES})
    (folder / "test").write_bytes(content or published)
    monkeypatch.setattr(analysis, "TEST_MD5", hashlib.md5(published).hexdigest())
    return path


def test_labels_are_the_fine_ones_of_the_published_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Another file is refused before it is unpickled."""
    assert (analysis.label_file(label_folder(tmp_path / "good", monkeypatch)) == LABELS).all()
    with pytest.raises(ValueError, match="not the published test file"):
        analysis.label_file(label_folder(tmp_path / "bad", monkeypatch, b"not a pickle"))


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def on_cifar100(run: dict[str, Any], arm: str, seed: int) -> dict[str, Any]:
    """A CIFAR-10 record as a run of an arm on CIFAR-100, whose saved outputs are ``outputs_of()``."""
    run = copy.deepcopy(run)
    index = FIRST_INDEX[arm][seed // 10] + seed % 10
    run["config"] |= tiny.UNUSED | {"followup_index": index, "seed": seed, "cifar100": True,
                                    "cifar100_root": "/scratch/someone/cifar100"}
    for name in ("initial_parameters", "final_parameters"):
        run[name] += 46_170
    for epoch in run["epochs"]:
        epoch["parameters"] += 46_170
    loss = loss_by_hand(RIGHT / IMAGES, CHOSEN)
    run["epochs"][-1]["test_loss"] = loss
    for record in (run["final_test"], run["final_ablation"]["reference"], run["final_ablation"]["check"]):
        record["loss"] = loss
    return run | {
        "run": f"run {index}", "data_order": [f"{seed} {epoch}" for epoch in range(50)],
        "initial_test": {"loss": 4.0 + index / 1000, "accuracy": 0.01},
        "dataset": {"name": "CIFAR-100", "classes": 100, "md5": {
            "train": "16019d7e3df5f24257cddd939b257f8d", "test": "f0ef6b0ae62326f3e7ffdfab6717acfc"}},
        "final_train": {"loss": 0.4, "accuracy": 0.875, "images": 50_000},
        "test_outputs": f"run {index}_test_outputs.npy"}


def even_split_grown(seed: int, accuracy: float) -> dict[str, Any]:
    """RB with 10 outputs: the network of R with RB's openings, written out above."""
    network = tiny.fixed_width("R", seed)
    run = widening.new("BW", seed, accuracy)
    run["config"] |= {"hidden_widths": network["config"]["hidden_widths"], **RB_OPTIONS}
    run |= {name: network[name] for name in ("hidden_widths", "initial_parameters", "final_parameters")}
    for epoch in run["epochs"]:
        epoch["parameters"] = network["final_parameters"]
    run["final_ablation"]["events"] = [
        {"events": [number], "recalibrated_accuracy": accuracy - 0.02 - 0.001 * number} for number in range(16)]
    blocks.reopened(run, RB_OPENINGS)
    run["final_ablation"]["groups"]["regrowths"]["events"] = list(range(8, 16))
    return widening.with_closed(run)


def new(arm: str, seed: int, accuracy: float = RIGHT / IMAGES) -> dict[str, Any]:
    """A new run. In these records every seed has the widths of seed 0."""
    builders = {"E": tiny.equal_shares, "BW": tiny.widened, "RB": even_split_grown,
                "R": lambda *of: tiny.fixed_width("R", *of)}
    return on_cifar100(builders[arm](seed % 10, accuracy), arm, seed)


def repeat(index: int) -> dict[str, Any]:
    """The first nine epochs of a finished CIFAR-10 run."""
    run = tiny.repeat({729: 654, 730: 655}[index])
    run["config"] |= {"followup_index": index, "replicate_tag": 3, "cifar100": False, "cifar100_root": None}
    return run


def save(folder: Path, runs: list[dict[str, Any]]) -> Path:
    """Write records and the outputs that they name."""
    write(folder, runs)
    for run in runs:
        if "test_outputs" in run:
            np.save(folder / run["test_outputs"], outputs_of())
    return folder


def stage(seeds: range, levels: Mapping[str, float] | None = None) -> list[dict[str, Any]]:
    """Every arm's runs, whose accuracies are those of the saved outputs unless ``levels`` gives others, in points."""
    return [new(arm, seed, (levels[arm] + 0.1 * (seed % 5)) / 100 if levels else RIGHT / IMAGES)
            for arm in ARMS for seed in seeds]


@pytest.mark.parametrize(("index", "seed", "arm"), [
    (689, 0, "E"), (698, 9, "E"), (699, 0, "BW"), (718, 9, "R"), (719, 0, "RB"), (728, 9, "RB"), (731, 10, "E"),
    (741, 10, "BW"), (760, 19, "R"), (770, 19, "RB"), (729, 0, None), (730, 0, None), (690, 0, None), (731, 0, None),
    (508, 0, None)])
def test_arms_from_index_and_seed(index: int, seed: int, arm: str | None) -> None:
    """Each index belongs to one arm and seed; the repeats belong to none."""
    assert analysis.arm_of({"config": {"followup_index": index, "seed": seed}}) == arm


def test_seeds_are_ten_or_twenty() -> None:
    """All arms have the same seeds: 0-9, or 0-19."""
    def runs(count: int, **others: int) -> dict[str, dict[int, Any]]:
        return {arm: dict.fromkeys(range(others.get(arm, count)), {}) for arm in ARMS}

    assert analysis.seeds_of(runs(10)) == list(range(10)) and analysis.seeds_of(runs(20)) == list(range(20))
    for wrong in (runs(9), runs(15), runs(10, RB=9), runs(20, E=10), runs(0)):
        with pytest.raises(ValueError, match="do not have seeds 0-9, or 0-19"):
            analysis.seeds_of(wrong)


def test_analysis_from_the_command_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                        capsys: pytest.CaptureFixture[str]) -> None:
    """The spread shows nothing else; the analysis reads every arm and says what stands beside the verdicts."""
    levels = {"E": 70.0, "BW": 70.5, "R": 71.0, "RB": 71.3}
    folder, labels = save(tmp_path / "runs", stage(range(10), levels)), label_folder(tmp_path / "data", monkeypatch)
    write(tmp_path / "short", [repeat(729), repeat(730)])
    for path in (tmp_path / "short").glob("*.json"):
        path.rename(folder / path.name)
    assert analysis.main([str(folder), "--spread-only"]) == 0
    printed = capsys.readouterr().out
    assert printed == (f"{analysis.HEALTH_NOTE}\nstandard deviation between seeds, R - E: 0.000 points\nstandard "
                       "deviation between seeds, mean of BW - E and RB - R: 0.000 points\nnone above 0.42: go on with "
                       "these seeds\n")
    output = tmp_path / "result.json"
    assert analysis.main([str(folder), "--cifar100", str(labels), "--output", str(output)]) == 0
    printed, result = capsys.readouterr().out, json.loads(output.read_text())
    for question in ("widths", "growing"):
        row = result[question]
        assert f"\n{question}: {row['answer']}\n  reading: {row['reading']}\n  next: {row['next']}\n" in printed
    assert (result["widths"]["answer"], result["growing"]["answer"]) == (ABOVE, ABOVE)
    assert "(at equal shares, BW - E and at the even split, RB - R)" in result["growing"]["reading"]
    assert "control ER and RR, 10 runs each" in result["growing"]["next"]
    assert "2.8 times" in printed and printed.startswith(analysis.HEALTH_NOTE)
    primary = result["contrasts"]["final test accuracy, points"]
    assert {name: entry["estimate"]["mean"] for name, entry in primary.items()} == pytest.approx(
        {"R - E": 1.0, "RB - BW": 0.8, "BW - E": 0.5, "RB - R": 0.3, "mean of BW - E and RB - R": 0.4})
    assert result["values"]["final test accuracy, points"]["R"][:2] == pytest.approx([71.0, 71.1])
    assert result["values"]["accuracy on the plain training images, points"]["RB"] == [87.5] * 10
    corrected = result["values"]["final test loss, corrected for overconfidence"]["E"]
    assert corrected == pytest.approx([-0.7 * math.log(0.7) - 0.3 * math.log(0.3 / 99)] * 10)
    assert result["values"]["final test loss"]["BW"] == pytest.approx([loss_by_hand(0.7, 3.0)] * 10)
    whole, training = (next(found for name, found in result["values"].items() if name.startswith(start))
                       for start in ("minutes per run", "minutes of training"))
    assert whole["R"] == [30.0] * 10 and training["R"] == [50 * (60 + seed) / 60 for seed in range(10)]
    assert statistics.fmean(result["values"]["final test accuracy with recalibrated BatchNorm, points"]["E"]) == (
        pytest.approx(69.2))
    (folder / "707.json").unlink()
    for options in (["--spread-only"], ["--cifar100", str(labels)]):
        with pytest.raises(ValueError, match="do not have seeds"):
            analysis.main([str(folder), *options])
    write(tmp_path / "killed", [new("BW", 8) | {"status": "killed"}])
    (tmp_path / "killed/707.json").rename(folder / "707.json")
    with pytest.raises(ValueError, match="status killed"):
        analysis.main([str(folder), "--spread-only"])


def test_nothing_is_opened_before_the_user_was_asked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     capsys: pytest.CaptureFixture[str]) -> None:
    """With ten seeds and a large spread, both commands print the check of the spread alone, and an exit code that stops
    a chain of commands. The analysis goes on if it is told that the user was asked.
    """
    runs = stage(range(10))
    for run in runs:
        if analysis.arm_of(run) == "R":
            run["final_test"]["accuracy"] += 0.005 * UNIT_NOISE[run["config"]["seed"]]
    folder, labels = save(tmp_path / "runs", runs), label_folder(tmp_path / "data", monkeypatch)
    output = tmp_path / "result.json"
    options = ["--cifar100", str(labels), "--output", str(output)]
    printed = []
    for given in (["--spread-only"], options):
        assert analysis.main([str(folder), *given]) == 3
        printed.append(capsys.readouterr().out)
    assert printed[0] == printed[1] == (
        "health is not checked here: cifar100_health.py must have passed on exactly these files\n"
        "standard deviation between seeds, R - E: 0.500 points\n"
        "standard deviation between seeds, mean of BW - E and RB - R: 0.250 points\n"
        "standard deviation above 0.42: R - E: ask the user once about seeds 10-19\n")
    assert not output.exists()
    assert analysis.main([str(folder), *options, "--ten-seeds"]) == 0
    assert "\nstandard deviation above 0.42: R - E\n" in capsys.readouterr().out
    assert json.loads(output.read_text())["spreads"] == pytest.approx({"R - E": 0.5, "mean of BW - E and RB - R": 0.25})


#: Half-width of a 95% interval in standard errors, by number of seeds.
T_FACTORS = {10: 2.262157, 20: 2.093024}


@pytest.mark.parametrize("seeds", [10, 20])
def test_every_printed_number_by_hand(seeds: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                      capsys: pytest.CaptureFixture[str]) -> None:
    """Every arm and seed has its own numbers, so that no arm, seed, contrast or readout can stand for another. The
    spread is large: with ten seeds the analysis is told that the user was asked, and with twenty it does not ask.
    """
    draw = np.random.default_rng(0)
    runs, outputs = [], {}
    expected = {readout: {arm: [0.0] * seeds for arm in ARMS} for readout in range(7)}
    for arm in ARMS:
        for seed in range(seeds):
            run = new(arm, seed)
            test, recalibrated, train = (0.6 + 0.1 * draw.random(3)).tolist()
            right, chosen = 100 + 2 * int(draw.integers(0, 40)), float(draw.integers(20, 90)) / 10
            run["final_test"] = {"loss": loss_by_hand(right / IMAGES, chosen), "accuracy": test}
            run["final_ablation"]["reference"]["recalibrated_accuracy"] = recalibrated
            run["final_train"]["accuracy"], run["seconds"] = train, 1000 + 1000 * draw.random()
            for epoch in run["epochs"]:
                epoch["seconds"] = 30 * draw.random()
            runs.append(run)
            outputs[run["test_outputs"]] = outputs_of(right=right, chosen=chosen)
            share = right / IMAGES
            for readout, value in enumerate((
                    100 * test, 100 * recalibrated, 100 * train, run["final_test"]["loss"],
                    -share * math.log(share) - (1 - share) * math.log((1 - share) / 99),
                    sum(epoch["seconds"] for epoch in run["epochs"]) / 60, run["seconds"] / 60)):
                expected[readout][arm][seed] = value
    folder, labels = write(tmp_path / "runs", runs), label_folder(tmp_path / "data", monkeypatch)
    for name, array in outputs.items():
        np.save(folder / name, array)
    options = [str(folder), "--cifar100", str(labels)]
    assert analysis.main([*options, *["--ten-seeds"] * (seeds == 10)]) == 0
    printed = capsys.readouterr().out
    sections = printed.split("\n\n")
    titles = ("final test accuracy, points", "final test accuracy with recalibrated BatchNorm, points",
              "accuracy on the plain training images, points", "final test loss",
              "final test loss, corrected for overconfidence", "minutes of training per run",
              "minutes per run, with the measurements at the end (more of them for the grown arms)")
    assert f"\nseeds 0-{seeds - 1}, final test accuracy, points\n" in printed
    for title, by_arm in zip(titles, expected.values(), strict=True):
        arms = {arm: np.array(found) for arm, found in by_arm.items()}
        lines = [title]
        growing = (arms["BW"] - arms["E"], arms["RB"] - arms["R"])
        for name, found in (("R - E", arms["R"] - arms["E"]), ("RB - BW", arms["RB"] - arms["BW"]),
                            ("BW - E", growing[0]), ("RB - R", growing[1]),
                            ("mean of BW - E and RB - R", (growing[0] + growing[1]) / 2)):
            mean, deviation = found.mean(), found.std(ddof=1)
            half = T_FACTORS[seeds] * deviation / math.sqrt(seeds)
            lines.append(f"  {name}: {mean:+.4f} [{mean - half:+.4f}, {mean + half:+.4f}], SD {deviation:.4f}")
        lines.append("  means: " + ", ".join(f"{arm} {found.mean():.4f}" for arm, found in arms.items()))
        assert same_lines(next(text for text in sections if text.startswith(title + "\n")), "\n".join(lines)), title
    # The verdicts stand on the same numbers, whose section was compared above.
    section = next(text for text in sections if text.startswith(titles[0] + "\n"))
    intervals = dict(line.strip().split(": ", 1) for line in section.splitlines()[1:6])
    found = {name: (label, text) for name, label, text in re.findall(
        r"^  (.+): (above 0|below 0|no gain of 0.4 or more|undecided) \((.+)\)$", printed, re.M)}
    assert found == {name: (label_of(text), text) for name, text in intervals.items() if name != "RB - BW"}
    assert f"beside the widths, no verdict: RB - BW {intervals['RB - BW']}\n" in printed
    assert "\nstandard deviation above 0.42: R - E, mean of BW - E and RB - R\n" in printed
    assert sections[-1].strip() == "\n".join(["final test accuracy, points, by seed"] + [
        f"  {arm}: " + " ".join(f"{value:.2f}" for value in expected[0][arm]) for arm in ARMS])


def test_ten_seeds_are_not_said_of_twenty(tmp_path: Path) -> None:
    """The user cannot have gone on with ten if the others are in the folder."""
    folder = write(tmp_path / "runs", stage(range(20)))
    with pytest.raises(SystemExit):
        analysis.main([str(folder), "--cifar100", str(tmp_path), "--ten-seeds"])


def label_of(text: str) -> str:
    """The answer that follows from a printed interval."""
    low, high = (float(value) for value in re.search(r"\[(.+), (.+)\]", text).groups())
    if low > 0 or high < 0:
        return ABOVE if low > 0 else BELOW
    return SMALL if high < 0.4 else UNDECIDED


def same_lines(found: str, expected: str) -> bool:
    """The same text, with numbers that agree to one unit of their last digit."""
    number = r"[+-]?\d+\.\d+"
    return re.sub(number, "#", found) == re.sub(number, "#", expected) and [
        float(value) for value in re.findall(number, found)] == pytest.approx(
            [float(value) for value in re.findall(number, expected)], abs=1.01e-4)


@pytest.mark.parametrize("options", [[], ["--spread-only", "--cifar100", "x"], ["--spread-only", "--output", "x"],
                                     ["--spread-only", "--ten-seeds"]])
def test_options_that_do_not_fit(options: list[str], tmp_path: Path) -> None:
    """The analysis needs the labels, and the check of the spread takes nothing else."""
    with pytest.raises(SystemExit):
        analysis.main([str(tmp_path), *options])


def test_twenty_seeds_are_one_sample() -> None:
    """With seeds 10-19, every interval is that of twenty seeds: here the first ten alone say the opposite."""
    runs = {arm: {seed: new(arm, seed, 0.7 + (0.005 if seed < 10 else -0.02) * (arm in ("R", "BW")))
                  for seed in range(20)} for arm in ARMS}
    found = analysis.accuracies(runs)
    assert all(len(per_seed) == 20 for per_seed in found.values())
    first = analysis.decide({arm: per_seed[:10] for arm, per_seed in found.items()})["answers"]
    everything = analysis.decide(found)["answers"]
    assert (first["R - E"], everything["R - E"]) == (first["BW - E"], everything["BW - E"]) == (ABOVE, BELOW)


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


FINISHED = {"E": {seed: tiny.equal_shares(seed) for seed in range(10)},
            "BW": {seed: tiny.widened(seed) for seed in range(10)},
            "R": {seed: tiny.fixed_width("R", seed) for seed in range(10)}}


@pytest.fixture(autouse=True)
def small_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    """The synthetic runs have fewer test images."""
    monkeypatch.setattr(health, "OUTPUT_SHAPE", (IMAGES, 100))


def problems_of(run: dict[str, Any], folder: Path, others: list[dict[str, Any]] | None = None, log: str | None = "",
                outputs: np.ndarray | None = None) -> list[str]:
    """What the health check finds in a run, next to healthy runs of its seed unless others are given."""
    seed = run["config"]["seed"]
    if others is None:
        others = [new(arm, seed) for arm in ARMS]
    name = f"run {run['config']['followup_index']}_test_outputs.npy"
    np.save(folder / name, outputs_of() if outputs is None else outputs)
    return health.run_problems(run, log, copy.deepcopy(FINISHED), others, folder, LABELS)


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("seed", [0, 7, 10, 19])
def test_healthy_runs_pass(arm: str, seed: int, tmp_path: Path) -> None:
    """A run as planned has no problem."""
    assert problems_of(new(arm, seed), tmp_path) == []


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("seed", [3, 13])
def test_each_seed_has_its_own_widths(arm: str, seed: int, tmp_path: Path) -> None:
    """A run is compared with the finished run of its own seed, or of the seed whose widths it has."""
    np.save(tmp_path / new(arm, seed)["test_outputs"], outputs_of())
    for changed, wrong in ((seed % 10, True), (0, False), (4, False)):
        finished = copy.deepcopy(FINISHED)
        for of_arm in ("E", "BW", "R"):
            finished[of_arm][changed]["hidden_widths"][3] += 1
        problems = health.run_problems(new(arm, seed), "", finished, [], tmp_path, LABELS)
        assert any("widths" in problem for problem in problems) == wrong, (changed, problems)


def test_plans_by_hand() -> None:
    """The openings derived from the widths are those written out: RB's above, BW's in its own test."""
    even = health.planned(tiny.START, tiny.EVEN)
    assert [(block, *channels, date) for block, channels, date in zip(even.blocks, even.ranges(), even.dates)
            ] == RB_OPENINGS and even.options == RB_OPTIONS
    equal = health.planned(tiny.START, tiny.EQUAL)
    assert [(block, *channels, date) for block, channels, date in zip(equal.blocks, equal.ranges(), equal.dates)
            ] == widening.OPENINGS["BW"]
    assert health.MORE_PARAMETERS == 46_170


@pytest.mark.parametrize("seed", [0, 7])
def test_second_blocks_may_start_otherwise_than_on_cifar10(seed: int, tmp_path: Path) -> None:
    """Their weights are drawn after the last layer, whose size is another; ``RB`` has no finished run to compare."""
    run = new("BW", seed)
    run["growth"][5]["channels_installed"]["fan_out_new"] *= 1.01
    assert problems_of(run, tmp_path) == []
    run["growth"][1]["channels_installed"]["fan_out_new"] *= 1.01
    assert problems_of(run, tmp_path) == ["hidden channels that start with other weights than on CIFAR-10"]


def zeroed(run: dict[str, Any]) -> None:
    """Channels that open with outgoing weights 0."""
    for event in run["growth"]:
        event["channels_installed"]["fan_out_new"] = 0.0


def at_chance(run: dict[str, Any]) -> None:
    """A network that chooses one class for every image, everywhere and always."""
    for epoch in run["epochs"]:
        epoch["test_accuracy"] = 0.01
    for record in (run["final_test"], run["final_ablation"]["reference"], run["final_ablation"]["check"],
                   run["final_train"]):
        record["accuracy"] = 0.01
    run["final_ablation"]["reference"]["recalibrated_accuracy"] = 0.01


def one_channel_late(run: dict[str, Any]) -> None:
    """RB's first block opens a channel less at the start and one more later."""
    for number, (first, last) in ((0, (0, 10)), (8, (10, 132))):
        run["growth"][number] |= {"channel_range": [first, last], "added_neurons": last - first}


@pytest.mark.parametrize(("arm", "fault", "found"), [
    ("E", change("status", "killed"), "status killed"),
    ("E", change("config/cifar100", False), "option cifar100"),
    ("E", change("config/adam_lr", 1e-2), "option adam_lr"),
    ("E", change("config/open_layers", "0"), "option open_layers"),
    ("E", change("config/restart_dates", "1,20"), "option restart_dates"),
    ("RB", change("config/restart_dates", None), "option restart_dates"),
    ("RB", change("config/start_from_growing", False), "option start_from_growing"),
    ("RB", change("config/open_epochs", "0,0,0,0,0,0,0,0,2,3,4,5,6,7,8,9"), "option open_epochs"),
    ("BW", change("config/open_amounts", "1"), "option open_amounts"),
    ("E", change("dataset/classes", 10), "not the published CIFAR-100"),
    ("RB", change("dataset/md5/train", "x"), "not the published CIFAR-100"),
    ("R", lambda run: run.pop("dataset"), "dataset: unreadable"),
    ("R", change("hidden_widths", [11, 23, 45, 90] * 2), "widths"),
    ("RB", change("hidden_widths", [11, 23, 45, 90] * 2), "widths"),
    ("E", change("final_parameters", 5), "parameters"),
    ("BW", change("epochs/7/parameters", 5), "parameters"),
    ("R", change("growth", [{"rejected": False}]), "the network grew"),
    ("RB", one_channel_late, "dates, blocks or amounts"),
    ("RB", change("growth/9/epoch", 3), "dates, blocks or amounts"),
    ("RB", change("open_channels/0", 131), "open at the end"),
    ("BW", change("epochs/7/lr", 0.5), "learning rates"),
    ("RB", change("epochs/7/train_loss", None), "not finite"),
    ("E", change("epochs/-1/train_loss", 3.0), "did not fall"),
    ("E", change("data_order/3", "other"), "data order: not that of index 508"),
    ("RB", change("data_order/3", "other"), "data order: not that of index 699"),
    ("RB", change("started_from_growing", []), "other copied tensors"),
    ("RB", zeroed, "other outgoing weights than default"),
    ("RB", change("growth/3/channels_installed/gain_new", 1.1), "another gain or bias"),
    ("RB", change("growth/12/channels_installed/fan_out_new", 0.41), "changed before they opened, events [12]"),
    ("BW", change("growth/2/channels_installed/fan_out_new", 0.69), "other weights than on CIFAR-10"),
    ("RB", change("growth/12/test_loss_after", 1 / 5), "default weights changed nothing"),
    ("RB", change("epochs/1/optimizer_steps", [780]), "Adam's steps"),
    ("RB", change("final_ablation/check/loss", 7.0), "changed the network"),
    ("E", change("final_ablation", {"error": "x"}), "no final ablation"),
    ("RB", change("final_ablation/groups", {}), "group of later channels"),
    ("BW", change("final_ablation/reference/recalibrated_accuracy", None), "not finite"),
    ("E", change("final_train/accuracy", None), "missing or not finite"),
    ("E", change("final_train/accuracy", 1.2), "impossible final numbers"),
    ("E", change("final_train/loss", 0.0), "impossible final numbers"),
    ("E", change("final_train/images", 10_000), "not every plain training image"),
    ("E", lambda run: run.pop("seconds"), "final numbers: unreadable"),
    ("RB", lambda run: run["epochs"][4].pop("seconds"), "final numbers: unreadable"),
    ("RB", change("epochs/4/seconds", None), "missing or not finite"),
    ("E", at_chance, "did not learn (test images)"),
    ("RB", at_chance, "did not learn (test images)"),
    ("R", change("final_train/accuracy", 0.01), "did not learn (plain training images)"),
    ("BW", change("final_ablation/reference/recalibrated_accuracy", 0.2), "did not learn (test images, recalibrated)"),
    ("R", change("initial_test", None), "no test before training"),
    ("BW", lambda run: run.pop("initial_test"), "no test before training"),
    ("RB", change("initial_test/loss", None), "no test before training"),
    ("E", change("open_channels", [1] * 8), "a run from the start that records open_channels"),
    ("R", change("started_from_growing", []), "a run from the start that records started_from_growing"),
    ("R", change("epochs/4/optimizer_steps", [780]), "a run from the start that records optimizer_steps"),
    ("R", lambda run: run.pop("final_train"), "final numbers: unreadable"),
    ("R", change("test_outputs", "missing.npy"), "no saved test outputs"),
    ("R", change("test_outputs", "../x.npy"), "no saved test outputs"),
    ("E", change("environment/host", "margpu020"), "ran on margpu020"),
    ("E", change("environment/gromo_sha", None), "no commit"),
    ("E", change("epochs", []), "epochs missing"),
])
def test_faults_are_found(arm: str, fault: Callable[[dict[str, Any]], None], found: str, tmp_path: Path) -> None:
    """Each fault in a record is reported."""
    run = new(arm, 0)
    fault(run)
    problems = problems_of(run, tmp_path)
    assert [problem for problem in problems if found in problem], problems


def test_faults_of_saved_outputs(tmp_path: Path) -> None:
    """Outputs of another network, of another size or type, or not finite."""
    run, not_finite = new("RB", 0), outputs_of()
    not_finite[3, 4] = np.nan
    for outputs, found in ((outputs_of(right=138), "recorded accuracy"), (outputs_of(right=138), "recorded loss"),
                           (outputs_of(chosen=3.001), "recorded loss"), (outputs_of(chosen=3.00015), "recorded loss"),
                           (outputs_of(images=100, right=70), "(100, 100)"),
                           (outputs_of().astype(np.float64), "float64"), (not_finite, "not finite"),
                           (outputs_of()[::-1].copy(), "recorded accuracy")):
        problems = problems_of(run, tmp_path, outputs=outputs)
        assert any(found in problem for problem in problems), (found, problems)
    assert problems_of(run, tmp_path, outputs=outputs_of(chosen=3.00002)) == []


@pytest.mark.parametrize("content", [
    b"", b"junk", b"\x93NUMPY\x01\x00", b"\x93NUMPY\x01\x00\x0c\x00{'descr': '<f\n", b"PK\x03\x04 cut short"])
def test_outputs_that_cannot_be_read_are_a_problem_of_their_run(content: bytes, tmp_path: Path) -> None:
    """They do not stop the check of the other runs."""
    np.save(tmp_path / new("R", 0)["test_outputs"], outputs_of())
    (tmp_path / new("R", 0)["test_outputs"]).write_bytes(content)
    problems = health.run_problems(new("R", 0), "", copy.deepcopy(FINISHED), [], tmp_path, LABELS)
    assert len(problems) == 1 and "saved test outputs that cannot be read" in problems[0], problems


@pytest.mark.parametrize("arm", ARMS)
def test_every_run_has_a_start_of_its_own(arm: str, tmp_path: Path) -> None:
    """A run with the start of another seed or arm is reported, with the index of the other run."""
    for other in (new(arm, 3), new("E" if arm != "E" else "R", 13)):
        run = new(arm, 13) | {"initial_test": dict(other["initial_test"])}
        assert problems_of(run, tmp_path, [other]) == [
            f"the first test of index {other['config']['followup_index']}"]


def test_seeds_must_differ_in_their_images(tmp_path: Path) -> None:
    """A run of seed 10 with the images of seed 0, which has the same widths, is reported; so is a lost log."""
    run = new("E", 10)
    run["data_order"] = new("E", 0)["data_order"]
    assert "data order: that of seed 0" in problems_of(run, tmp_path, [new("E", 0)])
    assert "no log" in problems_of(new("E", 0), tmp_path, log=None)
    assert "not a run of this stage" in problems_of(new("E", 0) | {"config": new("E", 0)["config"] | {
        "followup_index": 690}}, tmp_path)


@pytest.mark.parametrize("index", [729, 730])
def test_repeats(index: int, tmp_path: Path) -> None:
    """A repeat passes as it is, and any difference from the finished run is reported."""
    assert problems_of(repeat(index), tmp_path, []) == []
    for fault, found in (
            (change("epochs/4/train_loss", 0.123), "repeat: "), (change("data_order/2", "x"), "repeat: "),
            (change("status", "done"), "status done"), (change("config/cifar100", True), "option cifar100"),
            (change("config/seed", 1), "option seed"), (change("stopped_after_epoch", 8), "epochs")):
        run = repeat(index)
        fault(run)
        problems = problems_of(run, tmp_path, [])
        assert any(found in problem for problem in problems), (found, problems)


def test_health_from_the_command_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                      capsys: pytest.CaptureFixture[str]) -> None:
    """The stage passes; a missing run, a bad log, another commit or another version does not. No result shows."""
    runs, logs = save(tmp_path / "runs", [*stage(range(10)), repeat(729), repeat(730)]), tmp_path / "logs"
    logs.mkdir()
    for index in range(689, 731):
        (logs / f"bn-followup-1_{index}.err").write_text("")
    others = [tiny.fixed_width("P", seed) for seed in range(10)]
    finished = [write(tmp_path / name, records) for name, records in (
        ("fixed", list(FINISHED["E"].values())), ("widening", list(FINISHED["BW"].values())),
        ("tiny", [*FINISHED["R"].values(), *others]))]
    data = label_folder(tmp_path / "data", monkeypatch)
    options = [*map(str, (runs, logs, *finished, data)), "--expect"]
    code = health.main([*options, "689-730"])
    printed = capsys.readouterr().out
    assert code == 0, printed
    assert printed.count("PASS") == 42 and "accuracy" not in printed and "loss" not in printed
    assert "719 RB seed 0" in printed and "730 GPU check seed 0" in printed
    assert health.main([*options, "689-731"]) == 1
    assert "index 731: 0 runs, expected 1" in capsys.readouterr().out
    (logs / "bn-followup-1_700.err").write_text("cusolver error")
    assert health.main([*options, "689-730"]) == 1
    assert "700 BW seed 1 margpu030 FAIL" in capsys.readouterr().out
    (logs / "bn-followup-1_700.err").write_text("")
    (logs / "bn-followup-2_700.err").write_text("")
    assert health.main([*options, "689-730"]) == 1
    assert "2 logs, of which only one can be this run's" in capsys.readouterr().out
    (logs / "bn-followup-2_700.err").unlink()
    path = runs / "725.json"
    run = json.loads(path.read_text())
    for name, message in (("gromo_sha", "do not share one commit"), ("torch", "stop and decide")):
        path.write_text(json.dumps(run | {"environment": run["environment"] | {name: "other"}}))
        assert health.main([*options, "689-730"]) == 1
        assert message in capsys.readouterr().out
    assert health.main([str(logs), *options[1:], "689"]) == 2
    (tmp_path / "tiny/645.json").unlink()
    with pytest.raises(ValueError, match="R: seeds"):
        health.main([*options, "689-730"])
