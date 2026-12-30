"""Tests of ``cifar100_warmup_analysis.py`` and ``cifar100_warmup_health.py`` on synthetic records. No model is built.

Usage::

    python -m pytest experiments/bn_growth/checks/test_cifar100_warmup.py

``cifar100_warmup_compare.py`` applies the same functions to the harness's own records, so that the layout assumed here
cannot drift from the real one.
"""

from __future__ import annotations

import copy
import json
import math
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cifar100_warmup_analysis as analysis  # noqa: E402
import cifar100_warmup_health as health  # noqa: E402
import test_cifar100_analysis as stage  # noqa: E402
import test_cifar100_control as control  # noqa: E402
from test_cifar100_analysis import (CHOSEN, IMAGES, LABELS, label_folder, loss_by_hand, outputs_of,  # noqa: E402
                                    same_lines, save, small_outputs)  # noqa: F401
from test_procedure_analysis import change, write  # noqa: E402
from test_width_analysis import UNIT_NOISE  # noqa: E402

RECOMMENDED = "recommended: the same warm-up on equal shares (10 runs, about 4.3 GPU-hours)"
STOP = "stop testing growing as a way to higher accuracy at the even split"
NOT_EXCLUDED = f"{RECOMMENDED}; no advice to stop: 0.4 or more is not excluded"
AT_LEAST_HALF = "the warm-up brings back at least half of the gain, and growing is not shown to add anything"


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def values(brought: float, gain: float, half_width: float) -> dict[str, list[float]]:
    """Accuracies per arm and seed with these mean differences ``RW - R`` and ``RB - R``. Only RW has noise, which
    gives both of its differences this half-width of the interval.
    """
    levels = {"E": 70.2, "R": 68.9, "RR": 69.1, "RW": 68.9 + brought, "RB": 68.9 + gain}
    noise = {"RW": half_width / control.UNIT_HALF_WIDTH}
    return {arm: [level + 0.2 * seed + noise.get(arm, 0) * UNIT_NOISE[seed] for seed in range(10)]
            for arm, level in levels.items()}


def test_contrasts_by_hand() -> None:
    """Every difference has the right arms and sign, and the two parts add up to the gain."""
    found = analysis.contrasts({"E": [1.0, 1.0], "R": [2.0, 3.0], "RR": [4.0, 9.0], "RW": [8.0, 5.0],
                                "RB": [16.0, 10.0]})
    assert found == {"RB - RW": [8.0, 5.0], "RW - R": [6.0, 2.0], "RB - R": [14.0, 7.0], "RW - E": [7.0, 4.0],
                     "RW - RR": [4.0, -4.0]}


@pytest.mark.parametrize(("brought", "half_width", "reading", "following"), [
    (-0.31, 0.3, "this warm-up does not replace growing; this warm-up costs accuracy, so the case for growing does not "
                 "get stronger", "recommended: write up; another gentle start is the user's decision"),
    (-0.29, 0.3, "this warm-up does not replace growing",
     "recommended: write up; another gentle start is the user's decision"),
    (0.29, 0.3, "this warm-up does not replace growing",
     "recommended: write up; another gentle start is the user's decision"),
    (0.31, 0.3, "the warm-up brings back part of the gain, the grown network has more", RECOMMENDED),
    (1.29, 0.3, "the warm-up brings back part of the gain, the grown network has more", RECOMMENDED),
    (1.31, 0.3, AT_LEAST_HALF, NOT_EXCLUDED), (1.49, 0.3, AT_LEAST_HALF, NOT_EXCLUDED),
    (1.51, 0.3, AT_LEAST_HALF, f"{RECOMMENDED}, and {STOP}"), (1.89, 0.3, AT_LEAST_HALF, f"{RECOMMENDED}, and {STOP}"),
    (1.41, 0.6, AT_LEAST_HALF, NOT_EXCLUDED),
    (1.39, 0.6, "the warm-up helps; how much of the gain it brings back is open",
     f"{RECOMMENDED}; no advice to stop"),
    (1.91, 0.3, "the warm-up does better than growing", f"{RECOMMENDED}, and {STOP}"),
    (0.80, 0.9, "undecided", "the user decides")])
def test_the_rule(brought: float, half_width: float, reading: str, following: str) -> None:
    """The plan's table, written out, at both sides of every limit, for a gain of 1.6. E and RR have no say."""
    found = values(brought, 1.6, half_width)
    for others in ({}, {"E": [0.0] * 10, "RR": [100.0] * 10}):
        decided = analysis.decide(found | others)
        assert (decided["reading"], decided["next"]) == (reading, following)
    assert analysis.ROWS[decided["answer"]] == reading.split("; this warm-up costs")[0]


def test_other_runs_than_the_finished_ones_are_refused() -> None:
    """Above growing without being above R: the finished runs exclude it."""
    found = values(0.5, 0.0, 0.0)
    found["R"] = [value + noise for value, noise in zip(found["R"], UNIT_NOISE, strict=True)]
    with pytest.raises(ValueError, match="not the finished runs"):
        analysis.decide(found)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def rates_by_hand(rate: float, epoch: int) -> list[float]:
    """The first and last learning rate of an epoch (from 1) of 390 steps, with a warm-up over 1,950 steps."""
    if epoch > 5:
        return [rate, rate]
    return [rate * (390 * epoch - 389) / 1950, rate if epoch == 5 else rate * 390 * epoch / 1950]


def warm(seed: int) -> dict[str, Any]:
    """A warm-up run: the synthetic R of the seed with the warm-up's option and rates, and losses of its own."""
    run = stage.new("R", seed)
    run["config"] |= {"followup_index": 782 + seed, "warmup_epochs": 5}
    control.own_losses(run)
    for epoch in run["epochs"]:
        epoch["lr_used"] = rates_by_hand(epoch["lr"], epoch["epoch"])
    return run | {"run": f"warm {seed}", "test_outputs": f"warm {seed}_test_outputs.npy"}


FINISHED = control.finished_runs() | {"RR": {seed: control.control(seed) for seed in range(10)}}


def repeat() -> dict[str, Any]:
    """The first nine epochs of the finished run 709."""
    run = copy.deepcopy(FINISHED["R"][0])
    del run["final_ablation"]
    run["config"] |= {"followup_index": 792, "stop_after_epoch": 9, "warmup_epochs": None}
    return run | {"run": "repeat", "status": "stopped", "stopped_after_epoch": 9, "epochs": run["epochs"][:9],
                  "data_order": run["data_order"][:9], "final_train": {"loss": 9.0, "accuracy": 0.1, "images": 1},
                  "test_outputs": "repeat_test_outputs.npy", "final_test": {"loss": 9.0, "accuracy": 0.1}}


@pytest.mark.parametrize(("index", "seed", "arm"), [
    (782, 0, "RW"), (791, 9, "RW"), (792, 0, None), (783, 0, None), (709, 0, None), (781, 0, None)])
def test_arms_from_index_and_seed(index: int, seed: int, arm: str | None) -> None:
    """Only 782-791 are the new arm."""
    assert analysis.arm_of({"config": {"followup_index": index, "seed": seed}}) == arm


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

#: What is printed about the limits, for the widths of seed 0.
LIMITS = """limits:
  growing is RB's whole recipe: it also restarts Adam and has copied tensors, and RW does not
  one warm-up, not tuned; RB's opening rule was chosen in earlier runs
  if the warm-up helps, the reason stays open: smaller first steps, or 10% less learning rate in total
  RW - E is no fair comparison of widths: E has no warm-up, and RW's hidden layers compute 2.8 times as much as E's
  one network, one dataset, one optimizer, 50 epochs"""
READOUTS = control.READOUTS
ARMS = ("E", "R", "RR", "RW", "RB")
FOLDER_OF = {"RW": "warm", "RR": "control"}


def section(title: str, arms: Mapping[str, np.ndarray]) -> str:
    """The lines on every contrast, computed without the analysis."""
    lines = [title]
    for name, found in (("RB - RW", arms["RB"] - arms["RW"]), ("RW - R", arms["RW"] - arms["R"]),
                        ("RB - R", arms["RB"] - arms["R"]), ("RW - E", arms["RW"] - arms["E"]),
                        ("RW - RR", arms["RW"] - arms["RR"])):
        mean, deviation = found.mean(), found.std(ddof=1)
        half = 2.262157 * deviation / math.sqrt(10)
        lines.append(f"  {name}: {mean:+.4f} [{mean - half:+.4f}, {mean + half:+.4f}], SD {deviation:.4f}")
    lines.append("  means: " + ", ".join(f"{arm} {found.mean():.4f}" for arm, found in arms.items()))
    return "\n".join(lines)


def test_every_printed_number_by_hand(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                      capsys: pytest.CaptureFixture[str]) -> None:
    """Every arm, seed and epoch has its own numbers, so that none can stand for another, and each arm's saved outputs
    are looked for in its own folder. Only the final test accuracy, which the rule reads, has RB and RW above R.
    """
    draw = np.random.default_rng(1)
    expected = {name: {arm: np.zeros(10) for arm in ARMS} for name in READOUTS}
    along = {epoch: {arm: np.zeros(10) for arm in ARMS} for epoch in (1, 5, 10, 20, 30, 40, 50)}
    runs: dict[str, list[dict[str, Any]]] = {"warm": [repeat()], "control": [],
                                             "finished": list(copy.deepcopy(FINISHED["BW"]).values())}
    outputs: dict[str, dict[str, np.ndarray]] = {folder: {} for folder in runs}
    for arm in ARMS:
        for seed in range(10):
            run = warm(seed) if arm == "RW" else copy.deepcopy(FINISHED[arm][seed])
            test, recalibrated, train = (0.5 + 0.1 * draw.random(3)).tolist()
            test += {"RB": 0.3, "RW": 0.15}.get(arm, 0)
            if (arm, seed) == ("RW", 7):
                test = 0.2
            right, chosen = 100 + 2 * int(draw.integers(0, 40)), float(draw.integers(20, 90)) / 10
            share = right / IMAGES
            run["final_test"] = {"loss": loss_by_hand(share, chosen), "accuracy": test}
            run["final_ablation"]["reference"]["recalibrated_accuracy"] = recalibrated
            run["final_train"]["accuracy"], run["seconds"] = train, 1000 + 1000 * draw.random()
            for epoch in run["epochs"]:
                epoch["seconds"] = 30 * draw.random()
                epoch["test_accuracy"] = 0.5 * draw.random() + 0.3 * (arm == "R")
            for epoch in along:
                along[epoch][arm][seed] = 100 * run["epochs"][epoch - 1]["test_accuracy"]
            for name, value in zip(READOUTS, (
                    100 * test, 100 * recalibrated, 100 * train, run["final_test"]["loss"],
                    -share * math.log(share) - (1 - share) * math.log((1 - share) / 99),
                    sum(epoch["seconds"] for epoch in run["epochs"]) / 60, run["seconds"] / 60), strict=True):
                expected[name][arm][seed] = value
            folder = FOLDER_OF.get(arm, "finished")
            # The same file name in every folder: each arm must be read from its own.
            run["test_outputs"] = f"{'R' if arm in FOLDER_OF else arm}{seed}.npy"
            runs[folder].append(run)
            outputs[folder][run["test_outputs"]] = outputs_of(right=right, chosen=chosen)
    for folder, records in runs.items():
        write(tmp_path / folder, records)
        for name, array in outputs[folder].items():
            np.save(tmp_path / folder / name, array)
    labels, output = label_folder(tmp_path / "data", monkeypatch), tmp_path / "result.json"
    assert analysis.main([*(str(tmp_path / folder) for folder in ("warm", "finished", "control")), "--cifar100",
                          str(labels), "--output", str(output)]) == 0
    printed = capsys.readouterr().out
    sections = printed.split("\n\n")
    assert sections[0] == ("health is not checked here: cifar100_warmup_health.py must have passed on exactly these "
                           "files\nseeds 0-9, final test accuracy, points")
    assert len(sections) == 3 + len(READOUTS) + len(along) + 1
    assert sections[2] == LIMITS
    for text, (name, arms) in zip(sections[3:10], expected.items(), strict=True):
        assert same_lines(text, section(name, arms)), name
    for text, (epoch, arms) in zip(sections[10:17], along.items(), strict=True):
        assert same_lines(text, section(f"test accuracy after epoch {epoch}, points", arms)), epoch
    # The verdict stands on the section that was compared above, and no other section gives the same answer.
    beyond, brought = (sections[3].splitlines()[line].split(": ")[1] for line in (1, 2))
    assert sections[1] == (
        f"the warm-up: does not replace growing\n  what it brings, RW - R: {brought}\n"
        f"  what the grown network has beyond it, RB - RW: {beyond}\n"
        "  reading: this warm-up does not replace growing\n"
        "  next: recommended: write up; another gentle start is the user's decision\n"
        "  seeds of RW that ended at 20 points or less, and stay in: 7")
    assert not any(text.splitlines()[1].split("[")[1].startswith("+") for text in sections[4:17])
    result = json.loads(output.read_text())
    assert result["answer"] == "does not replace growing" and result["did not learn"] == [7]
    assert result["values"][READOUTS[0]]["RW"] == pytest.approx(expected[READOUTS[0]]["RW"])
    assert result["values along the run"]["5"]["RW"] == pytest.approx(along[5]["RW"])
    assert sections[-1].strip() == "\n".join([f"{READOUTS[0]}, by seed"] + [
        f"  {arm}: " + " ".join(f"{value:.2f}" for value in expected[READOUTS[0]][arm]) for arm in ARMS])


def test_incomplete_folders_are_refused(tmp_path: Path) -> None:
    """A missing or unfinished run, or folders in the wrong order. The repeat is left out."""
    new = write(tmp_path / "warm", [*(warm(seed) for seed in range(10)), repeat()])
    known = write(tmp_path / "finished", [run for arm in stage.ARMS for run in FINISHED[arm].values()])
    checked = write(tmp_path / "control", list(FINISHED["RR"].values()))
    runs = analysis.load(new, known, checked)
    assert {arm: sorted(found) for arm, found in runs.items()} == dict.fromkeys(ARMS, list(range(10)))
    assert {run["config"]["followup_index"] for run in runs["RW"].values()} == set(range(782, 792))
    for order in ((known, new, checked), (new, checked, known), (checked, known, new)):
        with pytest.raises(ValueError, match="not seeds 0-9"):
            analysis.load(*order)
    (new / "786.json").write_text(json.dumps(warm(4) | {"status": "killed"}))
    with pytest.raises(ValueError, match="status killed"):
        analysis.load(new, known, checked)
    (new / "786.json").unlink()
    with pytest.raises(ValueError, match="not seeds 0-9"):
        analysis.load(new, known, checked)


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


def problems_of(run: dict[str, Any], folder: Path, finished: Mapping[str, Any] | None = None,
                others: tuple[dict[str, Any], ...] = (), log: str | None = "",
                outputs: np.ndarray | None = None) -> list[str]:
    """What the health check finds in a run."""
    np.save(folder / f"warm {run['config']['seed']}_test_outputs.npy", outputs_of() if outputs is None else outputs)
    return health.run_problems(run, log, copy.deepcopy(FINISHED) if finished is None else finished, others, folder,
                               LABELS)


@pytest.mark.parametrize("seed", range(10))
def test_healthy_runs_pass(seed: int, tmp_path: Path) -> None:
    """A run as planned has no problem, next to the other nine."""
    assert problems_of(warm(seed), tmp_path, others=tuple(warm(other) for other in range(10) if other != seed)) == []


def test_planned_rates_by_hand() -> None:
    """The plan's numbers: step n of 1,950 has n / 1,950 of the rate, and the last one all of it."""
    assert health.planned_rates(1e-3, 1, 390) == pytest.approx((5.128205e-7, 2e-4))
    assert health.planned_rates(1.0, 3, 390) == pytest.approx((781 / 1950, 1170 / 1950))
    assert health.planned_rates(0.7, 5, 390) == (pytest.approx(0.7 * 1561 / 1950), 0.7)
    assert health.planned_rates(0.7, 6, 390) == health.planned_rates(0.7, 50, 390) == (0.7, 0.7)


@pytest.mark.parametrize(("arm", "entry", "seed", "wrong"), [
    ("R", "hidden_widths/3", 4, True), ("R", "hidden_widths/3", 5, False), ("R", "epochs/7/lr", 4, True),
    ("R", "epochs/7/lr", 5, False), ("E", "epochs/7/lr", 4, False), ("RR", "epochs/7/lr", 4, False),
    ("R", "initial_test/loss", 4, True), ("R", "initial_test/loss", 5, False)])
def test_each_run_is_compared_with_its_own_seed(arm: str, entry: str, seed: int, wrong: bool, tmp_path: Path) -> None:
    """A difference in R of the run's seed is found, and one of another seed or arm changes nothing."""
    finished = copy.deepcopy(FINISHED)
    change(entry, 79)(finished[arm][seed])
    assert bool(problems_of(warm(4), tmp_path, finished)) == wrong


def with_losses_of(arm: str) -> Callable[[dict[str, Any]], None]:
    """The training losses of a finished run in every epoch."""
    def apply(run: dict[str, Any]) -> None:
        for epoch, known in zip(run["epochs"], FINISHED[arm][run["config"]["seed"]]["epochs"], strict=True):
            epoch["train_loss"] = known["train_loss"]
    return apply


def nudged(epoch: int, place: int) -> Callable[[dict[str, Any]], None]:
    """Another last digit of a used learning rate."""
    def apply(run: dict[str, Any]) -> None:
        used = run["epochs"][epoch]["lr_used"]
        used[place] = float(np.nextafter(used[place], 1))
    return apply


RATES = "other learning rates than the plan's in 1 epochs"


@pytest.mark.parametrize(("fault", "found"), [
    (change("status", "killed"), "status killed"),
    (change("config/warmup_epochs", None), "option warmup_epochs"),
    (change("config/warmup_epochs", 4), "option warmup_epochs"),
    (change("config/restart_dates", "1,20"), "option restart_dates"),
    (change("config/adam_lr", 1e-2), "option adam_lr"), (change("config/cifar100", False), "option cifar100"),
    (change("config/seed", 1), "not a warm-up run"),
    (change("dataset/classes", 10), "not the published CIFAR-100"),
    (change("hidden_widths", [11, 23, 45, 90] * 2), "widths"), (change("final_parameters", 5), "parameters"),
    (change("epochs/7/parameters", 5), "parameters"),
    (change("growth", [{"epoch": 1}]), "the network grew"),
    (change("open_channels", [1] * 8), "a run from the start that records open_channels"),
    (change("started_from_growing", []), "a run from the start that records started_from_growing"),
    (change("epochs/1/optimizer_steps", [780]), "a run from the start that records optimizer_steps"),
    (change("epochs/7/lr", 0.5), "learning rates"), (change("epochs/7/train_loss", None), "not finite"),
    (change("epochs/0/lr_used/0", 1e-3), RATES), (change("epochs/0/lr_used/0", 0.0), RATES),
    (change("epochs/2/lr_used/1", 5e-4), RATES), (lambda run: run["epochs"][2]["lr_used"].pop(), RATES),
    (lambda run: change("epochs/2/lr_used/1", run["epochs"][2]["lr_used"][1] * (1 + 1e-9))(run), RATES),
    (change("final_train/accuracy", 0.01), "did not learn (plain training images)"),
    (change("final_ablation/reference/recalibrated_accuracy", 0.01), "did not learn (test images, recalibrated)"),
    (change("epochs/49/train_loss", 9.0), "the training loss did not fall"),
    (nudged(4, 1), RATES), (nudged(5, 0), RATES), (nudged(49, 1), RATES),
    (lambda run: [epoch.pop("lr_used") for epoch in run["epochs"]], "learning rates: unreadable"),
    (with_losses_of("R"), "training losses of index 709"), (with_losses_of("RR"), "training losses of index 771"),
    (change("epochs/30/train_loss", FINISHED["E"][8]["epochs"][30]["train_loss"]), "training losses of index 697"),
    (change("data_order/3", "other"), "data order: not that of index 709"),
    (change("initial_test", None), "no test before training"),
    (change("initial_test/loss", 4.5), "another first test than R's"),
    (change("initial_test", dict(FINISHED["RB"][0]["initial_test"])), "the first test of index 719"),
    (change("final_ablation/check/loss", 7.0), "changed the network"),
    (change("final_ablation/reference/recalibrated_accuracy", None), "not finite"),
    (change("final_train/images", 10_000), "not every plain training image"),
    (change("test_outputs", "missing.npy"), "no saved test outputs"),
    (change("final_test/accuracy", 0.71), "do not give the recorded accuracy"),
    (change("environment/host", "margpu020"), "ran on margpu020"),
    (change("environment/gromo_sha", None), "no commit"),
])
def test_faults_are_found(fault: Callable[[dict[str, Any]], None], found: str, tmp_path: Path) -> None:
    """Each fault in a record is reported."""
    run = warm(0)
    fault(run)
    problems = problems_of(run, tmp_path)
    assert [problem for problem in problems if found in problem], problems


def test_what_may_differ_passes(tmp_path: Path) -> None:
    """During the warm-up, a rate's last digit depends on the order of the operations. The data may lie elsewhere."""
    run = warm(0)
    nudged(2, 0)(run)
    change("config/cifar100_root", "/elsewhere")(run)
    assert problems_of(run, tmp_path) == []


def ended_at(right: int) -> dict[str, Any]:
    """A run with this many right test images, and a recalibrated accuracy near chance."""
    run, share = warm(0), right / IMAGES
    end = {"loss": loss_by_hand(share, CHOSEN), "accuracy": share}
    run["final_test"], run["final_ablation"]["check"] = dict(end), dict(end)
    run["final_ablation"]["reference"] |= end | {"recalibrated_accuracy": 0.01}
    run["epochs"][-1] |= {"test_loss": end["loss"], "test_accuracy": share}
    return run


@pytest.mark.parametrize(("right", "found"), [
    (40, []), (42, ["did not learn (test images, recalibrated): stop and decide"])])
def test_not_learning_is_forgiven_up_to_20_percent(right: int, found: list[str], tmp_path: Path) -> None:
    """40 of the 200 test images are 20%."""
    assert problems_of(ended_at(right), tmp_path, outputs=outputs_of(right=right)) == found


def test_a_run_that_did_not_learn_stays_in(tmp_path: Path) -> None:
    """It is healthy if nothing else is wrong, and any other fault in it is still found."""
    run = ended_at(2)
    run["final_train"]["accuracy"], run["epochs"][-1]["train_loss"] = 0.01, 9.0
    assert problems_of(run, tmp_path, outputs=outputs_of(right=2)) == []
    change("data_order/3", "other")(run)
    problems = problems_of(run, tmp_path, outputs=outputs_of(right=2))
    assert problems and all(problem.startswith("data order: not that of index ") for problem in problems)


def test_other_runs_and_logs(tmp_path: Path) -> None:
    """The images of another seed, the start of another warm-up run, a bad log and no log."""
    run = warm(3)
    run["data_order"] = list(FINISHED["E"][5]["data_order"])
    assert "data order: that of seed 5" in problems_of(run, tmp_path)
    run = warm(3) | {"initial_test": warm(6)["initial_test"]}
    assert set(problems_of(run, tmp_path, others=(warm(6),))) == {
        "another first test than R's", "the first test of index 715", "the first test of index 788"}
    assert "no log" in problems_of(warm(3), tmp_path, log=None)
    assert problems_of(warm(3), tmp_path, log="cusolver error") != []


@pytest.mark.parametrize(("fault", "found"), [
    (lambda _run: None, None), (change("config/cifar100_root", "/elsewhere"), None),
    (change("epochs/4/train_loss", 0.123), "repeat: "), (change("data_order/2", "x"), "repeat: "),
    (change("epochs/4/lr_used", [1e-3, 1e-3]), "repeat: "), (change("initial_test/loss", 1.0), "repeat, the start: "),
    (change("status", "done"), "status done"), (change("config/warmup_epochs", 5), "option warmup_epochs"),
    (change("config/seed", 1), "option seed"), (change("stopped_after_epoch", 8), "epochs"),
    (change("dataset/md5/train", "x"), "not the published CIFAR-100")])
def test_repeat(fault: Callable[[dict[str, Any]], None], found: str | None, tmp_path: Path) -> None:
    """The repeat passes as it is, and any difference from the finished run is reported."""
    run = repeat()
    fault(run)
    problems = problems_of(run, tmp_path)
    assert problems == [] if found is None else any(found in problem for problem in problems), problems


def test_health_from_the_command_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                      capsys: pytest.CaptureFixture[str]) -> None:
    """The stage passes; a missing run, a bad log, another commit or another version does not. No result shows."""
    runs, logs = save(tmp_path / "runs", [*(warm(seed) for seed in range(10)), repeat()]), tmp_path / "logs"
    logs.mkdir()
    for index in range(782, 793):
        (logs / f"bn-followup-1_{index}.err").write_text("")
    known = save(tmp_path / "finished", [run for arm in stage.ARMS for run in FINISHED[arm].values()])
    checked = save(tmp_path / "control", list(FINISHED["RR"].values()))
    data = label_folder(tmp_path / "data", monkeypatch)
    options = [str(runs), str(logs), str(known), str(checked), str(data), "--expect"]
    code = health.main([*options, "782-792"])
    printed = capsys.readouterr().out
    assert code == 0, printed
    assert printed.count("PASS") == 11 and "accuracy" not in printed and "loss" not in printed
    assert "782 RW seed 0" in printed and "792 GPU check seed 0" in printed
    assert health.main([*options, "782-791"]) == 1
    assert "index 792: 1 runs, expected 0" in capsys.readouterr().out
    assert health.main([*options, "782-793"]) == 1
    assert "index 793: 0 runs, expected 1" in capsys.readouterr().out
    (logs / "bn-followup-1_783.err").write_text("cusolver error")
    assert health.main([*options, "782-792"]) == 1
    assert "783 RW seed 1 margpu030 FAIL" in capsys.readouterr().out
    (logs / "bn-followup-1_783.err").unlink()
    assert health.main([*options, "782-792"]) == 1
    assert "| no log" in capsys.readouterr().out
    (logs / "bn-followup-1_783.err").write_text("")

    def checked_with(path: Path, changed: dict[str, Any]) -> str:
        """The output of a check that must fail, with one record replaced."""
        original = path.read_text()
        path.write_text(json.dumps(changed))
        assert health.main([*options, "782-792"]) == 1
        path.write_text(original)
        return capsys.readouterr().out

    one = json.loads((runs / "786.json").read_text())
    for name, message in (("torch", "stop and decide"), ("gromo_sha", "do not share one commit")):
        assert message in checked_with(runs / "786.json", one | {"environment": one["environment"] | {name: "other"}})
    checked_with(runs / "786.json", one | {"status": "killed"})
    # The new runs are compared with each other, whichever comes first.
    first = json.loads((runs / "782.json").read_text())
    printed = checked_with(runs / "786.json", one | {"epochs": first["epochs"]})
    assert "training losses of index 782" in printed and "training losses of index 786" in printed
    # The analysis reads the finished runs, too, from both folders.
    for folder, index in ((known, 715), (checked, 773)):
        finished = json.loads((folder / f"{index}.json").read_text())
        damaged = checked_with(folder / f"{index}.json", finished | {
            "final_test": finished["final_test"] | {"accuracy": 0.72}})
        assert f"finished run {index}: the saved test outputs do not give the recorded accuracy" in damaged
    assert health.main([*options, "782-792"]) == 0
    assert "the finished runs have the results of their saved outputs" in capsys.readouterr().out
    assert health.main([str(logs), *options[1:], "782"]) == 2
    (checked / "773.json").unlink()
    with pytest.raises(ValueError, match="seeds 0-9"):
        health.main([*options, "782-792"])
