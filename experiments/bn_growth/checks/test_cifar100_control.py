"""Tests of ``cifar100_control_analysis.py`` and ``cifar100_control_health.py`` on synthetic records. No model is built.

Usage::

    python -m pytest experiments/bn_growth/checks/test_cifar100_control.py

``cifar100_control_compare.py`` applies the same functions to the harness's own records, so that the layout assumed here
cannot drift from the real one.
"""

from __future__ import annotations

import copy
import json
import math
import re
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cifar100_control_analysis as analysis  # noqa: E402
import cifar100_control_health as health  # noqa: E402
import test_cifar100_analysis as stage  # noqa: E402
import test_early_blocks_analysis as blocks  # noqa: E402
import test_early_widening_analysis as widening  # noqa: E402
from test_cifar100_analysis import (IMAGES, LABELS, RB_OPENINGS, RIGHT, label_folder, loss_by_hand,  # noqa: E402
                                    outputs_of, same_lines, save, small_outputs)  # noqa: F401
from test_procedure_analysis import change, write  # noqa: E402
from test_width_analysis import UNIT_NOISE  # noqa: E402

UNIT_HALF_WIDTH = stage.UNIT_HALF_WIDTH
LEVELS = {"E": 70.2, "R": 68.9, "RR": 69.4, "RB": 70.5}
#: The openings of the control for seed 0: RB's groups of channels, all before the first epoch.
OPENINGS = [(block, first, last, 0) for block, first, last, _date in RB_OPENINGS]
ZEROS = "0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0"


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def values(levels: Mapping[str, float], half_width: float = 0.0) -> dict[str, list[float]]:
    """Accuracies per arm and seed. The control has noise that gives ``RB - RR`` this half-width of the interval."""
    noise = {"RR": half_width / UNIT_HALF_WIDTH}
    return {arm: [level + 0.2 * seed + noise.get(arm, 0) * UNIT_NOISE[seed] for seed in range(10)]
            for arm, level in (LEVELS | levels).items()}


def test_contrasts_by_hand() -> None:
    """Every difference has the right arms and sign, and the two shares add up to the gain."""
    found = analysis.contrasts({"E": [1.0, 1.0], "R": [2.0, 3.0], "RR": [4.0, 9.0], "RB": [16.0, 10.0]})
    assert found == {"RB - RR": [12.0, 1.0], "RR - R": [2.0, 6.0], "RB - R": [14.0, 7.0], "RR - E": [3.0, 8.0]}


@pytest.mark.parametrize(("gain", "half_width", "answer", "reading"), [
    (0.31, 0.3, "above 0",
     "growing itself, the thin start with its openings, helps at the even split on CIFAR-100"),
    (0.09, 0.3, "no gain of 0.4 or more",
     "the gain is not shown to come from growing: growing itself does not gain 0.4 or more"),
    (-0.29, 0.3, "no gain of 0.4 or more",
     "the gain is not shown to come from growing: growing itself does not gain 0.4 or more"),
    (0.11, 0.3, "undecided", "the gain is not shown to come from growing, but a gain of 0.4 or more from growing "
                             "itself is not excluded"),
    (0.29, 0.3, "undecided", "the gain is not shown to come from growing, but a gain of 0.4 or more from growing "
                             "itself is not excluded"),
    (-0.31, 0.3, "below 0", "the gain is not shown to come from growing: growing itself costs accuracy")])
def test_the_rule_reads_growing_itself(gain: float, half_width: float, answer: str, reading: str) -> None:
    """The plan's table, written out, at both sides of every limit. The other arms have no say."""
    for others in ({}, {"R": 60.0}, {"R": 80.0, "E": 50.0}):
        found = analysis.decide(values({"RB": 70.0 + gain, "RR": 70.0} | others, half_width))
        whole = 70.0 + gain - (LEVELS | others)["R"]
        size = f"; RB - RR is {gain:+.2f} points, RB - R is {whole:+.2f}" * (answer == "above 0")
        assert found == {"answer": answer, "reading": reading + size, "next": "no seeds are added; the user decides"}


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def control(seed: int, accuracy: float = RIGHT / IMAGES) -> dict[str, Any]:
    """A run of the control: the synthetic RB with every group open from the start."""
    run = stage.even_split_grown(seed, accuracy)
    blocks.reopened(run, OPENINGS)
    widening.with_closed(run)
    run = stage.on_cifar100(run, "RB", seed)
    run["config"] |= {"followup_index": 771 + seed, "open_epochs": ZEROS}
    name = f"control {seed}"
    own_losses(run)
    return run | {"run": name, "test_outputs": f"{name}_test_outputs.npy",
                  "initial_test": {"loss": 5.0 + seed / 1000, "accuracy": 0.01}}


def own_losses(run: dict[str, Any]) -> None:
    """Give the run training losses that no run of another index has. The synthetic ones are the same in every run."""
    for epoch in run["epochs"]:
        epoch["train_loss"] += run["config"]["followup_index"] / 1e6


def finished_runs() -> dict[str, dict[int, dict[str, Any]]]:
    """The finished runs by arm and seed."""
    found = {arm: {seed: stage.new(arm, seed) for seed in range(10)} for arm in stage.ARMS}
    for by_seed in found.values():
        for run in by_seed.values():
            own_losses(run)
    return found


FINISHED = finished_runs()


def repeat() -> dict[str, Any]:
    """The first nine epochs of the finished run 719."""
    run = copy.deepcopy(FINISHED["RB"][0])
    del run["final_ablation"]
    run["config"] |= {"followup_index": 781, "stop_after_epoch": 9}
    return run | {"run": "repeat", "status": "stopped", "stopped_after_epoch": 9, "epochs": run["epochs"][:9],
                  "data_order": run["data_order"][:9], "final_train": {"loss": 9.0, "accuracy": 0.1, "images": 1},
                  "test_outputs": "repeat_test_outputs.npy", "final_test": {"loss": 9.0, "accuracy": 0.1}}


@pytest.mark.parametrize(("index", "seed", "arm"), [
    (771, 0, "RR"), (780, 9, "RR"), (781, 0, None), (772, 0, None), (719, 0, None), (770, 19, None)])
def test_arms_from_index_and_seed(index: int, seed: int, arm: str | None) -> None:
    """Only 771-780 are the control."""
    assert analysis.arm_of({"config": {"followup_index": index, "seed": seed}}) == arm


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

#: What is printed about the limits, for the widths of seed 0.
LIMITS = """limits:
  growing itself is few open channels, their weaker branches and the openings together
  no arm grows without restarts: if the two act on each other, that part counts as growing
  whether growing beats equal shares from the start is RB - E, which the control leaves as it was
  RR - E mixes the widths with the restarts and copied tensors, and RR's hidden layers compute 2.8 times as much as E's
  one network, one optimizer, 50 epochs"""
READOUTS = ("final test accuracy, points", "final test accuracy with recalibrated BatchNorm, points",
            "accuracy on the plain training images, points", "final test loss",
            "final test loss, corrected for overconfidence", "minutes of training per run",
            "minutes per run, with the measurements at the end (more of them for RB and RR)")
ARMS = ("E", "R", "RR", "RB")


def section(title: str, arms: Mapping[str, np.ndarray], means: bool) -> str:
    """The lines on every contrast, computed without the analysis."""
    lines = [title]
    for name, found in (("RB - RR", arms["RB"] - arms["RR"]), ("RR - R", arms["RR"] - arms["R"]),
                        ("RB - R", arms["RB"] - arms["R"]), ("RR - E", arms["RR"] - arms["E"])):
        mean, deviation = found.mean(), found.std(ddof=1)
        half = 2.262157 * deviation / math.sqrt(10)
        lines.append(f"  {name}: {mean:+.4f} [{mean - half:+.4f}, {mean + half:+.4f}], SD {deviation:.4f}")
    if means:
        lines.append("  means: " + ", ".join(f"{arm} {found.mean():.4f}" for arm, found in arms.items()))
    return "\n".join(lines)


def test_every_printed_number_by_hand(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                      capsys: pytest.CaptureFixture[str]) -> None:
    """Every arm, seed and epoch has its own numbers, so that none can stand for another, and the saved outputs of the
    control are looked for in its own folder. Only the final test accuracy, which the rule reads, has RB above RR.
    """
    draw = np.random.default_rng(1)
    expected = {name: {arm: np.zeros(10) for arm in ARMS} for name in READOUTS}
    along = {epoch: {arm: np.zeros(10) for arm in ARMS} for epoch in (1, 10, 20, 30, 40, 50)}
    runs: dict[str, list[dict[str, Any]]] = {"control": [], "finished": list(copy.deepcopy(FINISHED["BW"]).values())}
    outputs: dict[str, dict[str, np.ndarray]] = {"control": {}, "finished": {}}
    for arm in ARMS:
        for seed in range(10):
            run = control(seed) if arm == "RR" else copy.deepcopy(FINISHED[arm][seed])
            test, recalibrated, train = (0.6 + 0.1 * draw.random(3)).tolist()
            test += 0.1 * (arm == "RB")
            right, chosen = 100 + 2 * int(draw.integers(0, 40)), float(draw.integers(20, 90)) / 10
            share = right / IMAGES
            run["final_test"] = {"loss": loss_by_hand(share, chosen), "accuracy": test}
            run["final_ablation"]["reference"]["recalibrated_accuracy"] = recalibrated
            run["final_train"]["accuracy"], run["seconds"] = train, 1000 + 1000 * draw.random()
            for epoch in run["epochs"]:
                epoch["seconds"] = 30 * draw.random()
                epoch["test_accuracy"] = 0.5 * draw.random() + 0.3 * (arm != "RB")
            for epoch in along:
                along[epoch][arm][seed] = 100 * run["epochs"][epoch - 1]["test_accuracy"]
            for name, value in zip(READOUTS, (
                    100 * test, 100 * recalibrated, 100 * train, run["final_test"]["loss"],
                    -share * math.log(share) - (1 - share) * math.log((1 - share) / 99),
                    sum(epoch["seconds"] for epoch in run["epochs"]) / 60, run["seconds"] / 60), strict=True):
                expected[name][arm][seed] = value
            folder = "control" if arm == "RR" else "finished"
            # The same file name in both folders: each arm must be read from its own.
            run["test_outputs"] = f"{'RB' if arm == 'RR' else arm}{seed}.npy"
            runs[folder].append(run)
            outputs[folder][run["test_outputs"]] = outputs_of(right=right, chosen=chosen)
    for folder, records in runs.items():
        write(tmp_path / folder, records)
        for name, array in outputs[folder].items():
            np.save(tmp_path / folder / name, array)
    labels, output = label_folder(tmp_path / "data", monkeypatch), tmp_path / "result.json"
    assert analysis.main([str(tmp_path / "control"), str(tmp_path / "finished"), "--cifar100", str(labels),
                          "--output", str(output)]) == 0
    printed = capsys.readouterr().out
    sections = printed.split("\n\n")
    assert sections[0] == ("health is not checked here: cifar100_control_health.py must have passed on exactly these "
                           "files\nseeds 0-9, final test accuracy, points")
    assert len(sections) == 3 + len(READOUTS) + len(along) + 1
    for text, (name, arms) in zip(sections[3:10], expected.items(), strict=True):
        assert same_lines(text, section(name, arms, means=True)), name
    for text, (epoch, arms) in zip(sections[10:16], along.items(), strict=True):
        assert same_lines(text, section(f"test accuracy after epoch {epoch}, points", arms, means=False)), epoch
    primary = expected[READOUTS[0]]
    growing, restarts = (primary["RB"] - primary["RR"]).mean(), (primary["RR"] - primary["R"]).mean()
    assert f"the two shares of RB - R, {growing + restarts:+.4f}:\n" in printed
    assert f"  growing itself, RB - RR: {growing:+.4f}\n" in printed
    assert f"  restarts and copied tensors, no verdict, RR - R: {restarts:+.4f}\n" in printed
    assert sections[2].endswith(LIMITS)
    # The verdict stands on the section that was compared above, and no other section gives the same answer.
    first = [text.splitlines()[1].removeprefix("  RB - RR: ") for text in sections[3:16]]
    above = [float(re.search(r"\[(.+), .+\]", interval)[1]) > 0 for interval in first]
    assert above == [True] + [False] * 12
    result = json.loads(output.read_text())
    assert sections[1] == (
        f"RB - RR: above 0 ({first[0]})\n  reading: growing itself, the thin start with its openings, helps at the "
        f"even split on CIFAR-100; RB - RR is {growing:+.2f} points, RB - R is {growing + restarts:+.2f}\n"
        "  next: no seeds are added; the user decides")
    assert result["answer"] == "above 0"
    assert result["values"][READOUTS[0]]["RR"] == pytest.approx(primary["RR"])
    assert sections[-1].strip() == "\n".join([f"{READOUTS[0]}, by seed"] + [
        f"  {arm}: " + " ".join(f"{value:.2f}" for value in primary[arm]) for arm in ARMS])


def test_incomplete_folders_are_refused(tmp_path: Path) -> None:
    """A missing or unfinished run, or folders in the wrong order. The repeat is left out."""
    new = write(tmp_path / "control", [*(control(seed) for seed in range(10)), repeat()])
    known = write(tmp_path / "finished", [run for runs in FINISHED.values() for run in runs.values()])
    runs = analysis.load(new, known)
    assert {arm: sorted(found) for arm, found in runs.items()} == dict.fromkeys(ARMS, list(range(10)))
    assert {run["config"]["followup_index"] for run in runs["RR"].values()} == set(range(771, 781))
    with pytest.raises(ValueError, match="not seeds 0-9"):
        analysis.load(known, new)
    (new / "775.json").write_text(json.dumps(control(4) | {"status": "killed"}))
    with pytest.raises(ValueError, match="status killed"):
        analysis.load(new, known)
    (new / "775.json").unlink()
    with pytest.raises(ValueError, match="not seeds 0-9"):
        analysis.load(new, known)


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


def problems_of(run: dict[str, Any], folder: Path, finished: Mapping[str, Any] | None = None,
                others: tuple[dict[str, Any], ...] = (), log: str | None = "") -> list[str]:
    """What the health check finds in a run."""
    np.save(folder / f"control {run['config']['seed']}_test_outputs.npy", outputs_of())
    return health.run_problems(run, log, copy.deepcopy(FINISHED) if finished is None else finished, others, folder,
                               LABELS)


@pytest.mark.parametrize("seed", range(10))
def test_healthy_runs_pass(seed: int, tmp_path: Path) -> None:
    """A run as planned has no problem, next to the other nine."""
    assert problems_of(control(seed), tmp_path, others=tuple(
        control(other) for other in range(10) if other != seed)) == []


@pytest.mark.parametrize(("arm", "entry", "seed", "wrong"), [
    ("RB", "hidden_widths/3", 4, True), ("RB", "hidden_widths/3", 5, False),
    ("RB", "growth/9/added_neurons", 4, True), ("RB", "growth/9/added_neurons", 5, False),
    ("RB", "growth/12/channels_installed/fan_out_new", 4, True),
    ("RB", "growth/12/channels_installed/fan_out_new", 5, False),
    ("R", "epochs/7/lr", 4, True), ("R", "epochs/7/lr", 5, False), ("E", "epochs/7/lr", 4, False)])
def test_each_run_is_compared_with_its_own_seed(arm: str, entry: str, seed: int, wrong: bool, tmp_path: Path) -> None:
    """A difference in R or RB of the run's seed is found, and one of another seed changes nothing."""
    finished = copy.deepcopy(FINISHED)
    change(entry, 79)(finished[arm][seed])
    assert bool(problems_of(control(4), tmp_path, finished)) == wrong


def test_the_plan_by_hand() -> None:
    """RB's groups of channels, all of them before the first epoch."""
    plan = health.planned(FINISHED["RB"][0])
    assert [(block, *channels, date) for block, channels, date in zip(
        plan.blocks, plan.ranges(), plan.dates, strict=True)] == OPENINGS
    assert plan.options == {"open_epochs": ZEROS} and plan.widths() == FINISHED["R"][0]["hidden_widths"]


def with_numbers_of(arm: str) -> Callable[[dict[str, Any]], None]:
    """The control's start with the losses and accuracies of a finished run in every epoch."""
    def apply(run: dict[str, Any]) -> None:
        for epoch, known in zip(run["epochs"], FINISHED[arm][run["config"]["seed"]]["epochs"], strict=True):
            epoch |= {name: known[name] for name in ("train_loss", "test_loss", "test_accuracy")}
    return apply


def as_grown(run: dict[str, Any]) -> None:
    """RB under the control's index."""
    known = copy.deepcopy(FINISHED["RB"][run["config"]["seed"]])
    run |= {name: known[name] for name in ("growth", "epochs", "open_channels")}


def without_group(run: dict[str, Any]) -> None:
    """One group of channels never opened."""
    run["growth"].pop()
    for epoch in run["epochs"]:
        epoch["channels"].pop()


@pytest.mark.parametrize(("fault", "found"), [
    (change("status", "killed"), "status killed"),
    (change("config/open_epochs", "0,0,0,0,0,0,0,0,1,2,3,4,5,6,7,8"), "option open_epochs"),
    (change("config/open_amounts", "1"), "option open_amounts"),
    (change("config/open_start", "zero"), "option open_start"),
    (change("config/restart_dates", None), "option restart_dates"),
    (change("config/start_from_growing", False), "option start_from_growing"),
    (change("config/adam_lr", 1e-2), "option adam_lr"), (change("config/cifar100", False), "option cifar100"),
    (change("config/seed", 1), "not a run of the control"),
    (change("dataset/classes", 10), "not the published CIFAR-100"),
    (change("hidden_widths", [11, 23, 45, 90] * 2), "widths"), (change("final_parameters", 5), "parameters"),
    (change("epochs/7/parameters", 5), "parameters"), (as_grown, "dates, blocks or amounts"),
    (without_group, "dates, blocks or amounts"), (change("growth/15/epoch", 1), "dates, blocks or amounts"),
    (change("growth/3/rejected", True), "dates, blocks or amounts"),
    (change("open_channels/0", 131), "open at the end"),
    (lambda run: run["epochs"][0]["channels"].pop(), "the channels recorded after an epoch"),
    (change("epochs/7/lr", 0.5), "learning rates"), (change("epochs/7/train_loss", None), "not finite"),
    (with_numbers_of("RB"), "training losses of index 719"), (with_numbers_of("R"), "training losses of index 709"),
    (change("epochs/30/train_loss", FINISHED["E"][8]["epochs"][30]["train_loss"]), "training losses of index 697"),
    (change("data_order/3", "other"), "data order: not that of index 709"),
    (change("started_from_growing", []), "other copied tensors than RB's"),
    (change("growth/12/channels_installed/fan_out_new", 0.41), "other weights than RB's"),
    (change("growth/12/channels_installed/gain_new", 1.1), "another gain or bias"),
    (change("initial_test", None), "no test before training"),
    (change("initial_test", dict(FINISHED["RB"][0]["initial_test"])), "the first test of index 719"),
    (change("initial_test", dict(FINISHED["R"][0]["initial_test"])), "the first test of index 709"),
    (change("epochs/7/channels/3/dead_fraction_new", None), "a channel state that is missing or not finite"),
    (change("epochs/1/optimizer_steps", [780]), "Adam's steps"),
    (lambda run: run["epochs"][4].pop("optimizer_steps"), "restarts: unreadable"),
    (change("final_ablation/check/loss", 7.0), "changed the network"),
    (change("final_ablation/groups", {}), "group of later channels"),
    (change("final_ablation/reference/recalibrated_accuracy", None), "not finite"),
    (change("final_train/accuracy", 0.01), "did not learn (plain training images)"),
    (change("final_train/images", 10_000), "not every plain training image"),
    (change("test_outputs", "missing.npy"), "no saved test outputs"),
    (change("final_test/accuracy", 0.71), "do not give the recorded accuracy"),
    (change("environment/host", "margpu020"), "ran on margpu020"),
    (change("environment/gromo_sha", None), "no commit"),
])
def test_faults_are_found(fault: Callable[[dict[str, Any]], None], found: str, tmp_path: Path) -> None:
    """Each fault in a record is reported."""
    run = control(0)
    fault(run)
    problems = problems_of(run, tmp_path)
    assert [problem for problem in problems if found in problem], problems


def test_a_group_that_did_not_train_is_found(tmp_path: Path) -> None:
    """The size of its outgoing weights is the same, to the last bit, after the first epoch."""
    run = control(0)
    run["epochs"][0]["channels"][13]["fan_out_new"] = run["growth"][13]["channels_installed"]["fan_out_new"]
    assert problems_of(run, tmp_path) == ["open channels that did not train, events [13]"]


def test_other_runs_and_logs(tmp_path: Path) -> None:
    """The images of another seed, the start of another control run, a bad log and no log."""
    run = control(3)
    run["data_order"] = list(FINISHED["E"][5]["data_order"])
    assert "data order: that of seed 5" in problems_of(run, tmp_path)
    run = control(3) | {"initial_test": control(6)["initial_test"]}
    assert problems_of(run, tmp_path, others=(control(6),)) == ["the first test of index 777"]
    assert "no log" in problems_of(control(3), tmp_path, log=None)
    assert problems_of(control(3), tmp_path, log="cusolver error") != []


@pytest.mark.parametrize(("fault", "found"), [
    (lambda _run: None, None), (change("config/cifar100_root", "/elsewhere"), None),
    (change("epochs/4/train_loss", 0.123), "repeat: "), (change("data_order/2", "x"), "repeat: "),
    (change("growth/15/channels_installed/fan_out_new", 0.3), "repeat: "),
    (change("initial_test/loss", 1.0), "repeat, the start: "), (change("status", "done"), "status done"),
    (change("config/open_epochs", ZEROS), "option open_epochs"), (change("config/seed", 1), "option seed"),
    (change("stopped_after_epoch", 8), "epochs"), (change("dataset/md5/train", "x"), "not the published CIFAR-100")])
def test_repeat(fault: Callable[[dict[str, Any]], None], found: str | None, tmp_path: Path) -> None:
    """The repeat passes as it is, and any difference from the finished run is reported."""
    run = repeat()
    fault(run)
    problems = problems_of(run, tmp_path)
    assert problems == [] if found is None else any(found in problem for problem in problems), problems


def test_health_from_the_command_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                      capsys: pytest.CaptureFixture[str]) -> None:
    """The stage passes; a missing run, a bad log, another commit or another version does not. No result shows."""
    runs, logs = save(tmp_path / "runs", [*(control(seed) for seed in range(10)), repeat()]), tmp_path / "logs"
    logs.mkdir()
    for index in range(771, 782):
        (logs / f"bn-followup-1_{index}.err").write_text("")
    known = save(tmp_path / "finished", [run for by_seed in FINISHED.values() for run in by_seed.values()])
    data = label_folder(tmp_path / "data", monkeypatch)
    options = [str(runs), str(logs), str(known), str(data), "--expect"]
    code = health.main([*options, "771-781"])
    printed = capsys.readouterr().out
    assert code == 0, printed
    assert printed.count("PASS") == 11 and "accuracy" not in printed and "loss" not in printed
    assert "771 RR seed 0" in printed and "781 GPU check seed 0" in printed
    assert health.main([*options, "771-780"]) == 1
    assert "index 781: 1 runs, expected 0" in capsys.readouterr().out
    assert health.main([*options, "771-782"]) == 1
    assert "index 782: 0 runs, expected 1" in capsys.readouterr().out
    (logs / "bn-followup-2_772.err").write_text("")
    assert health.main([*options, "771-781"]) == 1
    assert "2 logs, of which only one can be this run's" in capsys.readouterr().out
    (logs / "bn-followup-2_772.err").unlink()
    (logs / "bn-followup-1_772.err").write_text("cusolver error")
    assert health.main([*options, "771-781"]) == 1
    assert "772 RR seed 1 margpu030 FAIL" in capsys.readouterr().out
    (logs / "bn-followup-1_772.err").write_text("")
    # A changed version is found in one run, and also if every new run has it.
    paths = sorted(runs.glob("*.json"))
    originals = {path: path.read_text() for path in paths}

    def checked_with(changes: Mapping[Path, dict[str, Any]]) -> str:
        """The output of a check that must fail, with some records replaced."""
        for path in paths:
            path.write_text(json.dumps(changes[path]) if path in changes else originals[path])
        assert health.main([*options, "771-781"]) == 1
        return capsys.readouterr().out

    one = runs / "775.json"
    for name in ("torch", "driver", "cudnn"):
        for changed in ([one], paths):
            records = {path: json.loads(originals[path]) for path in changed}
            for record in records.values():
                record["environment"][name] = "other"
            assert "stop and decide" in checked_with(records), (name, len(changed))
    other_commit = json.loads(originals[one])
    other_commit["environment"]["gromo_sha"] = "other"
    assert "do not share one commit" in checked_with({one: other_commit})
    # The new runs are compared with each other, whichever comes first.
    same_start = json.loads(originals[one]) | {"initial_test": json.loads(originals[runs / "771.json"])["initial_test"]}
    printed = checked_with({one: same_start})
    assert "the first test of index 771" in printed and "the first test of index 775" in printed
    checked_with({one: json.loads(originals[one]) | {"status": "killed"}})
    for path, content in originals.items():
        path.write_text(content)
    (runs / "again.json").write_text(originals[one])
    assert health.main([*options, "771-781"]) == 1
    assert "index 775: 2 runs, expected 1" in capsys.readouterr().out
    (runs / "again.json").unlink()
    assert health.main([*options, "771-781"]) == 0
    assert "the finished runs have the results of their saved outputs" in capsys.readouterr().out
    # The analysis reads these too.
    finished = json.loads((known / "725.json").read_text())
    (known / "725.json").write_text(json.dumps(finished | {"final_test": finished["final_test"] | {"accuracy": 0.72}}))
    assert health.main([*options, "771-781"]) == 1
    assert "finished run 725: the saved test outputs do not give the recorded accuracy" in capsys.readouterr().out
    assert health.main([str(logs), *options[1:], "771"]) == 2
    (known / "725.json").unlink()
    with pytest.raises(ValueError, match="do not have seeds"):
        health.main([*options, "771-781"])
