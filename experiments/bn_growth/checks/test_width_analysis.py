"""Tests of ``width_analysis.py`` and ``width_health.py`` on synthetic records. No model is built.

Usage::

    python -m pytest experiments/bn_growth/checks/test_width_analysis.py

``width_compare.py`` applies the same health functions to the harness's own
records, so that the layout assumed here cannot drift from the real one.
"""

from __future__ import annotations

import copy
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import width_analysis as analysis  # noqa: E402
import width_health as health  # noqa: E402
from branch_analysis import estimate  # noqa: E402


EPOCHS = 50
#: Zero-mean differences between seeds, with a standard deviation of 1.
UNIT_NOISE = tuple(value / math.sqrt(sum(v * v for v in (-4.5, -3.5, -2.5, -1.5, -0.5) * 2) / 9)
                   for value in (-4.5, 4.5, -3.5, 3.5, -2.5, 2.5, -1.5, 1.5, -0.5, 0.5))
WIDTHS = [64, 0, 450, 0, 0, 32, 32, 0]
OPTIONS = {
    "model": "resnet18", "optimizer": "adam", "variant": "V3", "scoring": "eval", "epochs": EPOCHS,
    "growth_every": 2, "last_growth_epoch": 40, "batch_size": 128, "stats_batches": 16, "adam_lr": 1e-3,
    "limit_train_batches": None, "limit_test_batches": None, "eval_batch_size": 250, "zero_width_bn_fix": True,
    "stop_after_epoch": None, "final_ablation": True, "ablation_recalibration_batches": 50, "smoke": False,
    "keep_optimizer_state": False,
}


def record(arm: str, seed: int, accuracy: float = 0.9) -> dict[str, Any]:
    """A finished run of an arm. ``accuracy`` is that of the last epoch; earlier epochs and other readouts differ."""
    grown = arm == "grown"
    widths = analysis.spread(WIDTHS) if arm == "spread" else WIDTHS
    size = analysis.parameters(widths)
    epochs = [{"epoch": epoch, "lr": 1e-3 * (EPOCHS - epoch), "train_loss": 2.0 / epoch, "train_accuracy": 0.5,
               "test_loss": 1.0 / epoch, "test_accuracy": accuracy - 0.001 * (EPOCHS - epoch), "parameters": size,
               "seconds": 60.0 + seed, "peak_memory_gib": 2.0, "channels": [{"event": 0}] if grown else []}
              for epoch in range(1, EPOCHS + 1)]
    final = {"loss": epochs[-1]["test_loss"], "accuracy": accuracy}
    config = OPTIONS | {"seed": seed, "output_dir": None, "followup_index": 315 + seed}
    result = {
        "run": f"{arm} {seed}", "config": config, "status": "done", "epochs": epochs, "final_test": final, "growth": [],
        "initial_parameters": size, "final_parameters": size,
        "final_ablation": {"reference": final | {"recalibrated_loss": 0.4, "recalibrated_accuracy": accuracy - 0.01},
                           "events": [], "groups": {}, "check": dict(final)},
        "environment": {"host": "margpu030", "gpu": "NVIDIA GeForce RTX 2080 Ti", "gpu_uuid": "x", "driver": "1",
                        "cudnn": 1, "gromo_sha": "new", "torch": "2"},
    }
    if grown:
        result["growth"] = [{"layer_index": index, "added_neurons": width, "rejected": False}
                            for index, width in enumerate(WIDTHS) if width]
        result["growth"].append({"layer_index": 7, "added_neurons": 32, "rejected": True})
        result["environment"] = {"host": "margpu020", "gpu": "NVIDIA GeForce RTX 2080 Ti"}
        return result
    result["hidden_widths"] = list(widths)
    result["data_order"] = [f"{seed} {epoch}" for epoch in range(EPOCHS)]
    config |= {"followup_index": analysis.FIRST_INDEX[arm] + seed, "hidden_widths": ",".join(map(str, widths))}
    return result


def repeat(*means: float) -> dict[str, Any]:
    """The repeat of the control of seed 0, with the options and records that the harness has gained since.

    ``means``: those given to ``runs``, if its control is the one to repeat.
    """
    result = copy.deepcopy(runs(*means, 0.3)["grown"][0]) if means else record("grown", 0)
    result["config"] |= {"followup_index": 518, "replicate_tag": 1, "hidden_widths": None, "branch_canary": False,
                         "branch_skip": "", "output_dir": "elsewhere"}
    result["environment"] = record("same", 0)["environment"]
    result["data_order"] = record("same", 0)["data_order"]
    result["run"] += "_rep1"
    result["epochs"][3]["seconds"] = 1.0
    return result


def runs(spread: float, grown: float, deviation: float) -> dict[str, dict[int, dict[str, Any]]]:
    """Ten seeds whose differences from ``same`` have these means (points) and standard deviation."""
    result: dict[str, dict[int, dict[str, Any]]] = {arm: {} for arm in analysis.ARMS}
    for seed, noise in enumerate(UNIT_NOISE):
        level = 0.9 + 0.002 * seed
        result["same"][seed] = record("same", seed, level)
        result["spread"][seed] = record("spread", seed, level + (spread + deviation * noise) / 100)
        result["grown"][seed] = record("grown", seed, level + (grown - deviation * noise) / 100)
    return result


#: Half-width of the 95% interval for a standard deviation of 0.3 over ten seeds.
HALF_WIDTH = 2.262157 * 0.3 / math.sqrt(10)


@pytest.mark.parametrize(("spread", "grown", "placement", "growing"), [
    (HALF_WIDTH + 0.01, -HALF_WIDTH - 0.01, "prize", "growing costs accuracy"),
    (HALF_WIDTH - 0.01, -HALF_WIDTH + 0.01, "unclear", "growing is not shown to cost accuracy"),
    (0.3 - HALF_WIDTH - 0.01, 0.0, "no prize", "growing is not shown to cost accuracy"),
    (0.3 - HALF_WIDTH + 0.01, 1.0, "unclear", "growing is not shown to cost accuracy"),
    (-1.0, -1.0, "no prize", "growing costs accuracy"),
])
def test_verdicts(spread: float, grown: float, placement: str, growing: str) -> None:
    """The planned rules, just inside and just outside each limit."""
    result = analysis.analyse(runs(spread, grown, 0.3), repeat(spread, grown))
    assert result["verdicts"] == {"spread - same": placement, "grown - same": growing}
    primary = "final test accuracy, points"
    contrast = result["contrasts"]["spread - same"][primary]
    assert contrast["estimate"].mean == pytest.approx(spread)
    assert contrast["deviation"] == pytest.approx(0.3)
    assert contrast["estimate"].high95 - spread == pytest.approx(HALF_WIDTH, rel=1e-5)
    assert result["contrasts"]["grown - same"][primary]["estimate"].mean == pytest.approx(grown)
    assert placement in analysis.report(result)


def test_a_small_certain_prize_is_a_prize() -> None:
    """An interval above 0 and below the smallest useful prize: the first row that holds decides."""
    assert analysis.placement_verdict(estimate([0.1 + 0.01 * noise for noise in UNIT_NOISE])) == "prize"


def test_readouts_come_from_their_own_epochs() -> None:
    """Epoch 16 is not epoch 17, and the recalibrated accuracy is not the raw one."""
    read = {name: function(record("same", 0, 0.9)) for name, function in analysis.readouts().items()}
    assert read["final test accuracy, points"] == pytest.approx(90)
    assert read["final test accuracy with recalibrated BatchNorm, points"] == pytest.approx(89)
    assert read["training loss of the last epoch"] == pytest.approx(2 / 50)
    for epoch in analysis.EPOCHS:
        assert read[f"test accuracy at epoch {epoch}, points"] == pytest.approx(90 - 0.1 * (50 - epoch))


def test_sizes() -> None:
    """Counts of the full ResNet-18 widths by hand, and the note on multiply-adds."""
    one = [0, 0, 1, 0, 0, 0, 0, 0]
    assert analysis.parameters(one) - analysis.EMPTY_PARAMETERS == 9 * 128 + 9 * 256 + 2
    assert analysis.multiply_adds(one) == 9 * (128 + 256) * 16 * 16
    assert analysis.spread(analysis.OUTPUTS) == list(analysis.OUTPUTS)
    result = analysis.analyse(runs(0, 0, 0.3), None)
    assert abs(analysis.parameters(analysis.spread(WIDTHS)) / analysis.parameters(WIDTHS) - 1) < 0.005
    assert [note for note in result["notes"]["spread - same"] if "added multiply-adds" in note]
    assert not result["notes"]["grown - same"]


@pytest.mark.parametrize(("fault", "found"), [
    (lambda run: run["epochs"][20].update(test_loss=9.0), "1 differences, first /epochs[20]/test_loss"),
    (lambda run: run.update(status="killed"), "first /status"),
    (lambda run: run["environment"].update(host="margpu020"), "the control's node"),
    (None, "index 518 is missing"),
])
def test_no_verdict_on_growing_without_the_repeat(fault: Callable[[dict[str, Any]], Any] | None, found: str) -> None:
    """If the control is not repeated bit for bit, ``grown - same`` waits and ``spread - same`` stands."""
    again = None
    if fault is not None:
        again = repeat(1.0, -1.0)
        fault(again)
    verdicts = analysis.analyse(runs(1.0, -1.0, 0.3), again)["verdicts"]
    assert verdicts["spread - same"] == "prize"
    assert verdicts["grown - same"].startswith(analysis.WAITS) and found in verdicts["grown - same"]


def write(folder: Path, records: list[dict[str, Any]]) -> Path:
    """Write records to a folder, under the control's names if they are controls."""
    folder.mkdir()
    for number, run in enumerate(records):
        index = run["config"]["followup_index"]
        name = analysis.STAGE_PB_NAME.format(seed=index - 315) if index < 498 else f"{number}.json"
        (folder / name).write_text(json.dumps(run))
    return folder


def test_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Records are assigned to their arms, the repeat is left out, and an incomplete set is refused."""
    planned = runs(1.0, -1.0, 0.3)
    stage_pb = write(tmp_path / "pb", list(planned["grown"].values()))
    new = [*planned["same"].values(), *planned["spread"].values(), repeat(1.0, -1.0)]
    assert analysis.main([str(write(tmp_path / "runs", new)), str(stage_pb),
                          "--output", str(tmp_path / "result.json")]) == 0
    assert capsys.readouterr().out.startswith("spread - same: prize\ngrown - same: growing costs accuracy\n")
    assert json.loads((tmp_path / "result.json").read_text())["verdicts"]["spread - same"] == "prize"
    assert analysis.main([str(write(tmp_path / "alone", new[:-1])), str(stage_pb)]) == 0
    assert f"grown - same: {analysis.WAITS}" in capsys.readouterr().out
    with pytest.raises(ValueError, match="arm same: seeds"):
        analysis.main([str(write(tmp_path / "fewer", new[1:])), str(stage_pb)])
    new[0]["status"] = "killed"
    with pytest.raises(ValueError, match="status killed"):
        analysis.main([str(write(tmp_path / "killed", new)), str(stage_pb)])


def test_healthy_runs_pass() -> None:
    """The three kinds of run have no problem."""
    control = record("grown", 0)
    same, spread = record("same", 0), record("spread", 0)
    assert health.run_problems(same, "", control, [spread, repeat()]) == []
    assert health.run_problems(spread, "", control, [same, repeat()]) == []
    assert health.run_problems(repeat(), "", control, [same, spread]) == []


def change(path: str, value: Any) -> Callable[[dict[str, Any]], None]:
    """A function that sets one entry of a record, given as ``key/key/...``."""
    def apply(run: dict[str, Any]) -> None:
        *parents, last = [int(part) if part.lstrip("-").isdigit() else part for part in path.split("/")]
        for parent in parents:
            run = run[parent]
        run[last] = value
    return apply


@pytest.mark.parametrize(("fault", "found"), [
    (change("status", "killed"), "status killed"),
    (change("config/adam_lr", 1e-2), "option adam_lr"),
    (change("config/stats_batches", 8), "option stats_batches"),
    (change("hidden_widths", [64, 0, 0, 450, 0, 32, 32, 0]), "widths"),
    (change("config/hidden_widths", "1,1,1,1,1,1,1,1"), "the widths asked for"),
    (change("final_parameters", 5), "parameters"),
    (change("epochs/7/parameters", 5), "parameters"),
    (change("growth", [{"rejected": True}]), "the network grew"),
    (change("epochs/7/parameters_after_growth", 5), "the network grew"),
    (change("epochs/7/lr", 0.5), "learning rates"),
    (change("epochs/7/train_loss", None), "not finite"),
    (change("epochs/-1/train_loss", 3.0), "did not fall"),
    (change("final_test/accuracy", 0.1), "the final test is not the last epoch's"),
    (change("final_ablation", {"error": "x"}), "no final ablation"),
    (change("final_ablation/check/loss", 7.0), "changed the network"),
    (change("data_order/3", "other"), "not that of index 508"),
    (change("data_order", ["same"] * EPOCHS), "not one digest per epoch"),
    (change("environment/host", "margpu020"), "ran on margpu020"),
    (change("environment/gpu", "Tesla"), "GPU Tesla"),
    (change("epochs", []), "epochs missing"),
    (change("hidden_widths", None), "unreadable record"),
])
def test_faults_are_found(fault: Callable[[dict[str, Any]], None], found: str) -> None:
    """Each fault in the record of a fixed-width run is reported."""
    run = record("same", 0)
    fault(run)
    problems = health.run_problems(run, "", record("grown", 0), [record("spread", 0)])
    assert [problem for problem in problems if found in problem], problems


@pytest.mark.parametrize(("fault", "found"), [
    (change("epochs/49/test_loss", 0.5), "/epochs[49]/test_loss"),
    (change("growth/2/added_neurons", 31), "/growth[2]/added_neurons"),
    (change("final_ablation/check/loss", 7.0), "/final_ablation/check/loss"),
    (change("config/selection_cap", 8), "option selection_cap"),
    (change("environment/host", "margpu020"), "the control's node"),
])
def test_faults_of_the_repeat_are_found(fault: Callable[[dict[str, Any]], None], found: str) -> None:
    """The repeat must be the control bit for bit."""
    run = repeat()
    fault(run)
    problems = health.run_problems(run, "", record("grown", 0), [])
    assert [problem for problem in problems if found in problem], problems


def test_logs_are_read() -> None:
    """A missing log and a suspicious one are problems."""
    run, control = record("same", 0), record("grown", 0)
    assert health.run_problems(run, None, control, []) == ["no log"]
    assert health.run_problems(run, "RuntimeError: cusolver", control, []) == ["Error", "cusolver"]


def test_health_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A complete folder passes; a missing run, and runs of two commits, do not. No result is printed."""
    new = [record("same", 0, 0.8765), record("spread", 0, 0.8765), repeat()]
    stage_pb = write(tmp_path / "pb", [record("grown", 0)])
    logs = tmp_path / "logs"
    logs.mkdir()
    for index in (498, 508, 518):
        (logs / f"bn-followup-1_{index}.err").write_text("")
    folder = write(tmp_path / "runs", new)
    assert health.main([str(folder), str(logs), str(stage_pb), "--expect", "498,508,518"]) == 0
    printed = capsys.readouterr().out
    assert printed.count("PASS") == 3 and "8765" not in printed and "87.65" not in printed
    assert health.main([str(folder), str(logs), str(stage_pb), "--expect", "498-499,508,518"]) == 1
    assert "index 499: 0 runs, expected 1" in capsys.readouterr().out
    other = copy.deepcopy(new)
    other[0]["environment"]["gromo_sha"] = "other"
    assert health.main([str(write(tmp_path / "other", other)), str(logs), str(stage_pb),
                        "--expect", "498,508,518"]) == 1
