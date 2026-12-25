"""Tests of ``procedure_analysis.py`` and ``procedure_health.py`` on synthetic records. No model is built.

Usage::

    python -m pytest experiments/bn_growth/checks/test_procedure_analysis.py

``procedure_compare.py`` applies the same health functions to the harness's own
records, so that the layout assumed here cannot drift from the real one.
"""

from __future__ import annotations

import copy
import json
import math
import statistics
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import procedure_analysis as analysis  # noqa: E402
import procedure_health as health  # noqa: E402
import width_analysis  # noqa: E402


EPOCHS = 50
SEEDS = analysis.SEEDS
#: Zero-mean differences between the six seeds, with a standard deviation of 1.
_RAW = (-2.5, 2.5, -1.5, 1.5, -0.5, 0.5)
UNIT_NOISE = tuple(value / statistics.stdev(_RAW) for value in _RAW)
#: Half-width of the 95% interval of a mean over six seeds for a standard deviation of 1.
UNIT_HALF_WIDTH = 2.570582 / math.sqrt(6)
#: The control of the synthetic records: the sequence of seed 0.
BLOCKS = (0, 0, 6, 2, 5, *(2,) * 15)
AMOUNTS = (32,) * 14 + (27, 27, 32, 21, 32, 17)
BASE = {
    "model": "resnet18", "optimizer": "adam", "epochs": EPOCHS, "growth_every": 2, "last_growth_epoch": 40,
    "max_added_neurons": 32, "statistical_threshold": 1e-3, "selection_cap": 16, "force_layers": None,
    "keep_optimizer_state": False, "limit_test_batches": None, "replicate_tag": None, "stats_batches": 16,
    "output_dir": "somewhere",
}


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def values(effects: Mapping[tuple[str, ...], float], deviation: float = 0.0) -> dict[str, list[float]]:
    """Accuracies per arm and seed in which each set of changes adds its effect.

    ``deviation`` is that of every main effect between seeds.
    """
    result = {}
    for arm, setting in analysis.ARMS.items():
        present = {change for change, level in zip(analysis.CHANGES, setting) if level}
        added = sum(size for changes, size in effects.items() if set(changes) <= present)
        result[arm] = [90 + 0.3 * seed + added + deviation * noise * len(present)
                       for seed, noise in enumerate(UNIT_NOISE)]
    return result


def test_effects_and_interactions_by_hand() -> None:
    """Every effect averages the four paired differences that isolate its change."""
    accuracy = {arm: [float(2**position)] * 6 for position, arm in enumerate(analysis.ARMS)}
    # C 1, G 2, T 4, K 8, GT 16, GK 32, TK 64, GTK 128.
    assert analysis.change_effect(accuracy, "spread") == [((2 - 1) + (16 - 4) + (32 - 8) + (128 - 64)) / 4] * 6
    assert analysis.change_effect(accuracy, "early") == [((4 - 1) + (16 - 2) + (64 - 8) + (128 - 32)) / 4] * 6
    assert analysis.change_effect(accuracy, "kept") == [((8 - 1) + (32 - 2) + (64 - 4) + (128 - 16)) / 4] * 6
    assert analysis.change_effect(accuracy, "spread", {"early": 1}) == [((16 - 4) + (128 - 64)) / 2] * 6
    assert analysis.change_effect(accuracy, "spread", {"early": 1, "kept": 0}) == [16.0 - 4] * 6
    expected = [((16 - 4 + 128 - 64) - (2 - 1 + 32 - 8)) / 2] * 6
    assert analysis.interaction(accuracy, "spread", "early") == expected
    assert analysis.interaction(accuracy, "early", "spread") == expected


@pytest.mark.parametrize(("change", "mean", "expected"), [
    ("spread", 0.55 + 0.21, "collects most"), ("spread", 0.55 + 0.19, "collects part"),
    ("spread", 0.21, "collects part"), ("spread", 0.19, "unclear"), ("spread", 0.11, "unclear"),
    ("spread", 0.09, "does not collect"), ("spread", -0.19, "does not collect"),
    ("spread", -0.21, "does not collect (a loss)"),
    ("early", 0.21, "helps"), ("early", 0.19, "unclear"), ("early", 0.01, "unclear"),
    ("early", -0.01, "no gain worth having"), ("early", -0.19, "no gain worth having"), ("early", -0.21, "hurts"),
    ("kept", 0.21, "helps"), ("kept", -0.01, "no gain worth having"), ("kept", -0.21, "hurts"),
])
def test_verdicts(change: str, mean: float, expected: str) -> None:
    """The planned rules, just inside and just outside each limit, with a half-width of 0.2."""
    result = analysis.decide(values({(change,): mean}, 0.2 / UNIT_HALF_WIDTH))
    assert result["verdicts"][change] == expected == result["averages"][change]
    assert not result["interactions"]
    if change == "spread":
        assert result["next"] == analysis.NEXT[expected]
    else:
        assert result["adopted"][change] is (expected == "helps")


SPREAD, EARLY, KEPT = ("spread",), ("early",), ("kept",)


@pytest.mark.parametrize(("effects", "pairs", "verdicts", "adopted"), [
    # Early growth helps only with the spread sequence, which collects most of the prize either way.
    ({SPREAD: 0.9, (*SPREAD, *EARLY): 0.6}, [["spread", "early"]],
     {"spread": "collects most", "early": "helps", "kept": "no gain worth having"}, {"early": True, "kept": False}),
    # It helps only on the control's sequence, which later runs use: placement collects a part, then costs.
    ({SPREAD: 0.4, EARLY: 0.5, (*SPREAD, *EARLY): -0.5}, [["spread", "early"]],
     {"spread": "does not collect (a loss)", "early": "helps", "kept": "no gain worth having"},
     {"early": True, "kept": False}),
    # Each change helps only without the other: two choices.
    ({EARLY: 0.5, KEPT: 0.5, (*EARLY, *KEPT): -0.6}, [["early", "kept"]],
     {"spread": "does not collect", "early": None, "kept": None}, {"early": None, "kept": None}),
    # Each helps only with the other: neither or both.
    ({EARLY: -0.1, KEPT: -0.1, (*EARLY, *KEPT): 0.8}, [["early", "kept"]],
     {"spread": "does not collect", "early": None, "kept": None}, {"early": None, "kept": None}),
    # Both help, less together: one setting.
    ({EARLY: 0.8, KEPT: 0.8, (*EARLY, *KEPT): -0.3}, [["early", "kept"]],
     {"spread": "does not collect", "early": "helps", "kept": "helps"}, {"early": True, "kept": True}),
    # Keeping the state helps only with early growth, which helps anyway.
    ({SPREAD: 0.4, EARLY: 0.5, (*EARLY, *KEPT): 0.4}, [["early", "kept"]],
     {"spread": "collects part", "early": "helps", "kept": "helps"}, {"early": True, "kept": True}),
    # Two interactions share a question.
    ({SPREAD: 0.9, (*SPREAD, *EARLY): 0.6, (*SPREAD, *KEPT): 0.6}, [["spread", "early"], ["spread", "kept"]],
     {"spread": None, "early": None, "kept": None}, {"early": None, "kept": None}),
])
def test_interactions(effects: dict[tuple[str, ...], float], pairs: list[list[str]], verdicts: dict[str, Any],
                      adopted: dict[str, Any]) -> None:
    """Answers at each level of the other change replace the averages, and conflicts go to the user."""
    accuracy = values(effects, 0.01)
    for arm in accuracy:
        # Interactions need some spread between seeds too.
        accuracy[arm] = [value + 0.001 * (len(arm) * seed % 5) for seed, value in enumerate(accuracy[arm])]
    result = analysis.decide(accuracy)
    assert result["interactions"] == pairs
    assert result["verdicts"] == verdicts
    assert result["adopted"] == adopted
    assert result["next"] == analysis.NEXT.get(verdicts["spread"], analysis.USER_DECIDES)
    assert set(result["conditional"]) == {f"{a} by {b}" for pair in pairs for a, b in (pair, pair[::-1])}


def unclear_placement(kept_on_spread: float) -> dict[str, Any]:
    """The decision when keeping the state costs or gains only with the spread sequence, and placement is unclear."""
    accuracy = values({SPREAD: 0.1, KEPT: -0.1, (*SPREAD, *KEPT): kept_on_spread}, 0.25 / UNIT_HALF_WIDTH)
    accuracy["GK"] = [value + 0.001 * (seed % 2) for seed, value in enumerate(accuracy["GK"])]
    result = analysis.decide(accuracy)
    assert result["interactions"] == [["spread", "kept"]]
    assert result["next"] == analysis.USER_DECIDES
    return result


def test_adoption_when_placement_is_unclear() -> None:
    """A change that helps on neither sequence is not adopted, even if its two answers differ."""
    result = unclear_placement(-0.4)
    assert [entry["answer"] for entry in result["conditional"]["kept by spread"]] == ["no gain worth having", "hurts"]
    assert result["conditional"]["spread by kept"][0]["answer"] == "unclear" == result["verdicts"]["spread"]
    assert result["verdicts"]["kept"] is None and result["adopted"]["kept"] is False
    # Helping on the spread sequence only: it depends on the sequence, which the user chooses.
    accuracy = values({SPREAD: -0.05, KEPT: 0.1, (*SPREAD, *KEPT): 0.2}, 0.2 / UNIT_HALF_WIDTH)
    accuracy["GK"] = [value + 0.001 * (seed % 2) for seed, value in enumerate(accuracy["GK"])]
    result = analysis.decide(accuracy)
    assert [entry["answer"] for entry in result["conditional"]["kept by spread"]] == ["unclear", "helps"]
    assert [entry["answer"] for entry in result["conditional"]["spread by kept"]] == ["does not collect", "unclear"]
    assert result["adopted"]["kept"] is None


def test_consistent_settings_with_an_unclear_placement() -> None:
    """If placement is unclear, both sequences stay possible, and a change that helps on both is still adopted."""
    always = {"spread": ["unclear", "unclear"], "early": ["helps", "helps"]}
    assert analysis.consistent_settings("spread", "early", always) == [(0, 1), (1, 1)]
    mixed = {"spread": ["collects most", "unclear"], "early": ["hurts", "helps"]}
    assert analysis.consistent_settings("spread", "early", mixed) == [(1, 1)]


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def grown(arm: str, seed: int, accuracy: float) -> dict[str, Any]:
    """A finished grown run. Earlier epochs and other readouts differ from the last epoch's accuracy."""
    spread, early, kept = analysis.ARMS[arm]
    blocks, amounts = (health.SPREAD_BLOCKS, health.SPREAD_AMOUNTS) if spread else (BLOCKS, AMOUNTS)
    dates = range(1, 21) if early else range(2, 41, 2)
    config = BASE | {"seed": seed, "followup_index": 315 + seed}
    widths, opened, growth = [0] * 8, set(), []
    for number, (date, block, amount) in enumerate(zip(dates, blocks, amounts)):
        widths[block] += amount
        event = {
            "layer_index": block, "added_neurons": amount, "rejected": False, "amplitude": 0.5, "forced": arm != "C",
            "free_choice_index": 2, "first_order_improvements": [0.1] * 8, "new_neuron_improvements": [0.1] * 8,
            "line_search": [1.0, 0.9], "gap_eval": 1e-8, "gap_train": 0.0, "epoch": date, "seconds": 20.0 + seed,
            "parameters": width_analysis.parameters(widths), "peak_memory_gib": 3.0,
            "neuron_steps": [{"step": step, "active": [0.5]} for step in health.NEURON_STEPS
                             if step <= 390 * ((list(dates)[number + 1] if number < 19 else EPOCHS) - date)],
        }
        rule = {"cap": 16, "scores": [0.1 * (number + 1)] * 7 + [0.0], "index": block if not spread else 2}
        if arm == "C":
            event["capped_selection"] = rule
        else:
            event |= {"requested_neurons": amount, "zero_amplitude_wins": number == 19,
                      "directions_below_threshold": 4 if block in (3, 7) else int(block == 2),
                      "control_rule": rule | {"threshold": 1e-3}}
        if number == 0 and spread:
            event["control_rule"] = {"cap": 16, "threshold": 1e-3, "scores": [0.1] * 7 + [0.0], "index": 0}
        if kept:
            extended = 4 if block in opened else 0
            event["optimizer_state"] = {"kept": 14 + 6 * len(opened) - extended, "extended": extended,
                                        "fresh": 6 * (8 - len(opened))}
        opened.add(block)
        growth.append(event)
    result = finished(config, accuracy, seed, width_analysis.parameters(widths))
    result["growth"] = growth
    for epoch in result["epochs"]:
        installed = [event["parameters"] for event in growth if event["epoch"] < epoch["epoch"]]
        epoch["parameters"] = max(installed, default=width_analysis.EMPTY_PARAMETERS)
    result["final_ablation"]["events"] = [
        {"loss": 0.5, "accuracy": 0.5, "recalibrated_loss": 0.5, "events": [number],
         "recalibrated_accuracy": accuracy - 0.01 - 0.001 * number} for number in range(20)]
    if arm == "C":
        result["environment"] = {"host": "margpu020", "gpu": "NVIDIA GeForce RTX 2080 Ti"}
        del result["data_order"]
        return result
    index = analysis.FIRST_INDEX + 6 * analysis.NEW_ARMS.index(arm) + seed
    config |= {"followup_index": index, "selection_cap": None, "statistical_threshold": 0.0,
               "keep_optimizer_state": bool(kept), "force_layers": ",".join(map(str, blocks)),
               "growth_amounts": ",".join(map(str, amounts)), "growth_every": 1 if early else 2,
               "last_growth_epoch": 20 if early else 40, "control_image_order": "2,40" if early else None,
               "branch_canary": False, "branch_skip": "", "hidden_widths": None}
    return result


def finished(config: dict[str, Any], accuracy: float, seed: int, parameters: int) -> dict[str, Any]:
    """What the records of grown and of fixed-width runs share."""
    epochs = [{"epoch": epoch, "lr": 1e-3 * (EPOCHS - epoch), "train_loss": 2.0 / epoch, "train_accuracy": 0.5,
               "test_loss": 1.0 / epoch if epoch != 30 else 0.001,
               "test_accuracy": accuracy - 0.001 * (EPOCHS - epoch) if epoch > 2 else 0.1 * epoch,
               "parameters": parameters, "seconds": 60.0 + seed, "peak_memory_gib": 2.0}
              for epoch in range(1, EPOCHS + 1)]
    final = {"loss": epochs[-1]["test_loss"], "accuracy": accuracy}
    return {
        "run": f"run {config['followup_index']}", "config": config, "status": "done", "epochs": epochs,
        "final_test": final, "final_parameters": parameters, "seconds": 1800.0, "growth": [],
        "data_order": [f"{seed} {epoch}" for epoch in range(EPOCHS)],
        "final_ablation": {"reference": final | {"recalibrated_loss": 0.4, "recalibrated_accuracy": accuracy - 0.01},
                           "events": [], "groups": {}, "check": dict(final)},
        "environment": {"host": "margpu030", "gpu": "NVIDIA GeForce RTX 2080 Ti", "gpu_uuid": "x", "driver": "1",
                        "cudnn": 1, "gromo_sha": "new", "torch": "2"},
    }


def fixed(arm: str, seed: int, accuracy: float) -> dict[str, Any]:
    """A finished fixed-width run, ``F`` or ``E``."""
    widths = width_analysis.grown_widths(grown("C", seed, 0.9))
    if arm == "E":
        widths = width_analysis.spread(widths)
    first = width_analysis.FIRST_INDEX[analysis.FIXED[arm]]
    result = finished(BASE | {"seed": seed, "followup_index": first + seed}, accuracy, seed,
                      width_analysis.parameters(widths))
    return result | {"hidden_widths": widths}


def replay(accuracy: float = 0.9) -> dict[str, Any]:
    """The replay of the control of seed 1 through the options of the new arms."""
    result, model = grown("C", 1, accuracy), grown("K", 1, accuracy)
    for event, new in zip(result["growth"], model["growth"]):
        rule = event.pop("capped_selection")
        event |= {name: new[name] for name in health.NEW_FIELDS} | {"control_rule": rule | {"threshold": 1e-3}}
        event |= {"forced": True, "free_choice_index": 5}
    result["config"] = model["config"] | {"followup_index": 561, "keep_optimizer_state": False}
    return result | {name: model[name] for name in ("environment", "data_order")}


def stage(effects: Mapping[tuple[str, ...], float], deviation: float = 0.3) -> dict[str, dict[int, dict[str, Any]]]:
    """Every arm of the stage by seed. ``E`` is 1.1 points above ``F``."""
    accuracy = values(effects, deviation)
    runs = {arm: {seed: grown(arm, seed, accuracy[arm][seed] / 100) for seed in SEEDS} for arm in analysis.ARMS}
    for arm, level in (("F", 91.3), ("E", 92.4)):
        runs[arm] = {seed: fixed(arm, seed, (level + 0.3 * seed) / 100) for seed in SEEDS}
    return runs


def write(folder: Path, records: list[dict[str, Any]]) -> Path:
    """Write records to a folder, under the control's names if they are controls."""
    folder.mkdir()
    for run in records:
        index = run["config"]["followup_index"]
        name = width_analysis.STAGE_PB_NAME.format(seed=index - 315) if index < 498 else f"{index}.json"
        (folder / name).write_text(json.dumps(run))
    return folder


def folders(path: Path, runs: dict[str, dict[int, dict[str, Any]]]) -> list[str]:
    """The three folders that the analysis reads."""
    new = [run for arm in analysis.NEW_ARMS for run in runs[arm].values()]
    return [str(write(path / "runs", [*new, replay()])),
            str(write(path / "fixed", [run for arm in analysis.FIXED for run in runs[arm].values()])),
            str(write(path / "pb", list(runs["C"].values())))]


def test_analysis_from_the_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Records go to their arms, the replay is left out, and an incomplete set is refused."""
    paths = folders(tmp_path, stage({SPREAD: 0.88, EARLY: 0.4}, 0.1))
    assert analysis.main([*paths, "--output", str(tmp_path / "result.json")]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("spread: collects most\nearly: helps\nkept: no gain worth having\n"
                              "adopted for later runs, early: yes\nadopted for later runs, kept: no\n"
                              "next: choice of block")
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["share of the prize"] == {"on average": pytest.approx(0.8)}
    # Early growth is adopted, so the gap is that of the spread sequence on early dates.
    assert result["gap to E"] == ["GT"] and "\ngap still left to E: E - GT +" in printed
    # Ten events in stage 3, three in the first block of stage 2.
    assert result["events"]["G"]["of which below TINY's threshold"] == 4 * 10 + 3
    assert result["events"]["G"]["the same in stage 3"] == 4 * 10
    assert result["events"]["T"]["events where the control's rule agrees"] == 120
    assert result["events"]["T"]["events where amplitude 0 had the lowest loss"] == 6
    assert set(result["stage 3 ablations"]) == {"G", "GT", "GK", "GTK"}
    assert result["stage 3 ablations"]["G"]["event 3 S3B0"] == pytest.approx(0.3)
    assert len(result["stage 3 ablations"]["G"]) == 10
    (Path(paths[0]) / "530.json").unlink()
    with pytest.raises(ValueError, match="arm T: seeds"):
        analysis.main(paths)
    killed = grown("T", 5, 0.9) | {"status": "killed"}
    (Path(paths[0]) / "530.json").write_text(json.dumps(killed))
    with pytest.raises(ValueError, match="status killed"):
        analysis.main(paths)


def test_report_of_an_interaction() -> None:
    """The answers that replace the averages are printed with their estimates, at the right settings."""
    runs = stage({SPREAD: 0.9, (*SPREAD, *EARLY): 0.44}, 0.01)
    result = analysis.analyse(runs)
    lines = analysis.report(result).splitlines()
    assert lines[:3] == ["spread: collects most", "early: helps", "kept: no gain worth having"]
    assert lines[6].startswith("gap still left to E: E - GT ") and not lines[7]
    assert lines[8].startswith("spread and early interact: +0.4400 [")
    expected = (("spread without early", "collects most", "+0.9000"), ("spread with early", "collects most", "+1.3400"),
                ("early without spread", "no gain worth having", "+0.0000"), ("early with spread", "helps", "+0.4400"))
    for line, (setting, answer, mean) in zip(lines[9:13], expected, strict=True):
        assert line.strip().replace("-0.0000", "+0.0000").startswith(f"{setting}: {answer}, {mean} ["), line
    assert lines[13] == "  these replace the averages: spread, collects most; early, helps"
    share = result["share of the prize"]
    assert share == {"on average": pytest.approx(1.12 / 1.1), "without early": pytest.approx(0.9 / 1.1),
                     "with early": pytest.approx(1.34 / 1.1)}


def test_gap_names_every_arm_left_open() -> None:
    """An adoption that is left to the user leaves several arms to start from."""
    assert analysis.gap_arms({"early": True, "kept": False}) == ["GT"]
    assert analysis.gap_arms({"early": False, "kept": None}) == ["G", "GK"]
    assert analysis.gap_arms({"early": None, "kept": None}) == ["G", "GT", "GK", "GTK"]


def test_contrasts_and_readouts() -> None:
    """Costs and single changes compare the right arms, and the lowest test loss is not the last."""
    result = analysis.analyse(stage({SPREAD: 0.8, EARLY: 0.4, KEPT: 0.1}, 0.0001))
    primary = result["contrasts"]["final test accuracy, points"]
    means = {name: entry["estimate"].mean for name, entry in primary.items()}
    expected = {"effect of spread": 0.8, "G - C": 0.8, "T - C": 0.4, "K - C": 0.1, "F - C": 1.3, "F - T": 0.9,
                "F - K": 1.2, "F - TK": 0.8, "E - G": 1.6, "E - GT": 1.2, "E - GK": 1.5, "E - GTK": 1.1, "E - F": 1.1,
                "interaction spread x early": 0}
    for name, value in expected.items():
        assert means[name] == pytest.approx(value, abs=1e-6), name
    assert len(means) == 3 + 3 + 3 + 8 + 1
    assert set(result["values"]["lowest test loss"]["C"]) == {0.001}
    assert set(result["values"]["final test loss"]["C"]) == {1 / 50}


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


def references() -> dict[str, dict[int, dict[str, Any]]]:
    """The control and the fixed-width runs of every seed."""
    return {"C": {seed: grown("C", seed, 0.9) for seed in SEEDS},
            **{arm: {seed: fixed(arm, seed, 0.9) for seed in SEEDS} for arm in analysis.FIXED}}


@pytest.mark.parametrize("arm", analysis.NEW_ARMS)
def test_healthy_runs_pass(arm: str) -> None:
    """A run as planned has no problem, with its partner there or not."""
    run = grown(arm, 0, 0.9)
    assert health.run_problems(run, "", references(), []) == []
    assert health.run_problems(run, "", references(), [grown(other, 0, 0.9) for other in analysis.NEW_ARMS]) == []
    assert health.run_problems(replay(), "", references(), []) == []


def change(path: str, value: Any) -> Callable[[dict[str, Any]], None]:
    """A function that sets one entry of a record, given as ``key/key/...``."""
    def apply(run: dict[str, Any]) -> None:
        *parents, last = [int(part) if part.lstrip("-").isdigit() else part for part in path.split("/")]
        for parent in parents:
            run = run[parent]
        run[last] = value
    return apply


@pytest.mark.parametrize(("arm", "fault", "found"), [
    ("G", change("status", "killed"), "status killed"),
    ("G", change("config/stats_batches", 8), "option stats_batches"),
    ("G", change("config/statistical_threshold", 1e-3), "option statistical_threshold"),
    ("G", change("config/selection_cap", 16), "option selection_cap"),
    ("G", change("config/growth_amounts", "1"), "option growth_amounts"),
    ("G", change("config/hidden_widths", "1"), "option hidden_widths"),
    ("T", change("config/control_image_order", None), "option control_image_order"),
    ("K", change("config/keep_optimizer_state", False), "option keep_optimizer_state"),
    ("G", change("growth/3/layer_index", 2), "dates, blocks or amounts"),
    ("G", change("growth/3/added_neurons", 31), "dates, blocks or amounts"),
    ("T", change("growth/3/epoch", 5), "dates, blocks or amounts"),
    ("G", lambda run: run["growth"].pop(), "dates, blocks or amounts"),
    ("G", change("growth/19/rejected", True), "installed nothing"),
    ("G", change("growth/19/amplitude", 0.0), "installed nothing"),
    ("G", change("growth/4/requested_neurons", 12), "the records about the control's rule"),
    ("G", change("growth/4/directions_below_threshold", 12), "the records about the control's rule"),
    ("G", change("growth/4/gap_eval", 2e-5), "an installed loss"),
    ("G", change("growth/4/gap_train", None), "an installed loss"),
    ("G", change("growth/4/control_rule/scores/2", None), "not finite"),
    ("G", change("growth/7/parameters", 5), "parameters after an event"),
    ("G", change("final_parameters", 5), "not the size of the fixed-width run"),
    ("G", change("epochs/7/lr", 0.5), "learning rates"),
    ("G", change("epochs/7/train_loss", None), "not finite"),
    ("G", change("epochs/-1/train_loss", 3.0), "did not fall"),
    ("G", change("epochs", []), "epochs missing"),
    ("K", change("growth/3/optimizer_state", None), "was not kept"),
    ("K", change("growth/3/optimizer_state/fresh", 42), "kept for other parameters"),
    ("G", change("growth/3/optimizer_state", {"kept": 62}), "Adam's state was kept"),
    ("T", change("growth/3/neuron_steps", []), "the logged steps"),
    ("G", change("data_order/3", "other"), "not that of index 498"),
    ("G", change("data_order", ["same"] * EPOCHS), "not one digest per epoch"),
    ("G", change("epochs/1/train_loss", 0.99), "the first epochs"),
    ("T", change("epochs/0/test_loss", 0.99), "the first epochs"),
    ("G", change("growth/0/control_rule/scores/1", 0.2), "the scores of the control's rule"),
    ("K", change("growth/0/amplitude", 0.25), "the first install"),
    ("GTK", change("growth/0/line_search/1", 0.8), "the first install"),
    ("G", change("final_ablation", {"error": "x"}), "no final ablation"),
    ("G", change("final_ablation/check/loss", 7.0), "changed the network"),
    ("G", lambda run: run["final_ablation"]["events"].pop(), "left out an event"),
    ("G", change("environment/host", "margpu020"), "ran on margpu020"),
    ("G", change("environment/gpu", "Tesla"), "GPU Tesla"),
    ("G", change("config/followup_index", 562), "neither an arm nor the replay"),
    ("G", change("config/seed", 1), "neither an arm nor the replay"),
    ("G", change("growth", None), "unreadable record"),
])
def test_faults_are_found(arm: str, fault: Callable[[dict[str, Any]], Any], found: str) -> None:
    """Each fault in the record of a run is reported."""
    run = grown(arm, 0, 0.9)
    fault(run)
    problems = health.run_problems(run, "", references(), [grown("GT", 0, 0.9)])
    assert [problem for problem in problems if found in problem], problems


def test_later_differences_are_no_faults() -> None:
    """After the shared epochs, an arm is not compared with the control."""
    late, early = grown("G", 0, 0.9), grown("T", 0, 0.9)
    late["epochs"][2]["train_loss"] = early["epochs"][1]["train_loss"] = 0.99
    early["growth"][0]["control_rule"]["scores"][0] = 0.3
    assert health.run_problems(late, "", references(), []) == []
    assert health.run_problems(early, "", references(), []) == []


def test_a_bad_first_event_is_reported_on_both_runs() -> None:
    """The first install of a pair of arms, and the first scores of the early arms, name the runs to look at."""
    bad = grown("T", 0, 0.9)
    bad["growth"][0]["control_rule"]["scores"][3] = 0.1026
    others = {arm: grown(arm, 0, 0.9) for arm in ("GT", "TK", "GTK", "G")}
    problems = health.run_problems(bad, "", references(), list(others.values()))
    scores = "the first scores of the control's rule are not those of index"
    assert problems == ["the first install with and without Adam's state (index 549): 1 differences, "
                        "first /control_rule/scores[3]", *(f"{scores} {index}" for index in (537, 549, 555))]
    problems = health.run_problems(others["GT"], "", references(), [bad, others["TK"], others["GTK"], others["G"]])
    assert problems == [f"{scores} 525"]
    late = grown("G", 0, 0.9)
    late["growth"][0]["line_search"][1] = 0.8
    assert health.run_problems(late, "", references(), [grown("GK", 0, 0.9)]) == [
        "the first install with and without Adam's state (index 543): 1 differences, first /line_search[1]"]


@pytest.mark.parametrize(("fault", "found"), [
    (change("epochs/49/test_loss", 0.5), "/epochs[49]/test_loss"),
    (change("growth/19/line_search/0", 0.5), "/growth[19]/line_search[0]"),
    (change("growth/7/control_rule/scores/3", 0.5), "epoch 16: the scores of the control's rule"),
    (change("growth/7/control_rule/index", 3), "epoch 16: the scores of the control's rule"),
    (change("growth/7/new_neuron_improvements/2", 0.5), "event 7: new_neuron_improvements"),
    (change("final_ablation/events/3/loss", 7.0), "/final_ablation/events[3]/loss"),
    (change("config/stats_batches", 8), "option stats_batches"),
    (change("config/seed", 0), "the replay of seed 0"),
    (change("data_order/3", "other"), "not that of index 499"),
    (change("environment/host", "margpu020"), "the control's node"),
    (lambda run: run["growth"].pop(), "events missing"),
])
def test_faults_of_the_replay_are_found(fault: Callable[[dict[str, Any]], Any], found: str) -> None:
    """The replay must be the control bit for bit."""
    run = replay()
    fault(run)
    problems = health.run_problems(run, "", references(), [])
    assert [problem for problem in problems if found in problem], problems


def test_logs_are_read() -> None:
    """A missing log and a suspicious one are problems."""
    assert health.run_problems(grown("G", 0, 0.9), None, references(), []) == ["no log"]
    assert health.run_problems(grown("G", 0, 0.9), "RuntimeError: cusolver", references(), []) == ["Error", "cusolver"]


def test_health_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A complete folder passes; a missing run, and runs of two commits, do not. No result is printed."""
    known = references()
    new = [grown("G", 0, 0.8765), grown("GK", 0, 0.8765), replay()]
    stage_pb = write(tmp_path / "pb", list(known["C"].values()))
    widths = write(tmp_path / "fixed", [run for arm in analysis.FIXED for run in known[arm].values()])
    logs = tmp_path / "logs"
    logs.mkdir()
    for index in (519, 543, 561):
        (logs / f"bn-followup-1_{index}.err").write_text("")
    folder = write(tmp_path / "runs", new)
    rest = [str(logs), str(widths), str(stage_pb), "--expect"]
    assert health.main([str(folder), *rest, "519,543,561"]) == 0
    printed = capsys.readouterr().out
    assert printed.count("PASS") == 3 and "8765" not in printed and "87.65" not in printed
    assert "would have won 1 of 20 events, first install compared with index 543 |" in printed
    (tmp_path / "alone").mkdir()
    (tmp_path / "alone" / "543.json").write_text((folder / "543.json").read_text())
    assert health.main([str(tmp_path / "alone"), *rest, "543"]) == 0
    assert "first install not compared" in capsys.readouterr().out
    # A repeated run: the log of the discarded attempt must be moved away.
    (logs / "older").mkdir()
    (logs / "older" / "bn-followup-0_519.err").write_text("")
    assert health.main([str(folder), *rest, "519,543,561"]) == 1
    assert "2 logs, of which only one can be this run's" in capsys.readouterr().out
    (logs / "older" / "bn-followup-0_519.err").unlink()
    assert health.main([str(folder), *rest, "519-520,543,561"]) == 1
    assert "index 520: 0 runs, expected 1" in capsys.readouterr().out
    other = copy.deepcopy(new)
    other[0]["environment"]["gromo_sha"] = "other"
    assert health.main([str(write(tmp_path / "other", other)), *rest, "519,543,561"]) == 1


def test_spread_amounts() -> None:
    """The amounts of seed 0 are the plan's, and those of any widths add up to them."""
    assert health.spread_amounts([11, 23, 45, 90, 11, 23, 45, 90]) == health.SPREAD_AMOUNTS
    for widths in ([10, 19, 38, 77, 10, 19, 38, 77], [11, 22, 43, 87, 11, 22, 43, 87]):
        amounts = health.spread_amounts(widths)
        assert [sum(amount for block, amount in zip(health.SPREAD_BLOCKS, amounts) if block == number)
                for number in range(8)] == widths
        assert max(amounts) <= 32 and min(amounts) > 0
