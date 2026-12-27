"""Tests of ``early_blocks_analysis.py`` and ``early_blocks_health.py`` on synthetic records. No model is built.

Usage::

    python -m pytest experiments/bn_growth/checks/test_early_blocks_analysis.py

``early_blocks_compare.py`` applies the same health functions to the harness's own
records, so that the layout assumed here cannot drift from the real one.
"""

from __future__ import annotations

import copy
import itertools
import json
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import early_blocks_analysis as analysis  # noqa: E402
import early_blocks_health as health  # noqa: E402
import test_opening_analysis as opening  # noqa: E402
import width_analysis  # noqa: E402
from test_procedure_analysis import UNIT_HALF_WIDTH, UNIT_NOISE, change, write  # noqa: E402


SEEDS = analysis.SEEDS
KNOWN = {"E": 92.4, "GD": 91.4, "GT": 91.3, "T": 91.2}
MIDPOINT = 91.9
LEVELS = {"B": 92.35, "W": 91.4, "N": 91.7}
#: The openings of the arms at the widths of seed 0, written out: block, first and last-plus-one channel, epoch.
FIRST = [(0, 0, 11), (1, 0, 23), (2, 0, 23), (3, 0, 32), (4, 0, 11), (5, 0, 23), (6, 0, 23), (7, 0, 32)]
LATER = [(3, 32, 52, 9), (7, 32, 52, 10), (2, 23, 36, 11), (6, 23, 36, 12), (3, 52, 68, 13), (7, 52, 68, 14),
         (2, 36, 45, 15), (6, 36, 45, 16), (3, 68, 81, 17), (7, 68, 81, 18), (3, 81, 90, 19), (7, 81, 90, 20)]
WHOLE = [(0, 0, 11, 1), (1, 0, 23, 2), (2, 0, 45, 3), (3, 0, 90, 4), (4, 0, 11, 5), (5, 0, 23, 6), (6, 0, 45, 7),
         (7, 0, 90, 8)]
OPENINGS = {"B": [*((*channels, 0) for channels in FIRST), *LATER], "W": WHOLE,
            "N": [(*channels, 0) for channels in FIRST]}
SEQUENCE = {"open_layers": "0,1,2,3,4,5,6,7,3,7,2,6,3,7,2,6,3,7,3,7",
            "open_amounts": "11,23,23,32,11,23,23,32,20,20,13,13,16,16,9,9,13,13,9,9"}
OPTIONS = {
    "B": SEQUENCE | {"open_epochs": "0,0,0,0,0,0,0,0,9,10,11,12,13,14,15,16,17,18,19,20"},
    "W": {"open_layers": "0,1,2,3,4,5,6,7", "open_amounts": "11,23,45,90,11,23,45,90",
          "open_epochs": "1,2,3,4,5,6,7,8"},
    "N": SEQUENCE | {"open_epochs": "0,0,0,0,0,0,0,0" + ",never" * 12},
}


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def values(new: Mapping[str, float], half_width: float = 0.1) -> dict[str, list[float]]:
    """Accuracies per arm and seed. Every new arm differs from the known ones with this half-width of the interval.

    B and N have opposite noise, so their difference has twice the half-width.
    """
    noise = [half_width / UNIT_HALF_WIDTH * value for value in UNIT_NOISE]
    signs = {"B": 1, "W": 1, "N": -1}
    return ({arm: [level + 0.2 * seed for seed in SEEDS] for arm, level in KNOWN.items()}
            | {arm: [level + 0.2 * seed + signs[arm] * noise[seed] for seed in SEEDS] for arm, level in new.items()})


def answers(new: Mapping[str, float], half_width: float = 0.1) -> dict[str, Any]:
    """The verdicts for these levels of the new arms."""
    return analysis.decide(values(LEVELS | new, half_width))["verdicts"]


def test_contrasts_by_hand() -> None:
    """Every difference has the right arms and sign."""
    levels = {"E": 1.0, "GD": 2.0, "GT": 4.0, "T": 8.0, "B": 16.0, "W": 32.0, "N": 64.0}
    found = {name: set(differences)
             for name, differences in analysis.contrasts({arm: [level] * 6 for arm, level in levels.items()}).items()}
    assert found == {
        "B - midpoint of E and GD": {14.5}, "B - GD": {14.0}, "E - B": {-15.0}, "W - GD": {30.0}, "B - N": {-48.0},
        "N - midpoint of E and GD": {62.5}, "E - GD": {-1.0}, "E - N": {-63.0}, "E - W": {-31.0}, "B - W": {-16.0},
        "N - GT": {60.0}, "N - T": {56.0},
    }


@pytest.mark.parametrize(("level", "expected"), [
    (MIDPOINT + 0.11, analysis.MOST), (MIDPOINT + 0.09, analysis.UNCLEAR), (MIDPOINT - 0.09, analysis.UNCLEAR),
    (MIDPOINT - 0.11, analysis.LESS)])
def test_how_much_early_blocks_recover(level: float, expected: str) -> None:
    """The planned limits, just inside and just outside, with a half-width of 0.1."""
    assert answers({"B": level})["early_blocks"] == expected


@pytest.mark.parametrize(("name", "arm", "limit", "sign"), [
    ("blocks_help", "B", KNOWN["GD"], 1), ("still_lost", "B", KNOWN["E"], -1), ("widening_helps", "W", KNOWN["GD"], 1),
    ("thin_recovers", "N", MIDPOINT, 1)])
def test_yes_or_no_answers(name: str, arm: str, limit: float, sign: int) -> None:
    """Only a whole interval on the right side of the limit is a yes."""
    found = [answers({arm: limit + sign * distance})[name] for distance in (0.11, 0.09, -0.09, -0.11)]
    assert found == [True, False, False, False]


@pytest.mark.parametrize(("gain", "half_width", "expected"), [
    (0.21, 0.1, analysis.PAYS), (0.19, 0.1, analysis.UNCLEAR), (0.11, 0.1, analysis.UNCLEAR),
    (0.09, 0.1, analysis.LITTLE), (-0.5, 0.1, analysis.LITTLE),
    (0.09, 0.05, analysis.LITTLE),
    (0.15, 0.05, analysis.PAYS), (0.0, 0.14, analysis.LITTLE), (0.0, 0.16, analysis.UNCLEAR)])
def test_late_widening(gain: float, half_width: float, expected: str) -> None:
    """The interval of B - N is twice as wide as the others: above 0, or not and below 0.3, or neither."""
    assert answers({"B": 92.0, "N": 92.0 - gain}, half_width)["late_widening"] == expected


def test_midpoint_is_taken_per_seed() -> None:
    """Differences between seeds that B shares with E and GD do not widen the interval."""
    accuracy = values(LEVELS, 0.05)
    for arm in ("B", "E", "GD"):
        accuracy[arm] = [value + 3 * noise for value, noise in zip(accuracy[arm], UNIT_NOISE)]
    assert analysis.decide(accuracy)["verdicts"]["early_blocks"] == analysis.MOST


#: The plan's table: a condition and a row, to be read from the top.
TABLE: tuple[tuple[Callable[[analysis.Verdicts], bool], int], ...] = (
    (lambda found: found.early_blocks == analysis.MOST and found.late_widening == analysis.PAYS, 1),
    (lambda found: found.early_blocks == analysis.MOST and found.late_widening == analysis.LITTLE, 2),
    (lambda found: found.early_blocks == analysis.MOST and found.late_widening == analysis.UNCLEAR, 3),
    (lambda found: found.blocks_help and found.still_lost, 4),
    (lambda found: not found.blocks_help and found.widening_helps, 5),
    (lambda found: found.early_blocks == analysis.LESS and not found.widening_helps, 6),
    (lambda _found: True, 7),
)
WORDS = {1: "let TINY choose block and amount", 2: "stop widening tests at this size", 3: "the user decides",
         4: "widening finished earlier", 5: "fewer and earlier widenings", 6: "a longer schedule",
         7: "the user decides"}


def test_next_steps() -> None:
    """Every combination of answers leads to the first row of the plan's table that applies."""
    seen = set()
    for combination in itertools.product((analysis.MOST, analysis.LESS, analysis.UNCLEAR), *((True, False),) * 3,
                                         (analysis.PAYS, analysis.LITTLE, analysis.UNCLEAR), (True, False)):
        found = analysis.Verdicts(*combination)
        row, step = analysis.next_step(found)
        assert row == next(number for condition, number in TABLE if condition(found)), found
        assert WORDS[row] in step
        assert ("N recovers most, so the user decides" in step) == (row in (4, 5) and found.thin_recovers)
        assert ("run E with 20 restarts first" in step) == (row == 6 and not found.thin_recovers)
        seen.add(row)
    assert seen == set(range(1, 8))


@pytest.mark.parametrize(("new", "row"), [
    ({"B": 92.4, "W": 91.4, "N": 91.9}, 1), ({"B": 92.4, "W": 91.4, "N": 92.4}, 2),
    ({"B": 92.4, "W": 91.4, "N": 92.25}, 3),
    ({"B": 91.9, "W": 91.65, "N": 91.9}, 4), ({"B": 91.4, "W": 91.95, "N": 91.9}, 5),
    ({"B": 91.4, "W": 91.4, "N": 91.9}, 6), ({"B": 91.85, "W": 91.4, "N": 91.9}, 4)])
def test_causes_reach_their_rows(new: Mapping[str, float], row: int) -> None:
    """The losses that the plan predicts for each cause lead to the row it names."""
    assert analysis.decide(values(new))["row"] == row


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def ending(run: dict[str, Any], accuracy: float) -> dict[str, Any]:
    """The run with another accuracy at the end, and the same first 20 epochs."""
    for epoch in run["epochs"][20:]:
        epoch["test_accuracy"] = accuracy - 0.001 * (50 - epoch["epoch"])
    record = run["final_ablation"]
    run["final_test"]["accuracy"] = record["check"]["accuracy"] = record["reference"]["accuracy"] = accuracy
    record["reference"]["recalibrated_accuracy"] = accuracy - 0.01
    for number, entry in enumerate(record["events"]):
        entry["recalibrated_accuracy"] = accuracy - 0.02 - 0.001 * number
    return run


def late(seed: int, accuracy: float = 0.9) -> dict[str, Any]:
    """A run whose channels all open late (``GD``)."""
    run = opening.opened("GD", seed, 0.9)
    run["config"] |= {"batch_size": 128, "limit_train_batches": None}
    run["final_ablation"]["groups"] = {"regrowths": {"events": list(range(8, 20)), "recalibrated_accuracy": 0.0}}
    ending(run, accuracy)["final_ablation"]["groups"]["regrowths"]["recalibrated_accuracy"] = accuracy - 0.05
    return run | {"started_from_growing": ["post_net.4.weight", "post_net.4.bias"]}


def reopened(run: dict[str, Any], openings: list[tuple[int, int, int, int]]) -> dict[str, Any]:
    """The run with other openings (block, first and last-plus-one channel, epoch) and restarts after epochs 1-20."""
    run["growth"] = []
    for number, (block, first, last, date) in enumerate(openings):
        event = {"event": number, "epoch": date, "layer_index": block, "added_neurons": last - first,
                 "channel_range": [first, last], "rejected": False}
        if date > 0:
            epoch = run["epochs"][date - 1]
            event |= {"test_loss_before": epoch["test_loss"], "test_accuracy_before": epoch["test_accuracy"],
                      "test_loss_after": epoch["test_loss"] + 0.25, "test_accuracy_after": epoch["test_accuracy"]}
        run["growth"].append(event)
    run["final_ablation"]["events"] = run["final_ablation"]["events"][:len(openings)]
    opening.with_channels(run, 0.25)
    for event in run["growth"]:
        outputs, width = width_analysis.OUTPUTS[event["layer_index"]], run["hidden_widths"][event["layer_index"]]
        event["channels_installed"]["fan_out_new"] = 1.02 * (outputs / width / 3) ** 0.5
    for epoch in run["epochs"]:
        epoch["optimizer_steps"] = [390 * max(1, epoch["epoch"] - 20)]
    run["open_channels"] = [max(last for grown, _first, last, _date in openings if grown == block)
                            for block in range(8)]
    return run


def early(arm: str, seed: int, accuracy: float = 0.9) -> dict[str, Any]:
    """A run of a new arm. The openings of seed 0 are written out above; those of other seeds follow GD's record."""
    run, known = late(seed), late(seed)
    run["config"] |= {"followup_index": 581 + 6 * "BWN".index(arm) + seed, "open_dates": None, "restart_dates": "1,20"}
    if seed == 0:
        openings, options = OPENINGS[arm], OPTIONS[arm]
    else:
        plan = health.planned(arm, known)
        openings = [(block, *channels, date) for block, channels, date in zip(plan.blocks, plan.ranges(), plan.dates)]
        options = {name: plan.options[name] for name in ("open_layers", "open_amounts", "open_epochs")}
    run["config"] |= options
    if arm != "B":
        run["final_ablation"]["groups"] = {}
    ending(reopened(run, openings), accuracy)
    if arm == "B":
        run["final_ablation"]["groups"]["regrowths"]["recalibrated_accuracy"] = accuracy - 0.03
    return run


def stage(new: Mapping[str, float]) -> dict[str, dict[int, dict[str, Any]]]:
    """Every arm by seed, with these accuracies of the new arms in points."""
    accuracy = values(LEVELS | new)
    builders: dict[str, Callable[[int, float], dict[str, Any]]] = {
        "GD": late, **{arm: lambda seed, level, arm=arm: early(arm, seed, level) for arm in analysis.ARMS},
        **{arm: lambda seed, level, arm=arm: opening.fixed(arm, seed, level) for arm in ("E",)},
        **{arm: lambda seed, level, arm=arm: opening.tiny(arm, seed, level) for arm in ("GT", "T")}}
    return {arm: {seed: build(seed, accuracy[arm][seed] / 100) for seed in SEEDS} for arm, build in builders.items()}


def folders(path: Path, runs: Mapping[str, Mapping[int, dict[str, Any]]]) -> list[str]:
    """The four folders that the analysis reads, with the other runs that they hold."""
    repeat = opening.opened("repeat", 0, 0.9)
    repeat["final_ablation"]["groups"] = {"regrowths": {"recalibrated_accuracy": 0.9 - 0.01 - 0.07}}
    others = [*(opening.opened(arm, seed, 0.9) for arm in ("Z", "GZ") for seed in SEEDS), repeat]
    return [str(write(path / "runs", [run for arm in analysis.ARMS for run in runs[arm].values()])),
            str(write(path / "late", [*runs["GD"].values(), *others])),
            str(write(path / "fixed", [*runs["E"].values(), *(opening.fixed("F", seed, 0.9) for seed in SEEDS)])),
            str(write(path / "procedure", [run for arm in ("GT", "T") for run in runs[arm].values()]))]


def test_analysis_from_the_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Records go to their arms, the repeat of E has its own rows, and an incomplete set is refused."""
    paths = folders(tmp_path, stage({}))
    assert analysis.main([*paths, "--output", str(tmp_path / "result.json")]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("early blocks (B): recovers most of the gap\n"
                              "  B better than GD: True; E better than B: False\n"
                              "earlier widening (W) better than GD: False\n"
                              "late widening (B - N): late widening pays\n"
                              "  N recovers most of the gap: False\n"
                              "row 1: blocks must exist early")
    assert "  E - GD: +1.0000 [+1.0000, +1.0000]" in printed
    assert "late\nwidening costs about twice as much as late blocks" in printed
    assert "  B - N: +0.6500 [+0.4500, +0.8500]" in printed
    result = json.loads((tmp_path / "result.json").read_text())
    lost = result["lost without an event's channels"]
    assert {arm: len(values) for arm, values in lost.items()} == {
        "GD": 20, "B": 20, "W": 8, "N": 8, analysis.REPEAT: 20}
    assert lost["B"][3] == pytest.approx(1.3)
    assert result["lost without the later channels"] == {
        "GD": pytest.approx(4), "B": pytest.approx(2), analysis.REPEAT: pytest.approx(7)}
    assert result["open parameters"]["B"] == result["open parameters"]["W"] == result["open parameters"]["GD"]
    # The mean over six seeds, of which seed 0 has 1,003,758.
    assert 0.8e6 < result["open parameters"]["N"] < 1.1e6 < 1.8e6 < result["open parameters"]["B"]
    assert (result["row"], result["verdicts"]["late_widening"]) == (1, analysis.PAYS)
    assert result["contrasts"]["final test accuracy, points"]["B - N"]["estimate"]["mean"] == pytest.approx(0.65)
    assert result["blocks"]["W"]["seeds 0, 1, 2, 3, 4, 5"] == [
        "S0B0", "S1B0", "S2B0", "S3B0", "S0B1", "S1B1", "S2B1", "S3B1"]
    (Path(paths[1]) / "580.json").unlink()
    assert analysis.main(paths) == 0 and analysis.REPEAT not in capsys.readouterr().out
    for folder, name, message in ((0, "590.json", "arm W: seeds"), (1, "577.json", "arm GD: seeds"),
                                  (2, "511.json", "missing: E seed 3"), (3, "528.json", "missing: T seed 3")):
        path = Path(paths[folder]) / name
        text = path.read_text()
        path.unlink()
        with pytest.raises(ValueError, match=message):
            analysis.main(paths)
        path.write_text(text)
    path = Path(paths[0]) / "590.json"
    text = path.read_text()
    path.write_text(text.replace('"status": "done"', '"status": "killed"'))
    with pytest.raises(ValueError, match="status killed"):
        analysis.main(paths)
    path.write_text(text)
    (Path(paths[0]) / "zz.json").write_text(text)
    with pytest.raises(ValueError, match="second run"):
        analysis.main(paths)


def test_the_verdicts_read_the_final_accuracy() -> None:
    """Every other readout tells another story here, and changes no verdict."""
    runs = stage({})
    for arm in ("B", "N", "W"):
        for run in runs[arm].values():
            run["final_test"]["loss"] += 0.5 if arm == "B" else 0.1
            run["final_ablation"]["reference"]["recalibrated_accuracy"] = 0.5 if arm == "B" else 0.6
            for epoch in run["epochs"][:-1]:
                epoch["test_accuracy"] = 0.5 if arm == "B" else 0.6
                epoch["test_loss"] += 0.5 if arm == "B" else 0.0
    result = analysis.analyse(runs)
    assert result["row"] == 1 and result["verdicts"]["early_blocks"] == analysis.MOST
    primary = result["contrasts"]["final test accuracy, points"]
    assert primary["B - N"]["estimate"].mean == pytest.approx(0.65)
    assert result["contrasts"]["final test loss"]["B - N"]["estimate"].mean == pytest.approx(0.4)
    assert result["contrasts"]["test accuracy at epoch 40, points"]["B - N"]["estimate"].mean == pytest.approx(-10)
    assert {"final test loss", "lowest test loss", "training loss of the last epoch"} <= set(result["contrasts"])
    assert {f"test accuracy at epoch {epoch}, points" for epoch in (20, 30, 40)} <= set(result["contrasts"])
    lines = analysis.report(result).splitlines()
    for name, by_arm in result["values"].items():
        means = next(line for line in lines[lines.index(name):] if line.startswith("  means: "))
        assert all(f"{arm} {sum(found) / 6:.4f}" in means for arm, found in by_arm.items())
    row = "  N: " + " ".join(f"{100 * runs['N'][seed]['final_test']['accuracy']:.2f}" for seed in SEEDS)
    assert row in lines[lines.index("final test accuracy, points, by seed"):][:8]


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


def problems_of(run: dict[str, Any], arm: str, seed: int = 0, twin: dict[str, Any] | None = None) -> list[str]:
    """What the health check finds in a run, whose twin among the new runs is healthy unless another one is given."""
    others = {(name, seed): early(name, seed) for name in analysis.ARMS}
    if twin is not None:
        others[health.TWINS[arm], seed] = twin
    return health.run_problems(run, "", {seed: late(seed) for seed in SEEDS}, others)


@pytest.mark.parametrize("arm", analysis.ARMS)
@pytest.mark.parametrize("seed", [0, 5])
def test_healthy_runs_pass(arm: str, seed: int) -> None:
    """A run as planned has no problem, whatever its accuracy."""
    assert problems_of(early(arm, seed, 0.87), arm, seed) == []


@pytest.mark.parametrize("arm", analysis.ARMS)
def test_plans_by_hand(arm: str) -> None:
    """The plans derived from GD's record are those written out above."""
    plan = health.planned(arm, late(0))
    found = [(block, *channels, date) for block, channels, date in zip(plan.blocks, plan.ranges(), plan.dates)]
    assert found == OPENINGS[arm]
    assert plan.options == OPTIONS[arm] | {"open_dates": None, "restart_dates": "1,20"}


@pytest.mark.parametrize(("arm", "epochs"), [("B", 9), ("N", 9), ("W", 3)])
def test_shared_epochs(arm: str, epochs: int) -> None:
    """The arms separate when the plan says so, for every seed."""
    for seed in SEEDS:
        plans = (health.planned(name, late(seed)) for name in (arm, health.TWINS[arm]))
        assert health.shared_epochs(*plans) == epochs


def frozen(number: int) -> Callable[[dict[str, Any]], None]:
    """An edit after which the channels of an event keep their outgoing weights for an epoch."""
    def edit(run: dict[str, Any]) -> None:
        event = run["growth"][number]
        run["epochs"][event["epoch"]]["channels"][number]["fan_out_new"] = event["channels_installed"]["fan_out_new"]
    return edit


def shifted(run: dict[str, Any]) -> None:
    """Every later opening of B one epoch late, in the record and in its options."""
    run["config"]["open_epochs"] = "0,0,0,0,0,0,0,0,10,11,12,13,14,15,16,17,18,19,20,21"
    for event in run["growth"][8:]:
        event["epoch"] += 1


FAULTS: list[tuple[str, Callable[[dict[str, Any]], Any], str]] = [
    ("B", change("status", "killed"), "status killed"),
    ("B", change("environment/host", "margpu020"), "ran on margpu020"),
    ("B", change("environment/gromo_sha", None), "no commit"),
    ("B", change("config/followup_index", 580), "not a run of this stage"),
    ("B", change("config/followup_index", 599), "not a run of this stage"),
    ("B", change("config/seed", 1), "not a run of this stage"),
    ("B", change("config/adam_lr", 0.5), "option adam_lr"),
    ("B", change("config/open_start", "zero"), "option open_start"),
    ("B", change("config/start_from_growing", False), "option start_from_growing"),
    ("B", change("config/restart_dates", None), "option restart_dates"),
    ("B", change("config/restart_dates", "9,20"), "option restart_dates"),
    ("B", change("config/open_dates", "1,20"), "option open_dates"),
    ("W", change("config/open_amounts", SEQUENCE["open_amounts"]), "option open_amounts"),
    ("N", change("config/open_epochs", OPTIONS["B"]["open_epochs"]), "option open_epochs"),
    ("B", change("hidden_widths/0", 12), "not GD's widths"),
    ("B", shifted, "dates, blocks or amounts"),
    ("B", shifted, "option open_epochs"),
    ("B", change("growth/3/epoch", 4), "dates, blocks or amounts"),
    ("N", change("growth/3/channel_range", [0, 90]), "dates, blocks or amounts"),
    ("W", change("growth/3/added_neurons", 32), "dates, blocks or amounts"),
    ("N", change("open_channels/3", 90), "open at the end"),
    ("B", change("open_channels/3", 32), "open at the end"),
    ("N", change("final_parameters", 1_003_758), "parameters"),
    ("B", change("epochs/7/channels", []), "recorded after an epoch"),
    ("B", change("epochs/7/lr", 0.5), "learning rates"),
    ("B", change("epochs/30/train_loss", None), "not finite"),
    ("B", change("epochs/-1/train_loss", 3.0), "did not fall"),
    ("B", change("data_order/3", "other"), "not that of index 574"),
    ("B", change("started_from_growing", []), "other copied tensors than GD's"),
    ("N", change("started_from_growing", []), "other copied tensors than GD's"),
    ("B", change("growth/3/channels_installed/fan_out_new", 1.37), "other weights than GD's"),
    ("B", change("growth/19/channels_installed/fan_out_new", 1.37), "other weights than GD's"),
    ("N", change("growth/3/channels_installed/gain_new", 0.99), "other weights than GD's"),
    ("W", change("growth/4/channels_installed/bias_new", 0.01), "other weights than GD's"),
    ("N", change("growth/3/channels_installed/bias_new", 0.01), "another gain or bias"),
    ("W", change("growth/3/channels_installed/fan_out_new", 0.0), "other outgoing weights than default"),
    ("N", change("growth/3/channels_installed/fan_out_new", 0.0), "other outgoing weights than default"),
    ("B", lambda run: run["growth"][8].update(test_loss_after=run["growth"][8]["test_loss_before"]), "changed nothing"),
    ("W", change("growth/3/test_loss_before", 0.5), "is not the epoch's"),
    ("B", lambda run: run["growth"][8].pop("test_loss_before"), "effect of the openings: unreadable"),
    ("N", change("epochs/4/optimizer_steps", [780]), "Adam's steps at the end of 1 epochs, first 5"),
    ("B", change("epochs/20/optimizer_steps", [780]), "Adam's steps at the end of 1 epochs, first 21"),
    ("B", change("epochs/21/optimizer_steps", [390]), "Adam's steps at the end of 1 epochs, first 22"),
    ("B", change("epochs/0/optimizer_steps", []), "Adam's steps at the end of 1 epochs, first 1"),
    ("W", change("epochs/49/optimizer_steps", [390, 11700]), "Adam's steps at the end of 1 epochs, first 50"),
    ("W", lambda run: run["epochs"][5].pop("optimizer_steps"), "restarts: unreadable"),
    ("W", change("epochs/2/train_loss", 0.1), "epochs 1-3 against index 574"),
    ("W", change("epochs/2/channels/1/gain_new", 0.1), "epochs 1-3 against index 574"),
    ("W", change("initial_test/loss", 0.1), "epochs 1-3 against index 574"),
    ("W", change("growth/1/test_loss_after", 7.0), "epochs 1-3 against index 574"),
    ("B", change("epochs/8/test_loss", 0.1), "epochs 1-9 against index 593"),
    ("N", change("epochs/8/test_loss", 0.1), "epochs 1-9 against index 581"),
    ("N", change("growth/3/channels_installed/eval_gain_new", 7.0), "epochs 1-9 against index 581"),
    ("B", change("epochs/30/channels/4/fan_out_new", 0.0), "stayed 0"),
    ("N", frozen(3), "did not train, events [3]"),
    ("B", frozen(19), "did not train, events [19]"),
    ("W", frozen(7), "did not train, events [7]"),
    ("B", change("epochs/30/channels/4/gain_new", None), "a channel state that is missing"),
    ("B", change("final_ablation", {"error": "x"}), "no final ablation"),
    ("B", change("final_ablation/check/loss", 7.0), "changed the network"),
    ("N", lambda run: run["final_ablation"]["events"].pop(), "left out an event"),
    ("B", change("final_ablation/groups", {}), "group of later channels"),
    ("N", change("final_ablation/groups", {"regrowths": {"recalibrated_accuracy": 0.8}}), "group of later channels"),
    ("B", change("final_ablation/groups/regrowths", {}), "lacks the accuracy without the later channels"),
    ("W", lambda run: run["final_ablation"]["events"][3].pop("recalibrated_accuracy"), "lacks an accuracy"),
    ("B", change("growth", None), "unreadable record"),
]


@pytest.mark.parametrize(("arm", "fault", "found"), FAULTS)
def test_faults_are_found(arm: str, fault: Callable[[dict[str, Any]], Any], found: str) -> None:
    """Each fault in the record of a run is reported."""
    run = early(arm, 0)
    fault(run)
    problems = problems_of(run, arm)
    assert [problem for problem in problems if found in problem], problems


def test_later_epochs_are_not_compared() -> None:
    """After their openings differ, the arms are their own."""
    for arm, epoch in (("B", 10), ("N", 10), ("W", 4)):
        run = early(arm, 0)
        run["epochs"][epoch - 1]["train_loss"] = 0.19
        assert problems_of(run, arm) == []


def test_a_bad_twin_is_reported_for_both() -> None:
    """B and N accuse each other, and a missing twin is a problem."""
    bad = early("N", 0)
    bad["epochs"][4]["test_loss"] = 0.01
    assert problems_of(early("B", 0), "B", twin=bad) == ["epochs 1-9 against index 593: 1 differences, first "
                                                        "/epochs[4]/test_loss"]
    alone = health.run_problems(early("B", 0), "", {0: late(0)}, {})
    assert alone == ["no finished run of N to compare with"]


def test_an_unreadable_part_hides_nothing() -> None:
    """The other checks still report what they find."""
    run = early("B", 0)
    run["config"]["adam_lr"] = 0.5
    del run["epochs"][30]["test_loss"]
    run["epochs"][4]["optimizer_steps"] = [7]
    problems = "; ".join(problems_of(run, "B"))
    assert all(text in problems for text in ("option adam_lr", "KeyError: 'test_loss'", "Adam's steps"))


def test_an_arm_needs_channels_in_common_with_the_late_run() -> None:
    """Without them, nothing tells that it started from the same weights."""
    run = early("W", 0)
    run["growth"] = [event for event in run["growth"] if event["layer_index"] in (2, 3, 6, 7)]
    assert health.channel_problems(run, late(0)) == ["no channels in common with GD"]


def test_steps_of_short_epochs() -> None:
    """A run of few batches takes as many steps per epoch."""
    run = early("N", 0)
    run["config"]["limit_train_batches"] = 2
    for epoch in run["epochs"]:
        epoch["optimizer_steps"] = [2 * max(1, epoch["epoch"] - 20)]
    assert health.step_problems(run, late(0)) == []


def test_health_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A complete folder passes; missing runs, two logs, two commits or other versions than GD's do not."""
    new = [early(arm, 0, 0.8765) for arm in analysis.ARMS]
    known = write(tmp_path / "late", [late(seed) for seed in SEEDS])
    logs = tmp_path / "logs"
    logs.mkdir()
    for index in (581, 587, 593):
        (logs / f"bn-followup-1_{index}.err").write_text("")
    folder, rest = write(tmp_path / "runs", new), [str(logs), str(known), "--expect"]
    assert health.main([str(folder), *rest, "581,587,593"]) == 0
    printed = capsys.readouterr().out
    assert printed.count("PASS") == 3 and "8765" not in printed and "87.65" not in printed
    assert health.main([str(folder), *rest, "581-582,587,593"]) == 1
    assert "index 582: 0 runs, expected 1" in capsys.readouterr().out
    (logs / "older").mkdir()
    (logs / "older" / "bn-followup-0_581.err").write_text("")
    assert health.main([str(folder), *rest, "581,587,593"]) == 1
    assert "2 logs, of which only one can be this run's" in capsys.readouterr().out
    (logs / "older" / "bn-followup-0_581.err").unlink()
    (logs / "bn-followup-1_581.err").write_text("Traceback (most recent call last)")
    assert health.main([str(folder), *rest, "581,587,593"]) == 1 and "Traceback" in capsys.readouterr().out
    (logs / "bn-followup-1_581.err").unlink()
    assert health.main([str(folder), *rest, "581,587,593"]) == 1 and "no log" in capsys.readouterr().out
    (logs / "bn-followup-1_581.err").write_text("")
    other = copy.deepcopy(new)
    other[0]["environment"]["gromo_sha"] = "other"
    assert health.main([str(write(tmp_path / "commits", other)), *rest, "581,587,593"]) == 1
    assert "do not share one commit" in capsys.readouterr().out
    for number, changed in enumerate(([0], [0, 1, 2])):
        other = copy.deepcopy(new)
        for position in changed:
            other[position]["environment"]["cudnn"] = 2
        assert health.main([str(write(tmp_path / f"versions{number}", other)), *rest, "581,587,593"]) == 1
        printed = capsys.readouterr().out
        assert "stop and decide: GD's runs have other versions" in printed and printed.count("PASS") == 3
    other = copy.deepcopy(new)
    other[2]["status"] = "killed"
    assert health.main([str(write(tmp_path / "killed", other)), *rest, "581,587,593"]) == 1
    printed = capsys.readouterr().out
    assert "status killed" in printed and "no finished run of N to compare with" in printed
    (known / "577.json").unlink()
    with pytest.raises(ValueError, match="GD: seeds"):
        health.main([str(folder), *rest, "581,587,593"])
    (tmp_path / "empty").mkdir()
    assert health.main([str(tmp_path / "empty"), *rest, "581"]) == 2
