"""Tests of ``opening_analysis.py`` and ``opening_health.py`` on synthetic records. No model is built.

Usage::

    python -m pytest experiments/bn_growth/checks/test_opening_analysis.py

``opening_compare.py`` applies the same health functions to the harness's own
records, so that the layout assumed here cannot drift from the real one.
"""

from __future__ import annotations

import copy
import json
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import opening_analysis as analysis  # noqa: E402
import opening_health as health  # noqa: E402
import test_procedure_analysis as procedure  # noqa: E402
import width_analysis  # noqa: E402
from test_procedure_analysis import UNIT_HALF_WIDTH, UNIT_NOISE, change, write  # noqa: E402


SEEDS = analysis.SEEDS
KNOWN = {"T": 91.2, "GT": 91.3, "F": 91.4, "E": 92.4}
#: The midpoint of GT and E, and a number of points far from every limit.
MIDPOINT = 91.85


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def values(new: Mapping[str, float], half_width: float = 0.1) -> dict[str, list[float]]:
    """Accuracies per arm and seed. Every new arm differs from the known ones with this half-width of the interval."""
    noise = [half_width / UNIT_HALF_WIDTH * value for value in UNIT_NOISE]
    return ({arm: [level + 0.2 * seed for seed in SEEDS] for arm, level in KNOWN.items()}
            | {arm: [level + 0.2 * seed + noise[seed] for seed in SEEDS] for arm, level in new.items()})


def test_contrasts_by_hand() -> None:
    """Every difference has the right arms and sign."""
    levels = {"T": 1.0, "GT": 2.0, "Z": 4.0, "GZ": 8.0, "GD": 16.0, "F": 32.0, "E": 64.0}
    found = {name: set(differences)
             for name, differences in analysis.contrasts({arm: [level] * 6 for arm, level in levels.items()}).items()}
    assert found == {
        "TINY - zero start, average": {-4.5}, "TINY - zero start, control's sequence (T - Z)": {-3.0},
        "TINY - zero start, spread sequence (GT - GZ)": {-6.0},
        "spread sequence - control's sequence, of TINY - zero start": {-3.0},
        "midpoint of GT and E - GZ": {25.0}, "midpoint of GT and E - GD": {17.0},
        "default start - zero start (GD - GZ)": {8.0}, "E - GZ": {56.0}, "E - GD": {48.0}, "E - GT": {62.0},
        "F - Z": {28.0}, "F - T": {31.0},
    }


@pytest.mark.parametrize(("tiny", "expected"), [
    (0.11, "better"), (0.09, "no difference worth having"), (0.0, "no difference worth having"),
    (-0.09, "no difference worth having"), (-0.11, "worse"), (-0.5, "worse"),
])
def test_first_question(tiny: float, expected: str) -> None:
    """The planned limits, just inside and just outside, with a half-width of 0.1."""
    result = analysis.decide(values({"Z": KNOWN["T"] - tiny, "GZ": KNOWN["GT"] - tiny, "GD": 91.0}))
    assert result["tiny"] == {"average": expected} and not result["disagree"]


@pytest.mark.parametrize(("tiny", "expected"), [
    (0.0, "no difference worth having"), (0.04, "no difference worth having"),
    (0.06, "unclear"), (-0.06, "unclear"), (0.26, "better")])
def test_margin(tiny: float, expected: str) -> None:
    """With a half-width of 0.25, the interval must also stay inside the margin."""
    result = analysis.decide(values({"Z": KNOWN["T"] - tiny, "GZ": KNOWN["GT"] - tiny, "GD": 91.0}, 0.25))
    assert result["tiny"] == {"average": expected}


@pytest.mark.parametrize(("zero", "default", "expected"), [
    (-0.11, -0.11, analysis.MOST), (-0.09, -0.11, analysis.UNCLEAR), (-0.11, -0.09, analysis.UNCLEAR),
    (0.09, 0.09, analysis.UNCLEAR), (0.11, -0.11, analysis.NOT), (-0.11, 0.11, analysis.NOT),
    (0.11, 0.11, analysis.NOT),
])
def test_late_width(zero: float, default: float, expected: str) -> None:
    """Both random starts must lie below the midpoint, and one above it is enough for the opposite answer."""
    result = analysis.decide(values({"Z": KNOWN["T"], "GZ": MIDPOINT + zero, "GD": MIDPOINT + default}))
    assert result["late width"] == expected


def test_midpoint_is_taken_per_seed() -> None:
    """Differences between seeds that GT and a random arm share do not widen the interval."""
    accuracy = values({"Z": 91.2, "GZ": 91.3, "GD": 91.3}, 0.0)
    swing = [3 * value for value in UNIT_NOISE]
    for arm in ("GT", "GZ", "GD", "E"):
        accuracy[arm] = [value + extra for value, extra in zip(accuracy[arm], swing)]
    assert analysis.decide(accuracy)["late width"] == analysis.MOST


def test_sequences_that_disagree() -> None:
    """The answer is then given for each sequence, and the next step reads the spread sequence's."""
    accuracy = values({"Z": KNOWN["T"] - 0.3, "GZ": KNOWN["GT"] + 0.3, "GD": KNOWN["GT"]})
    # The two sequences' noise is the same, so their difference needs some of its own.
    accuracy["Z"] = [value + 0.01 * (seed % 2) for seed, value in enumerate(accuracy["Z"])]
    result = analysis.decide(accuracy)
    assert result["disagree"] and result["average"] == analysis.NO_DIFFERENCE
    assert result["tiny"] == {"control's sequence": "better", "spread sequence": "worse"}
    assert result["late width"] == analysis.MOST and result["next"].endswith("with random channels")


@pytest.mark.parametrize(("control", "spread", "disagree"), [
    (0.0, 0.11, True), (0.0, 0.09, False), (0.0, -0.11, True), (0.0, -0.09, False), (0.09, 0.15, False)])
def test_when_the_sequences_disagree(control: float, spread: float, disagree: bool) -> None:
    """The interval of the difference decides, in both directions, and not whether the two answers differ."""
    accuracy = values({"Z": KNOWN["T"] - control, "GZ": 0.0, "GD": 91.0})
    accuracy["GZ"] = [value - spread for value in accuracy["GT"]]
    result = analysis.decide(accuracy)
    assert result["disagree"] is disagree and len(result["tiny"]) == 1 + disagree


@pytest.mark.parametrize(("late_width", "tiny", "expected"), [
    (analysis.MOST, analysis.NO_DIFFERENCE, "stop work on installs for this gap; test growth finished by epoch 10"),
    (analysis.MOST, analysis.UNCLEAR, "stop work on installs for this gap; test growth finished by epoch 10"),
    (analysis.MOST, "better", "test growth finished by epoch 10 (two events per epoch), keeping TINY's step"),
    (analysis.MOST, "worse", "test growth finished by epoch 10 (two events per epoch), with random channels"),
    (analysis.NOT, "worse", "separate the forced weak directions"),
    (analysis.NOT, "better", "test TINY's directions with outgoing weights of default size"),
    (analysis.NOT, analysis.NO_DIFFERENCE, "test TINY's directions with outgoing weights of default size"),
    (analysis.NOT, analysis.UNCLEAR, "test TINY's directions with outgoing weights of default size"),
    (analysis.UNCLEAR, "worse", "random channels in later runs"),
    (analysis.UNCLEAR, "better", "the user decides"), (analysis.UNCLEAR, analysis.UNCLEAR, "the user decides"),
    (analysis.UNCLEAR, analysis.NO_DIFFERENCE, "the user decides"),
])
def test_next_steps(late_width: str, tiny: str, expected: str) -> None:
    """The plan's table."""
    assert analysis.next_step(late_width, tiny).startswith(expected)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def with_channels(run: dict[str, Any], fan_out: float) -> dict[str, Any]:
    """Add what the harness records about the channels of the events, and the first test."""
    ranges, opened = [], {}
    for event in run["growth"]:
        first = opened.get(event["layer_index"], 0)
        opened[event["layer_index"]] = first + event["added_neurons"]
        ranges.append((first, first + event["added_neurons"]))
    def state(number: int, age: int) -> dict[str, Any]:
        first, last = ranges[number]
        return {"event": number, "start": first, "end": last, "gain_new": 1.0, "eval_gain_new": 2.0, "bias_new": 0.0,
                "dead_fraction_new": 0.0, "fan_out_new": fan_out * age}

    for number, event in enumerate(run["growth"]):
        event["channels_installed"] = state(number, 0)
    for epoch in run["epochs"]:
        epoch["channels"] = [state(number, epoch["epoch"] - event["epoch"])
                             for number, event in enumerate(run["growth"]) if event["epoch"] < epoch["epoch"]]
    return run | {"initial_test": {"loss": 2.3, "accuracy": 0.1}, "initial_parameters": 183_754}


def tiny(arm: str, seed: int, accuracy: float) -> dict[str, Any]:
    """A run that TINY grew early, ``T`` or ``GT``."""
    run = procedure.grown(arm, seed, accuracy)
    for number, event in enumerate(run["growth"]):
        event |= {"test_loss_before": 1.0, "test_loss_after": 0.9 - 0.01 * number}
    return with_channels(run, 0.5)


def fixed(arm: str, seed: int, accuracy: float) -> dict[str, Any]:
    """A fixed-width run, ``F`` or ``E``."""
    run = procedure.fixed(arm, seed, accuracy)
    run["config"]["hidden_widths"] = ",".join(map(str, run["hidden_widths"]))
    return with_channels(run, 0.0) | {"initial_parameters": run["final_parameters"]}


def opened(arm: str, seed: int, accuracy: float) -> dict[str, Any]:
    """A run whose channels open late, or the repeat of ``E`` of seed 0 (arm ``repeat``)."""
    partners = analysis.ARMS.get(arm, analysis.Arm("GT", "E", ""))
    late = arm in analysis.ARMS
    run, grown = fixed(partners.fixed, seed, accuracy), tiny(partners.grown, seed, 0.9)
    index = analysis.FIRST_INDEX + 6 * list(analysis.ARMS).index(arm) + seed if late else analysis.REPEAT_INDEX
    run["config"] |= {
        "followup_index": index, "open_dates": "1,20" if late else None, "open_start": partners.start or None,
        "open_layers": ",".join(str(event["layer_index"]) for event in grown["growth"]),
        "open_amounts": ",".join(str(event["added_neurons"]) for event in grown["growth"]), "start_from_growing": late,
    }
    counts = [0] * 8
    for number, event in enumerate(grown["growth"]):
        block, amount = event["layer_index"], event["added_neurons"]
        record = {"event": number, "epoch": event["epoch"] if late else 0, "layer_index": block,
                  "added_neurons": amount, "channel_range": [counts[block], counts[block] + amount], "rejected": False}
        counts[block] += amount
        if late:
            epoch = run["epochs"][event["epoch"] - 1]
            change_of_loss = 0.25 if partners.start == "default" else 0.0
            record |= {"test_loss_before": epoch["test_loss"], "test_accuracy_before": epoch["test_accuracy"],
                       "test_loss_after": epoch["test_loss"] + change_of_loss,
                       "test_accuracy_after": epoch["test_accuracy"]}
        run["growth"].append(record)
    run["final_ablation"]["events"] = copy.deepcopy(grown["final_ablation"]["events"])
    for number, entry in enumerate(run["final_ablation"]["events"]):
        entry["recalibrated_accuracy"] = accuracy - 0.01 - 0.002 * number
    run = with_channels(run, 0.25)
    for event in run["growth"]:
        if partners.start != "zero":
            outputs = width_analysis.OUTPUTS[event["layer_index"]]
            event["channels_installed"]["fan_out_new"] = 1.02 * (outputs / counts[event["layer_index"]] / 3) ** 0.5
    return run | {"open_channels": counts, "initial_parameters": run["final_parameters"]}


def stage(new: Mapping[str, float]) -> dict[str, dict[int, dict[str, Any]]]:
    """Every arm by seed, with these accuracies of the new arms in points."""
    accuracy = values(new)
    builders = {"T": tiny, "GT": tiny, "F": fixed, "E": fixed, **dict.fromkeys(analysis.ARMS, opened)}
    return {arm: {seed: build(arm, seed, accuracy[arm][seed] / 100) for seed in SEEDS}
            for arm, build in builders.items()}


def folders(path: Path, runs: Mapping[str, Mapping[int, dict[str, Any]]]) -> list[str]:
    """The three folders that the analysis reads. Runs of other arms are left out by both scripts."""
    others = [procedure.grown("G", 0, 0.9), procedure.grown("GTK", 3, 0.9)]
    repeat = opened("repeat", 0, 0.9)
    repeat["final_ablation"]["events"][3]["recalibrated_accuracy"] -= 0.01
    return [str(write(path / "runs", [*(run for arm in analysis.ARMS for run in runs[arm].values()), repeat])),
            str(write(path / "fixed", [run for arm in analysis.FIXED for run in runs[arm].values()])),
            str(write(path / "procedure", [*(run for arm in analysis.GROWN for run in runs[arm].values()), *others]))]


def test_analysis_from_the_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Records go to their arms, the repeat has its own row, and an incomplete set is refused."""
    paths = folders(tmp_path, stage({"Z": 91.2, "GZ": 91.3, "GD": 91.0}))
    assert analysis.main([*paths, "--output", str(tmp_path / "result.json")]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("TINY or random, average: no difference worth having\n"
                              "late width: causes most of the gap\n"
                              "next: stop work on installs for this gap; test growth finished by epoch 10")
    assert "  E - GD: +1.4000 [+1.3000, +1.5000]" in printed
    result = json.loads((tmp_path / "result.json").read_text())
    lost = result["lost without an event's channels"]
    assert lost["GZ"][3] == pytest.approx(0.6) and lost["GT"][3] == pytest.approx(0.3) and len(lost["Z"]) == 20
    losses = {arm: [after - before for before, after in zip(found["before"], found["after"], strict=True)]
              for arm, found in result["test loss at events"].items()}
    assert losses["GD"] == [pytest.approx(0.25)] * 20 and set(losses["Z"]) == {0.0}
    assert losses["T"][3] == pytest.approx(-0.13) and result["test loss at events"]["T"]["before"][3] == 1.0
    assert lost[analysis.REPEAT][3] == pytest.approx(1.6)
    known = result["contrasts"]["final test accuracy, points"]["E - GT"]["estimate"]
    assert known["mean"] == pytest.approx(1.1) and {"low95", "high95", "n"} <= set(known)
    assert (result["tiny"], result["late width"]) == ({"average": analysis.NO_DIFFERENCE}, analysis.MOST)
    assert result["next"].startswith("stop work on installs")
    history = result["channels"]["GD"]["later channels"]
    assert (history["after 1 epoch"]["outgoing weights"], history["after 5 epochs"]["outgoing weights"]) == (0.25, 1.25)
    # Events 8-19 widen, after epochs 9-20.
    assert history["at the end"]["outgoing weights"] == pytest.approx(0.25 * (50 - 14.5))
    assert result["blocks"]["spread sequence"]["seeds 0, 1, 2, 3, 4, 5"][:4] == ["S0B0", "S1B0", "S2B0", "S3B0"]
    assert result["blocks"]["control's sequence"]["seeds 0, 1, 2, 3, 4, 5"][:3] == ["S0B0", "S0B0", "S2B1"]
    repeat = Path(paths[0]) / "580.json"
    saved = repeat.read_text()
    repeat.unlink()
    assert analysis.main(paths) == 0
    assert f"  {analysis.REPEAT}: no record" in capsys.readouterr().out.splitlines()
    repeat.write_text(saved)
    path = Path(paths[0]) / "573.json"
    text = path.read_text()
    path.unlink()
    with pytest.raises(ValueError, match="arm GZ: seeds"):
        analysis.main(paths)
    path.write_text(text.replace('"status": "done"', '"status": "killed"'))
    with pytest.raises(ValueError, match="status killed"):
        analysis.main(paths)
    path.write_text(text)
    (Path(paths[2]) / "528.json").unlink()
    with pytest.raises(ValueError, match="missing: T seed 3"):
        analysis.main(paths)


def test_readouts_and_descriptions() -> None:
    """The verdicts read the final accuracy alone, and every table has its own arms, seeds and entries."""
    runs = stage({"Z": 91.2, "GZ": 91.3, "GD": 91.0})
    for arm in analysis.ARMS:
        for seed in SEEDS:  # every secondary readout tells another story, and seeds differ
            run = runs[arm][seed]
            run["final_ablation"]["reference"]["recalibrated_accuracy"] -= 0.05
            run["final_test"]["loss"] += 0.5
            for epoch in run["epochs"]:
                epoch["test_accuracy"] -= 0.05 * (epoch["epoch"] < 50)
                for state in epoch["channels"]:
                    state |= {"gain_new": 2.0 + seed, "eval_gain_new": 0.5, "dead_fraction_new": 0.125}
            run["final_ablation"]["events"][3]["recalibrated_accuracy"] -= 0.01 * seed
            run["growth"][3]["test_loss_after"] = run["growth"][3]["test_loss_before"] + seed
    runs["GT"][5]["final_ablation"]["events"][3]["recalibrated_accuracy"] -= 0.02
    result = analysis.analyse(runs)
    assert result["tiny"] == {"average": analysis.NO_DIFFERENCE}
    assert result["contrasts"]["final test loss"]["F - Z"]["estimate"].mean == pytest.approx(-0.5)
    assert "lowest test loss" in result["contrasts"]
    for table in ("lost without an event's channels", "channels", "channels by event", "test loss at events"):
        assert set(result[table]) == {"T", "GT", "Z", "GZ", "GD"}
    at_end = {arm: found["later channels"]["at the end"] for arm, found in result["channels"].items()}
    assert (at_end["Z"]["gain"], at_end["Z"]["dead"]) == (pytest.approx(4.5), pytest.approx(0.125))
    assert at_end["Z"]["output before BatchNorm"] == pytest.approx(9)
    assert (at_end["T"]["gain"], at_end["GT"]["dead"]) == (1.0, 0.0)
    assert result["channels"]["GD"]["later channels"]["at the event"]["outgoing weights"] > 0.5
    history = result["channels by event"]["Z"][3]
    assert (history["epoch"], len(history["gain"]), history["gain"][:2]) == (4, 47, [1.0, pytest.approx(4.5)])
    assert history["blocks"] == [analysis.BLOCKS[runs["Z"][seed]["growth"][3]["layer_index"]] for seed in SEEDS]
    before, after = (result["test loss at events"]["Z"][when][3] for when in ("before", "after"))
    assert after - before == pytest.approx(2.5)
    lost = result["lost without an event's channels"]
    assert lost["Z"][3] == pytest.approx(100 * (0.006 - 0.05 + 0.025))
    assert (lost["T"][3], lost["GT"][3]) == (pytest.approx(0.3), pytest.approx(0.3 + 2 / 6))
    lines = analysis.report(result).splitlines()
    assert any("F - Z: -0.5000" in line for line in lines[lines.index("final test loss"):][:14])
    for name, by_arm in result["values"].items():
        means = next(line for line in lines[lines.index(name):] if line.startswith("  means: "))
        assert f"Z {sum(by_arm['Z']) / 6:.4f}" in means and f"GT {sum(by_arm['GT']) / 6:.4f}" in means
    assert len({tuple(by_arm["Z"]) for by_arm in result["values"].values()}) >= len(result["values"]) - 1
    assert "  Z: " + " ".join(f"{value:+.2f}" for value in lost["Z"]) in lines
    row = "  Z: " + " ".join(f"{100 * runs['Z'][seed]['final_test']['accuracy']:.2f}" for seed in SEEDS)
    assert lines[lines.index("final test accuracy, points, by seed") + 3] == row
    gains = lines.index("channels of each event at the end, medians (dead: share): gain")
    assert lines[gains + 3].startswith("  Z: 4.50 ")


def test_other_seeds_and_second_runs(tmp_path: Path) -> None:
    """Fixed-width runs of other seeds are left out; a second run of an arm and seed is refused, in any folder."""
    paths = folders(tmp_path, stage({"Z": 91.2, "GZ": 91.3, "GD": 91.0}))
    for arm in ("E", "F"):
        other = fixed(arm, 5, 0.9)
        other["config"] |= {"seed": 6, "followup_index": other["config"]["followup_index"] + 1}
        (tmp_path / "fixed" / f"{arm}6.json").write_text(json.dumps(other))
    loaded = analysis.load(*map(Path, paths))
    assert all(sorted(loaded[arm]) == list(SEEDS) for arm in loaded if arm != analysis.REPEAT)
    for folder, name in ((paths[0], "565.json"), (paths[0], "580.json"), (paths[1], "511.json")):
        extra = Path(folder) / "zz.json"
        extra.write_text((Path(folder) / name).read_text())
        with pytest.raises(ValueError, match="second run"):
            analysis.load(*map(Path, paths))
        extra.unlink()
    path = Path(paths[1]) / "511.json"
    path.write_text(path.read_text().replace('"status": "done"', '"status": "killed"'))
    with pytest.raises(ValueError, match="status killed"):
        analysis.load(*map(Path, paths))


def test_blocks_that_differ_between_seeds() -> None:
    """Each sequence of blocks is named with its seeds."""
    runs = {seed: opened("Z", seed, 0.9) for seed in SEEDS}
    runs[5]["growth"][2]["layer_index"] = 5
    found = analysis.sequences(runs)
    assert list(found) == ["seeds 0, 1, 2, 3, 4", "seed 5"]
    assert [blocks[2] for blocks in found.values()] == ["S2B1", "S1B1"]
    assert analysis.event_histories(runs)[2]["blocks"] == ["S2B1"] * 5 + ["S1B1"]


def test_report_of_a_disagreement() -> None:
    """Both answers are printed, with the average that they replace."""
    runs = stage({"Z": 90.9, "GZ": 91.6, "GD": 91.3})
    for seed in SEEDS:
        runs["Z"][seed]["final_test"]["accuracy"] += 1e-4 * (seed % 2)
    lines = analysis.report(analysis.analyse(runs)).splitlines()
    assert lines[:3] == ["TINY or random, control's sequence: better", "TINY or random, spread sequence: worse",
                         "  the two sequences disagree; this replaces the average, no difference worth having"]
    assert next(line for line in lines if line.startswith("next: ")).endswith("with random channels")


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


def references() -> dict[str, dict[int, dict[str, Any]]]:
    """TINY's early runs and the fixed-width runs of every seed."""
    return {arm: {seed: build(arm, seed, 0.9) for seed in SEEDS}
            for arm, build in (("T", tiny), ("GT", tiny), ("F", fixed), ("E", fixed))}


@pytest.mark.parametrize(("arm", "seed"), [("Z", 0), ("GZ", 0), ("GD", 0), ("GD", 5), ("repeat", 0)])
def test_healthy_runs_pass(arm: str, seed: int) -> None:
    """A run as planned has no problem."""
    assert health.run_problems(opened(arm, seed, 0.9), "", references()) == []


def every(name: str, value: Any) -> Callable[[dict[str, Any]], None]:
    """A function that sets an entry of every event."""
    def apply(run: dict[str, Any]) -> None:
        for event in run["growth"]:
            event[name] = value
    return apply


@pytest.mark.parametrize(("arm", "fault", "found"), [
    ("GZ", change("status", "killed"), "status killed"),
    ("GZ", change("config/stats_batches", 8), "option stats_batches"),
    ("GZ", change("config/open_start", "default"), "option open_start"),
    ("GZ", change("config/open_dates", "2,21"), "option open_dates"),
    ("GZ", change("config/open_amounts", "1"), "option open_amounts"),
    ("GZ", change("config/start_from_growing", False), "option start_from_growing"),
    ("GZ", change("config/hidden_widths", "1"), "option hidden_widths"),
    ("GZ", change("hidden_widths/0", 12), "not the fixed-width run's widths"),
    ("GZ", change("growth/3/layer_index", 2), "dates, blocks or amounts"),
    ("GZ", change("growth/3/added_neurons", 31), "dates, blocks or amounts"),
    ("GZ", change("growth/3/epoch", 5), "dates, blocks or amounts"),
    ("GZ", change("growth/9/channel_range", [0, 20]), "dates, blocks or amounts"),
    ("GZ", change("growth/3/rejected", True), "dates, blocks or amounts"),
    ("GZ", lambda run: run["growth"].pop(), "dates, blocks or amounts"),
    ("GZ", change("open_channels/3", 89), "open at the end"),
    ("GZ", change("epochs/7/parameters", 5), "parameters"),
    ("GZ", change("epochs/7/channels", []), "recorded after an epoch"),
    ("GZ", change("epochs/7/channels/2", {"event": 2}), "recorded after an epoch"),
    ("GZ", change("epochs/7/channels/2", {"event": 2}), "a channel state that is missing or not finite"),
    ("GZ", change("epochs/7/lr", 0.5), "learning rates"),
    ("GZ", change("epochs/7/train_loss", None), "not finite"),
    ("GZ", change("epochs/-1/train_loss", 3.0), "did not fall"),
    ("GZ", change("data_order/3", "other"), "not that of index 508"),
    ("GZ", change("data_order/3", "other"), "not that of index 537"),
    ("Z", change("initial_test/loss", 2.4), "before the first opening"),
    ("Z", change("epochs/0/train_loss", 2.1), "before the first opening"),
    ("Z", change("epochs/0/test_accuracy", 0.2), "before the first opening, epoch 1"),
    ("Z", change("epochs/0/test_loss", 0.2), "before the first opening, epoch 1"),
    ("Z", change("epochs/0/train_accuracy", 0.2), "before the first opening, epoch 1"),
    ("Z", change("growth/3/channels_installed/fan_out_new", 1e-3), "other outgoing weights than zero"),
    ("GD", change("growth/3/channels_installed/fan_out_new", 0.0), "other outgoing weights than default"),
    ("GD", change("growth/3/channels_installed/fan_out_new", 0.15), "other outgoing weights than default"),
    ("GD", change("growth/3/channels_installed/gain_new", 0.5), "another gain or bias"),
    ("GD", change("growth/3/channels_installed/bias_new", 0.5), "another gain or bias"),
    ("GD", change("growth/3/channels_installed", None), "opened channels: unreadable record"),
    ("GD", change("epochs/30/channels/4/gain_new", None), "a channel state that is missing or not finite"),
    ("GD", change("epochs/30/channels/4", {"event": 4, "start": 0, "end": 11, "fan_out_new": 1.0}),
     "a channel state that is missing or not finite"),
    ("GD", lambda run: run["final_ablation"]["events"][3].pop("recalibrated_accuracy"), "lacks an accuracy"),
    ("GD", lambda run: run["final_ablation"]["reference"].pop("recalibrated_accuracy"), "lacks an accuracy"),
    ("GZ", change("environment/gromo_sha", None), "no commit"),
    ("Z", change("growth/0/test_loss_before", 0.1), "is not the epoch's"),
    ("Z", change("growth/19/test_loss_after", 0.1), "outgoing weights 0 changed the network"),
    ("Z", change("growth/19/test_accuracy_after", 0.1), "outgoing weights 0 changed the network"),
    ("GD", lambda run: every("test_loss_after", run["growth"][4]["test_loss_before"])(run), "changed nothing"),
    ("GD", change("growth/4/test_loss_after", None), "an opening holds a value that is not finite"),
    ("GZ", change("epochs/30/channels/4/fan_out_new", 0.0), "stayed 0"),
    ("GZ", change("final_ablation", {"error": "x"}), "no final ablation"),
    ("GZ", change("final_ablation/check/loss", 7.0), "changed the network"),
    ("GZ", lambda run: run["final_ablation"]["events"].pop(), "left out an event"),
    ("GZ", change("environment/host", "margpu020"), "ran on margpu020"),
    ("GZ", change("config/followup_index", 581), "neither an arm nor the repeat"),
    ("GZ", change("config/seed", 1), "neither an arm nor the repeat"),
    ("GZ", change("growth", None), "unreadable record"),
    ("repeat", change("epochs/49/test_loss", 0.5), "/epochs[49]/test_loss"),
    ("repeat", change("final_test/loss", 0.5), "/final_test/loss"),
    ("repeat", change("final_ablation/reference/recalibrated_loss", 7.0), "/reference/recalibrated_loss"),
    ("repeat", lambda run: run["final_ablation"]["events"].pop(), "left out an event"),
    ("repeat", change("epochs/49/test_loss", 0.5), "the first epoch that differs is 50"),
    ("repeat", change("growth/3/channels_installed/fan_out_new", 0.0), "other outgoing weights than default"),
    ("repeat", change("data_order/3", "other"), "/data_order[3]"),
    ("repeat", change("config/start_from_growing", True), "option start_from_growing"),
    ("repeat", change("growth/3/epoch", 1), "dates, blocks or amounts"),
    ("repeat", change("open_channels/3", 0), "open at the end"),
    ("repeat", change("config/seed", 1), "neither an arm nor the repeat"),
])
def test_faults_are_found(arm: str, fault: Callable[[dict[str, Any]], Any], found: str) -> None:
    """Each fault in the record of a run is reported."""
    run = opened(arm, 0, 0.9)
    fault(run)
    problems = health.run_problems(run, "", references())
    assert [problem for problem in problems if found in problem], problems


def test_an_unreadable_part_hides_nothing() -> None:
    """The other checks still report what they find."""
    run = opened("GZ", 0, 0.9)
    run["config"]["adam_lr"] = 0.5
    run["growth"][3]["added_neurons"] = 31
    del run["epochs"][0]["test_loss"]
    problems = "; ".join(health.run_problems(run, "", references()))
    assert all(text in problems for text in ("option adam_lr", "dates, blocks or amounts", "KeyError: 'test_loss'"))


def test_later_epochs_are_not_compared() -> None:
    """After the first opening, an arm is its own."""
    run = opened("Z", 0, 0.9)
    run["epochs"][1]["train_loss"] = 0.9
    assert health.run_problems(run, "", references()) == []


def test_logs_are_read() -> None:
    """A missing log and a suspicious one are problems."""
    assert health.run_problems(opened("GZ", 0, 0.9), None, references()) == ["no log"]
    assert health.run_problems(opened("GZ", 0, 0.9), "RuntimeError", references()) == ["Error"]


def test_plan_of_the_openings() -> None:
    """Ranges follow each other inside a block, and the widths are their sums."""
    plan = health.planned(tiny("GT", 0, 0.9), "zero")
    assert plan.dates == tuple(range(1, 21)) and plan.widths() == [11, 23, 45, 90, 11, 23, 45, 90]
    assert [plan.ranges()[event] for event in (3, 8, 12, 16, 18)] == [[0, 32], [32, 52], [52, 68], [68, 81], [81, 90]]
    assert health.planned(tiny("GT", 0, 0.9), None).dates == (0,) * 20
    assert width_analysis.parameters(plan.widths()) == fixed("E", 0, 0.9)["final_parameters"]


def test_health_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A complete folder passes; a missing run, two logs, and runs of two commits, do not. No result is printed."""
    known = references()
    new = [opened("Z", 0, 0.8765), opened("GD", 0, 0.8765), opened("repeat", 0, 0.9)]
    widths = write(tmp_path / "fixed", [run for arm in analysis.FIXED for run in known[arm].values()])
    grown = write(tmp_path / "procedure", [run for arm in analysis.GROWN for run in known[arm].values()])
    logs = tmp_path / "logs"
    logs.mkdir()
    for index in (562, 574, 580):
        (logs / f"bn-followup-1_{index}.err").write_text("")
    folder = write(tmp_path / "runs", new)
    rest = [str(logs), str(widths), str(grown), "--expect"]
    assert health.main([str(folder), *rest, "562,574,580"]) == 0
    printed = capsys.readouterr().out
    assert printed.count("PASS") == 3 and "8765" not in printed and "87.65" not in printed
    assert health.main([str(folder), *rest, "562,568,574,580"]) == 1
    assert "index 568: 0 runs, expected 1" in capsys.readouterr().out
    (logs / "older").mkdir()
    (logs / "older" / "bn-followup-0_562.err").write_text("")
    assert health.main([str(folder), *rest, "562,574,580"]) == 1
    assert "2 logs, of which only one can be this run's" in capsys.readouterr().out
    (logs / "older" / "bn-followup-0_562.err").unlink()
    (logs / "bn-followup-1_562.err").write_text("Traceback (most recent call last)")
    assert health.main([str(folder), *rest, "562,574,580"]) == 1 and "Traceback" in capsys.readouterr().out
    (logs / "bn-followup-1_562.err").unlink()
    assert health.main([str(folder), *rest, "562,574,580"]) == 1 and "no log" in capsys.readouterr().out
    (logs / "bn-followup-1_562.err").write_text("")
    other = copy.deepcopy(new)
    other[0]["environment"]["gromo_sha"] = "other"
    assert health.main([str(write(tmp_path / "other", other)), *rest, "562,574,580"]) == 1
    assert "do not share one commit" in capsys.readouterr().out
    for run in other:
        run["environment"] |= {"gromo_sha": "new", "torch": "3"}
    assert health.main([str(write(tmp_path / "newer", other)), *rest, "562,574,580"]) == 0
    assert "have other versions: [('2', " in capsys.readouterr().out
