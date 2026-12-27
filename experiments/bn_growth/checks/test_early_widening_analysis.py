"""Tests of ``early_widening_analysis.py`` and ``early_widening_health.py`` on synthetic records. No model is built.

Usage::

    python -m pytest experiments/bn_growth/checks/test_early_widening_analysis.py

``early_widening_compare.py`` applies the same health functions to the harness's own
records, so that the layout assumed here cannot drift from the real one.
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import statistics
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import early_widening_analysis as analysis  # noqa: E402
import early_widening_health as health  # noqa: E402
import test_early_blocks_analysis as blocks  # noqa: E402
import test_opening_analysis as opening  # noqa: E402
from branch_analysis import Estimate  # noqa: E402
from test_procedure_analysis import change, write  # noqa: E402
from test_width_analysis import UNIT_NOISE  # noqa: E402


ABOVE, SMALL, UNCLEAR = analysis.ABOVE, analysis.SMALL, analysis.UNCLEAR
SEEDS, KNOWN_SEEDS = range(10), range(6)
#: Half-width of the 95% interval of ``UNIT_NOISE`` (t with 9 degrees of freedom).
UNIT_HALF_WIDTH = 2.262157 / math.sqrt(10)
LEVELS = {"E": 92.4, "ER": 92.4, "BW": 92.35, "B": 92.05, "W": 91.8, "GD": 91.45}
#: The openings at the widths of seed 0, written out: block, first and last-plus-one channel, epoch.
FIRST = [(*channels, 0) for channels in blocks.FIRST]
OPENINGS = {
    "B": blocks.OPENINGS["B"], "ER": [*FIRST, *((*channels, 0) for *channels, _epoch in blocks.LATER)],
    "BW": [*FIRST, (2, 23, 45, 3), (3, 32, 90, 4), (6, 23, 45, 7), (7, 32, 90, 8)],
}
OPTIONS = {
    "B": blocks.OPTIONS["B"], "ER": blocks.SEQUENCE | {"open_epochs": ",".join("0" * 20)},
    "BW": {"open_layers": "0,1,2,3,4,5,6,7,2,3,6,7", "open_amounts": "11,23,23,32,11,23,23,32,22,58,22,58",
           "open_epochs": "0,0,0,0,0,0,0,0,3,4,7,8"},
}
FIRST_INDEX = {"ER": 599, "BW": 609, "B": 613}


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def values(levels: Mapping[str, float], half_widths: Mapping[str, float] | None = None) -> dict[str, list[float]]:
    """Accuracies per arm and seed. An arm differs from one without noise with its half-width of the interval."""
    noise = {arm: width / UNIT_HALF_WIDTH for arm, width in (half_widths or {}).items()}
    return {arm: [level + 0.2 * seed + noise.get(arm, 0) * UNIT_NOISE[seed]
                  for seed in (KNOWN_SEEDS if arm in analysis.CONTEXT else SEEDS)] for arm, level in levels.items()}


def test_contrasts_by_hand() -> None:
    """Every difference has the right arms and sign."""
    levels = {"E": 1.0, "ER": 2.0, "BW": 4.0, "B": 8.0, "W": 16.0, "GD": 32.0}
    found = {name: set(per_seed)
             for name, per_seed in analysis.contrasts({arm: [level] * 10 for arm, level in levels.items()}).items()}
    assert found == {"ER - B": {-6.0}, "BW - B": {-4.0}, "ER - BW": {-2.0}, "E - ER": {-1.0}, "E - B": {-7.0},
                     "E - BW": {-3.0}}
    assert set(analysis.RULED) == {"ER - B", "BW - B", "ER - BW", "E - ER"}


@pytest.mark.parametrize(("low", "high", "expected"), [
    (0.001, 0.2, ABOVE), (0.001, 0.9, ABOVE), (0.0, 0.299, SMALL), (-0.4, 0.299, SMALL), (-0.4, -0.1, SMALL),
    (0.0, 0.3, UNCLEAR), (-0.001, 0.301, UNCLEAR), (-0.4, 0.9, UNCLEAR)])
def test_answers(low: float, high: float, expected: str) -> None:
    """The planned limits: strictly above 0, or not and strictly below 0.3, or neither."""
    assert analysis.answer(Estimate((low + high) / 2, -9, 9, low, high, 0.5, 10)) == expected


@pytest.mark.parametrize(("gain", "half_width", "expected"), [
    (0.21, 0.2, ABOVE), (0.19, 0.2, UNCLEAR), (0.09, 0.2, SMALL), (0.11, 0.2, UNCLEAR), (-0.19, 0.2, SMALL),
    (-0.21, 0.2, SMALL)])
def test_answers_use_the_95_interval_of_ten_seeds(gain: float, half_width: float, expected: str) -> None:
    """Every ruled contrast is judged on its own t interval with 9 degrees of freedom."""
    for name in analysis.RULED:
        first, second = name.split(" - ")
        levels = dict.fromkeys(LEVELS, 92.0) | {first: 92.0 + gain}
        found = analysis.decide(values(levels, {second: half_width}))
        assert found["answers"][name] == expected
        assert found["entirely below 0"][name] == (gain < -half_width)


#: The plan's table: a condition on (BW - B, ER - BW, ER - B) and a row, to be read from the top.
TABLE: tuple[tuple[Callable[[str, str, str], bool], int], ...] = (
    (lambda gain, rest, _cost: gain == ABOVE and rest == SMALL, 1), (lambda gain, _rest, _cost: gain == ABOVE, 2),
    (lambda _gain, rest, _cost: rest == ABOVE, 3), (lambda _gain, _rest, cost: cost == SMALL, 4),
    (lambda _gain, _rest, cost: cost == ABOVE, 5), (lambda *_answers: True, 6))
READINGS = {
    (1, ABOVE): "less than 0.3 points of the cost of late widening remain", (2, ABOVE): "is read from ER - BW",
    (3, SMALL): "even by epoch 8; widening by epoch 8 instead of 20 gains less than 0.3 points",
    (3, UNCLEAR): "even by epoch 8; what widening by epoch 8 instead of 20 gains stays open",
    (4, SMALL): "late widening costs less than 0.3 points", (4, UNCLEAR): "late widening costs less than 0.3 points",
    (5, SMALL): "late widening costs accuracy; early widening saves less than 0.3 points of it",
    (5, UNCLEAR): "late widening costs accuracy; how much of it early widening saves stays open",
    (6, SMALL): "undecided", (6, UNCLEAR): "undecided",
}


def test_every_combination_has_its_row() -> None:
    """The 81 combinations of the four answers lead to the first row of the plan's table that applies."""
    seen = set()
    for gain, rest, cost, restarts in itertools.product((ABOVE, SMALL, UNCLEAR), repeat=4):
        row = analysis.row_of({"BW - B": gain, "ER - BW": rest, "ER - B": cost, "E - ER": restarts})
        assert row == next(number for condition, number in TABLE if condition(gain, rest, cost))
        assert analysis.reading(row, gain).endswith(READINGS[row, gain])
        seen.add((row, gain))
    assert seen == set(READINGS)


@pytest.mark.parametrize(("early", "wide", "row", "dates", "proven"), [
    (0.35, 0.35, 1, "BW", True), (0.19, 0.38, 2, "BW", True), (-0.01, 0.35, 3, "B", False),
    (0.12, 0.35, 3, "BW", False), (-0.01, 0.0, 4, "B", False), (0.12, 0.2, 5, "BW", False),
    (0.14, 0.145, 4, "BW", False), (0.12, 0.149, 4, "BW", False), (-0.2, 0.05, 3, "B", True),
    (-0.2, -0.2, 4, "B", True)])
def test_causes_reach_their_rows(early: float, wide: float, row: int, dates: str, proven: bool) -> None:
    """BW and ER above B by these gains, with independent noise: half-widths of 0.15, and 0.21 for ER - BW."""
    accuracy = values(LEVELS | {"BW": LEVELS["B"] + early, "ER": LEVELS["B"] + wide}, {"BW": 0.15})
    other = [math.sqrt(9 / 8) * value for value in (1, 1, -1, -1, 1, 1, -1, -1, 0, 0)]
    accuracy["ER"] = [value + 0.15 / UNIT_HALF_WIDTH * noise for value, noise in zip(accuracy["ER"], other)]
    found = analysis.decide(accuracy)
    assert (found["row"], found["later experiments"]) == (row, {"dates of": dates, "proven": proven})
    assert found["reading"] == analysis.reading(row, found["answers"]["BW - B"])


def test_undecided() -> None:
    """Row 6 needs ER - B to be unclear, with nothing above 0."""
    found = analysis.decide(values(LEVELS | {"BW": 92.2, "ER": 92.2, "B": 92.05}, {"B": 0.2}))
    assert (found["row"], found["reading"]) == (6, "undecided")
    assert found["later experiments"] == {"dates of": "BW", "proven": False}


@pytest.mark.parametrize(("cost", "half_width", "kept"), [
    (0.11, 0.1, True), (0.09, 0.1, False), (-0.2, 0.1, False), (0.15, 0.2, False)])
def test_restarts_are_read_separately(cost: float, half_width: float, kept: bool) -> None:
    """Only E - ER above 0 makes later runs keep Adam's state, and it changes neither the row nor the dates."""
    found = analysis.decide(values(LEVELS | {"E": LEVELS["ER"] + cost}, {"E": half_width}))
    without = analysis.decide(values(LEVELS))
    assert found["keep Adam's state"] is kept
    assert all(found[name] == without[name] for name in ("row", "reading", "later experiments"))


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def fixed(seed: int, accuracy: float = 0.9) -> dict[str, Any]:
    """A finished run of E."""
    run = opening.fixed("E", seed, accuracy)
    run["config"] |= {"batch_size": 128, "limit_train_batches": None}
    return run


def with_closed(run: dict[str, Any]) -> dict[str, Any]:
    """The run with the median of the outgoing weights of the channels that an event does not open."""
    for event in run["growth"]:
        state, width = event["channels_installed"], run["hidden_widths"][event["layer_index"]]
        state["fan_out_other"] = state["fan_out_new"] if event["added_neurons"] < width else None
    return run


def new(arm: str, seed: int, accuracy: float = 0.9) -> dict[str, Any]:
    """A new run. In these records every seed has the widths of seed 0, so the openings are those written out above."""
    run = blocks.late(seed)
    run["config"] |= OPTIONS[arm] | {"followup_index": FIRST_INDEX[arm] + seed, "open_dates": None,
                                     "restart_dates": "1,20"}
    blocks.ending(blocks.reopened(run, OPENINGS[arm]), accuracy)
    later = {"ER": 0.02, "BW": 0.025, "B": 0.03}[arm]
    run["final_ablation"]["groups"] = {
        "regrowths": {"events": list(range(8, len(OPENINGS[arm]))), "recalibrated_accuracy": accuracy - later}}
    return with_closed(run)


def known_b(seed: int, accuracy: float = 0.9) -> dict[str, Any]:
    """A finished run of B."""
    return with_closed(blocks.early("B", seed, accuracy))


def stage(levels: Mapping[str, float], half_widths: Mapping[str, float] | None = None
          ) -> dict[str, dict[int, dict[str, Any]]]:
    """Every arm by seed, with these accuracies in points."""
    builders: dict[str, Callable[[int, float], dict[str, Any]]] = {
        "E": fixed, "ER": lambda seed, level: new("ER", seed, level),
        "BW": lambda seed, level: new("BW", seed, level),
        "B": lambda seed, level: (known_b if seed in KNOWN_SEEDS else lambda *of: new("B", *of))(seed, level),
        "W": lambda seed, level: blocks.early("W", seed, level), "GD": blocks.late}
    accuracy = values(LEVELS | levels, half_widths)
    return {arm: {seed: build(seed, accuracy[arm][seed] / 100) for seed in range(len(accuracy[arm]))}
            for arm, build in builders.items()}


def folders(path: Path, runs: Mapping[str, Mapping[int, dict[str, Any]]]) -> list[str]:
    """The four folders that the analysis reads, with the other runs that they hold."""
    fresh = [run for arm in ("ER", "BW", "B") for run in runs[arm].values() if run["config"]["followup_index"] >= 599]
    finished = [*(runs["B"][seed] for seed in KNOWN_SEEDS), *runs["W"].values(),
                *(blocks.early("N", seed) for seed in KNOWN_SEEDS)]
    same_widths = [opening.fixed("F", seed, 0.9) for seed in SEEDS]
    late = [*runs["GD"].values(), *(opening.opened("Z", seed, 0.9) for seed in KNOWN_SEEDS)]
    return [str(write(path / "runs", fresh)), str(write(path / "early", finished)),
            str(write(path / "fixed", [*runs["E"].values(), *same_widths])), str(write(path / "late", late))]


def test_analysis_from_the_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Records go to their arms, and B's finished and new runs are one arm of ten seeds."""
    paths = folders(tmp_path, stage({}, {"BW": 0.1}))
    assert analysis.main([*paths, "--output", str(tmp_path / "result.json")]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith(
        "ER - B: above 0\nBW - B: above 0\nER - BW: small\nE - ER: small\n"
        "row 1: early widening helps, and less than 0.3 points of the cost of late widening remain\n"
        "later growth experiments: all blocks from the start, the dates of BW (proven; BW - B: +0.3000 "
        "[+0.2000, +0.4000], SD 0.1398)\n"
        "restarts of Adam: they stay (E - ER: +0.0000 [+0.0000, +0.0000], SD 0.0000)\n")
    assert "  BW - B: +0.3000 [+0.2000, +0.4000]" in printed and "  E - B: +0.3500 [+0.3500, +0.3500]" in printed
    result = json.loads((tmp_path / "result.json").read_text())
    primary = result["contrasts"]["final test accuracy, points"]
    assert set(primary) == {"ER - B", "BW - B", "ER - BW", "E - ER", "E - B", "E - BW"}
    assert all(entry["estimate"]["n"] == 10 for entry in primary.values())
    assert result["lost without the later channels"] == {
        "ER": pytest.approx(1), "BW": pytest.approx(1.5), "B": pytest.approx(2)}
    assert {arm: len(lost) for arm, lost in result["lost without an event's channels"].items()} == {
        "ER": 20, "BW": 12, "B": 20}
    assert result["blocks"]["BW"]["seeds 0, 1, 2, 3, 4, 5, 6, 7, 8, 9"][8:] == ["S2B0", "S3B0", "S2B1", "S3B1"]
    assert result["additivity"]["estimate"]["n"] == 6
    assert (result["row"], result["later experiments"]) == (1, {"dates of": "BW", "proven": True})


def test_what_is_refused(tmp_path: Path) -> None:
    """A missing, unfinished or second run stops the analysis, whichever folder it is in."""
    paths = folders(tmp_path, stage({}))
    for folder, name, message in ((0, "603.json", "arm ER: seeds"), (0, "618.json", "arm BW: seeds"),
                                  (0, "621.json", "arm B: seeds"), (1, "583.json", "missing: B seed 2"),
                                  (1, "592.json", "missing: W seed 5"), (2, "517.json", "missing: E seed 9"),
                                  (3, "574.json", "missing: GD seed 0")):
        path = Path(paths[folder]) / name
        text = path.read_text()
        path.unlink()
        with pytest.raises(ValueError, match=message):
            analysis.main(paths)
        path.write_text(text.replace('"status": "done"', '"status": "killed"'))
        with pytest.raises(ValueError, match="status killed"):
            analysis.main(paths)
        path.write_text(text)
        (Path(paths[folder]) / "zz.json").write_text(text)
        with pytest.raises(ValueError, match="second run"):
            analysis.main(paths)
        (Path(paths[folder]) / "zz.json").unlink()


def test_an_extra_seed_is_refused() -> None:
    """The number of seeds was fixed before any run."""
    runs = stage({})
    runs["ER"][10] = new("ER", 9)
    with pytest.raises(ValueError, match="arm ER: seeds"):
        analysis.analyse(runs)


@pytest.mark.parametrize(("index", "seed", "arm"), [
    (599, 0, "ER"), (608, 9, "ER"), (609, 0, "BW"), (618, 9, "BW"), (619, 6, "B"), (622, 9, "B"),
    (598, 5, None), (623, 10, None), (619, 0, None), (609, 6, None), (581, 0, None)])
def test_arms_by_index(index: int, seed: int, arm: str | None) -> None:
    """The planned indices and seeds."""
    assert analysis.arm_of({"config": {"followup_index": index, "seed": seed}}) == arm


def test_the_verdicts_read_the_final_accuracy() -> None:
    """Every other readout tells another story here, and changes no verdict."""
    runs = stage({}, {"BW": 0.1})
    for seed, run in runs["BW"].items():
        run["final_test"]["loss"] += 0.5
        run["final_ablation"]["reference"]["recalibrated_accuracy"] = 0.5
        for epoch in run["epochs"][:-1]:
            epoch["test_accuracy"] = 0.5 + 0.001 * seed
            epoch["test_loss"] += 0.5
    result = analysis.analyse(runs)
    assert result["row"] == 1
    means = {name: {contrast: entry["estimate"].mean for contrast, entry in found.items()}
             for name, found in result["contrasts"].items()}
    assert means["final test accuracy, points"]["BW - B"] == pytest.approx(0.3)
    assert means["final test loss"]["BW - B"] == pytest.approx(0.5)
    assert means["test accuracy at epoch 40, points"]["BW - B"] < -30
    assert {f"test accuracy at epoch {epoch}, points" for epoch in (20, 30, 40)} <= set(means)
    assert {"lowest test loss", "training loss of the last epoch",
            "final test accuracy with recalibrated BatchNorm, points"} <= set(means)


def test_means_of_the_last_epochs() -> None:
    """They hold exactly the last 3 and 5 epochs, in points."""
    run = {"epochs": [{"test_accuracy": 0.01 * epoch} for epoch in range(1, 51)]}
    read = analysis.readouts()
    assert read["mean test accuracy of the last 3 epochs, points"](run) == pytest.approx(49)
    assert read["mean test accuracy of the last 5 epochs, points"](run) == pytest.approx(48)


def test_descriptions_next_to_the_verdicts() -> None:
    """The two groups of seeds, the sum of the known gains and the table of seeds come from the primary readout."""
    runs = stage({"BW": 92.25, "ER": 92.5})
    for seed in range(6, 10):  # the new seeds tell another story
        blocks.ending(runs["BW"][seed], 0.95)
    for run in runs["BW"].values():
        run["final_ablation"]["reference"]["recalibrated_accuracy"] = 0.5
    result = analysis.analyse(runs)
    apart = {seeds: {name: entry["estimate"] for name, entry in found.items()}
             for seeds, found in result["contrasts by seeds"].items()}
    assert set(apart) == {"seeds 0-5", "seeds 6-9"}
    assert (apart["seeds 0-5"]["BW - B"].mean, apart["seeds 0-5"]["BW - B"].n) == (pytest.approx(0.2), 6)
    assert apart["seeds 6-9"]["BW - B"].mean == pytest.approx(statistics.fmean(
        95 - 92.05 - 0.2 * seed for seed in range(6, 10)))
    assert apart["seeds 6-9"]["ER - B"].n == 4
    # B + W - GD is 92.4 for seed 0.
    assert result["additivity"]["estimate"].mean == pytest.approx(-0.15)
    lines = analysis.report(result).splitlines()
    table = lines.index("final test accuracy, points, by seed (W and GD: seeds 0-5 only, also in the means above)")
    assert lines[table + 1:table + 7] == [
        f"  {arm}: " + " ".join(f"{100 * run['final_test']['accuracy']:.2f}" for run in runs[arm].values())
        for arm in ("E", "ER", "BW", "B", "W", "GD")]
    assert "  BW - (B + W - GD): -0.1500 [-0.1500, -0.1500], SD 0.0000" in lines


def test_every_section_of_the_report() -> None:
    """Each section names its readout and holds its own numbers, in the order of the seeds and of the events."""
    runs = stage({}, {"BW": 0.5})
    runs["BW"] = dict(reversed(runs["BW"].items()))
    for run in runs["BW"].values():
        run["final_test"]["loss"] += 0.5
    text, table = analysis.report(analysis.analyse(runs)), values(LEVELS, {"BW": 0.5})["BW"]
    assert "\n  BW: " + " ".join(f"{value:.2f}" for value in table) + "\n" in text
    losses = text.split("\nfinal test loss\n")[1].split("\n\n")[0].splitlines()
    assert losses[1] == "  BW - B: +0.5000 [+0.5000, +0.5000], SD 0.0000" and "BW 0.5200" in losses[-1]
    assert all(f"\n{name}\n" in text for name in analysis.readouts())
    assert "seeds 0-5 only\n  ER - B: +0.3500" in text and "seeds 6-9 only\n  ER - B: +0.3500" in text
    assert "S2B0 S3B0 S2B1 S3B1\n  B, seeds" in text
    assert "  BW: " + " ".join(f"{1 + 0.1 * event:+.2f}" for event in range(12)) + "\n" in text
    assert text.endswith("  ER: +1.00\n  BW: +1.50\n  B: +2.00")


def test_report_of_the_other_answers() -> None:
    """An interval below 0, an unproven choice and costly restarts are named as such."""
    lines = analysis.report(analysis.analyse(stage({"E": 92.6, "ER": 92.2, "BW": 91.95, "B": 92.0}, {"BW": 0.04}))
                            ).splitlines()
    assert lines[1] == "BW - B: small, entirely below 0" and lines[0] == "ER - B: above 0"
    assert lines[4].startswith("row 3: ") and "the dates of B (proven" in lines[5]
    assert lines[6].startswith("restarts of Adam: they cost accuracy") and "unproven for grown networks" in lines[6]
    lines = analysis.report(analysis.analyse(stage({"BW": 92.06}, {"BW": 0.1}))).splitlines()
    assert "the dates of BW (unproven" in lines[5]


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


FINISHED = {"E": {seed: fixed(seed) for seed in SEEDS}, "B": {seed: known_b(seed) for seed in KNOWN_SEEDS}, "W": {}}


def problems_of(run: dict[str, Any], arm: str, seed: int = 0, **others: dict[str, Any] | None) -> list[str]:
    """What the health check finds in a run, next to healthy runs of its seed unless others are given (None: none)."""
    of_seed = {(name, seed): new(name, seed) for name in ("ER", "BW", "B") if name != "B" or seed > 5}
    of_seed |= {(name, seed): other for name, other in others.items()}
    of_seed[arm, seed] = run
    return health.run_problems(run, "", copy.deepcopy(FINISHED),
                               {key: other for key, other in of_seed.items() if other is not None})


@pytest.mark.parametrize(("arm", "seed"), [("ER", 0), ("ER", 9), ("BW", 5), ("BW", 6), ("B", 6), ("B", 9)])
def test_healthy_runs_pass(arm: str, seed: int) -> None:
    """A run as planned has no problem, whatever its accuracy."""
    assert problems_of(new(arm, seed, 0.87), arm, seed) == []


@pytest.mark.parametrize("arm", ["ER", "BW", "B"])
def test_plans_by_hand(arm: str) -> None:
    """The plans derived from E's widths are those written out above."""
    plan = health.planned(arm, FINISHED["E"][0]["hidden_widths"])
    found = [(block, *channels, date) for block, channels, date in zip(plan.blocks, plan.ranges(), plan.dates)]
    assert found == OPENINGS[arm]
    assert plan.options == OPTIONS[arm] | {"open_dates": None, "restart_dates": "1,20", "open_start": "default",
                                           "start_from_growing": True}


def shifted(run: dict[str, Any]) -> None:
    """Every later opening of BW one epoch late, in the record and in its options."""
    run["config"]["open_epochs"] = "0,0,0,0,0,0,0,0,4,5,8,9"
    for event in run["growth"][8:]:
        event["epoch"] += 1


def rescaled(run: dict[str, Any]) -> None:
    """Later channels that changed while they were closed, by far less than their size may differ from the default."""
    run["growth"][9]["channels_installed"]["fan_out_new"] *= 1.0001


def whole_blocks(run: dict[str, Any]) -> None:
    """ER with one event per block, which is the same network."""
    run["config"] |= blocks.OPTIONS["W"] | {"open_epochs": "0,0,0,0,0,0,0,0"}
    blocks.reopened(run, [(block, first, last, 0) for block, first, last, _epoch in blocks.WHOLE])


FAULTS: list[tuple[str, Callable[[dict[str, Any]], Any], str]] = [
    ("BW", change("status", "killed"), "status killed"),
    ("BW", change("environment/host", "margpu020"), "ran on margpu020"),
    ("BW", change("environment/gromo_sha", None), "no commit"),
    ("ER", change("config/followup_index", 581), "not a run of this stage"),
    ("ER", change("config/followup_index", 623), "not a run of this stage"),
    ("ER", change("config/seed", 1), "not a run of this stage"),
    ("ER", change("config/adam_lr", 0.5), "option adam_lr"),
    ("ER", change("config/open_start", None), "option open_start"),
    ("ER", change("config/start_from_growing", False), "option start_from_growing"),
    ("ER", change("config/restart_dates", None), "option restart_dates"),
    ("BW", change("config/restart_dates", "3,8"), "option restart_dates"),
    ("BW", change("config/open_dates", "1,20"), "option open_dates"),
    ("BW", change("config/open_amounts", OPTIONS["B"]["open_amounts"]), "option open_amounts"),
    ("BW", change("config/another_option", True), "option another_option"),
    ("ER", change("hidden_widths/0", 12), "not E's widths"),
    ("ER", whole_blocks, "dates, blocks or amounts"), ("ER", whole_blocks, "option open_layers"),
    ("BW", shifted, "dates, blocks or amounts"), ("BW", shifted, "option open_epochs"),
    ("ER", change("growth/12/epoch", 3), "dates, blocks or amounts"),
    ("ER", change("open_channels/3", 32), "open at the end"),
    ("BW", change("final_parameters", 1_003_758), "parameters"),
    ("ER", change("epochs/0/channels", []), "recorded after an epoch"),
    ("ER", change("epochs/7/lr", 0.5), "learning rates"),
    ("ER", change("epochs/30/train_loss", None), "not finite"),
    ("ER", change("epochs/-1/train_loss", 3.0), "did not fall"),
    ("BW", change("data_order/3", "other"), "not that of index 508"),
    ("ER", change("started_from_growing", []), "other copied tensors than the finished runs'"),
    ("BW", change("started_from_growing", ["post_net.4.weight"]), "other copied tensors than the finished runs'"),
    ("ER", change("growth/3/channels_installed/fan_out_new", 1.37), "other weights than B's"),
    ("ER", change("growth/19/channels_installed/gain_new", 0.99), "other weights than B's"),
    ("ER", change("growth/3/channels_installed/fan_out_new", 1.37), "other weights than BW's"),
    ("BW", change("growth/3/channels_installed/bias_new", 0.01), "other weights than B's"),
    ("BW", change("growth/8/channels_installed/bias_new", 0.01), "another gain or bias"),
    ("BW", change("growth/11/channels_installed/fan_out_new", 0.0), "other outgoing weights than default"),
    ("BW", rescaled, "changed before they opened, events [9]"),
    ("BW", change("growth/3/channels_installed/fan_out_other", 1.37), "changed before they opened, events [9]"),
    ("BW", change("growth/3/channels_installed/fan_out_other", 1.37), "epochs 1-3 against index 581"),
    ("BW", lambda run: run["growth"][8].update(test_loss_after=run["growth"][8]["test_loss_before"]),
     "changed nothing"),
    ("BW", change("growth/9/test_loss_before", 0.5), "is not the epoch's"),
    ("BW", lambda run: run["growth"][8].pop("test_loss_before"), "effect of the openings: unreadable"),
    ("ER", change("epochs/4/optimizer_steps", [1950]), "Adam's steps at the end of 1 epochs, first 5"),
    ("BW", change("epochs/14/optimizer_steps", [2730]), "Adam's steps at the end of 1 epochs, first 15"),
    ("ER", change("epochs/21/optimizer_steps", [390]), "Adam's steps at the end of 1 epochs, first 22"),
    ("ER", lambda run: run["epochs"][5].pop("optimizer_steps"), "restarts: unreadable"),
    ("BW", change("epochs/2/train_loss", 0.1), "epochs 1-3 against index 581"),
    ("BW", change("epochs/2/channels/1/gain_new", 0.1), "epochs 1-3 against index 581"),
    ("BW", change("initial_test/loss", 0.1), "epochs 1-3 against index 581"),
    ("ER", change("epochs/30/channels/4/fan_out_new", 0.0), "stayed 0"),
    ("ER", blocks.frozen(19), "did not train, events [19]"),
    ("BW", blocks.frozen(11), "did not train, events [11]"),
    ("ER", change("epochs/30/channels/4/gain_new", None), "a channel state that is missing"),
    ("ER", change("final_ablation", {"error": "x"}), "no final ablation"),
    ("ER", change("final_ablation/check/loss", 7.0), "changed the network"),
    ("BW", lambda run: run["final_ablation"]["events"].pop(), "left out an event"),
    ("ER", change("final_ablation/groups", {}), "group of later channels"),
    ("ER", change("final_ablation/groups/regrowths/events", list(range(8))), "group of later channels"),
    ("BW", lambda run: run["final_ablation"]["groups"]["regrowths"]["events"].pop(), "group of later channels"),
    ("BW", change("final_ablation/groups/regrowths", {}), "lacks the accuracy without the later channels"),
    ("ER", lambda run: run["final_ablation"]["events"][3].pop("recalibrated_accuracy"), "lacks an accuracy"),
    ("ER", change("growth", None), "unreadable record"),
]


@pytest.mark.parametrize(("arm", "fault", "found"), FAULTS)
def test_faults_are_found(arm: str, fault: Callable[[dict[str, Any]], Any], found: str) -> None:
    """Each fault in the record of a run is reported."""
    run = new(arm, 0)
    fault(run)
    problems = problems_of(run, arm)
    assert [problem for problem in problems if found in problem], problems


@pytest.mark.parametrize(("fault", "found"), [
    (change("epochs/2/train_loss", 0.1), "epochs 1-3 against index 615"),
    (change("growth/3/channels_installed/fan_out_new", 1.37), "other weights than BW's"),
    (change("growth/15/channels_installed/fan_out_new", 1.37), "other weights than ER's"),
    (change("data_order/3", "other"), "not that of index 514"),
    (change("epochs/20/optimizer_steps", [780]), "Adam's steps"),
    (change("config/open_epochs", OPTIONS["ER"]["open_epochs"]), "option open_epochs")])
def test_faults_of_a_new_b_are_found(fault: Callable[[dict[str, Any]], Any], found: str) -> None:
    """B of the new seeds is compared with E, ER and BW of its seed."""
    run = new("B", 6)
    fault(run)
    problems = problems_of(run, "B", 6)
    assert [problem for problem in problems if found in problem], problems


def test_later_epochs_are_not_compared() -> None:
    """After BW's first widening the arms are their own, and ER shares no epoch with another run."""
    for arm, epoch in (("BW", 4), ("ER", 1)):
        run = new(arm, 0)
        run["epochs"][epoch - 1]["train_loss"] = 1.9
        assert problems_of(run, arm) == []


def test_partners() -> None:
    """BW and B of a new seed accuse each other. A missing partner is a problem, a missing other arm is not."""
    bad = new("BW", 6)
    bad["epochs"][1]["test_loss"] = 0.01
    assert problems_of(new("B", 6), "B", 6, BW=bad) == ["epochs 1-3 against index 615: 1 differences, first "
                                                        "/epochs[1]/test_loss"]
    assert problems_of(bad, "BW", 6) == ["epochs 1-3 against index 619: 1 differences, first /epochs[1]/test_loss"]
    assert problems_of(new("B", 6), "B", 6, BW=None) == ["no finished run of BW to compare with"]
    assert problems_of(new("BW", 6), "BW", 6, B=None) == ["no finished run of B to compare with"]
    assert problems_of(new("ER", 6), "ER", 6, B=None) == ["no finished run of B to compare with"]
    assert problems_of(new("B", 6), "B", 6, ER=None) == [] == problems_of(new("BW", 0), "BW", 0, ER=None)


def test_a_start_that_every_new_arm_shares_is_found() -> None:
    """The finished runs say which tensors are copied, not the other new runs."""
    others = {arm: new(arm, 6) for arm in ("ER", "BW", "B")}
    for run in others.values():
        run["started_from_growing"] = []
    for arm, run in others.items():
        assert problems_of(run, arm, 6, **{name: other for name, other in others.items() if name != arm}) == [
            "other copied tensors than the finished runs'"]


def test_health_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The trial passes; missing runs, two logs, two commits or other versions than the finished runs' do not."""
    trial = [new("ER", 0, 0.8765), new("BW", 0, 0.8765), new("BW", 6, 0.8765), new("B", 6, 0.8765)]
    for run in trial:
        ablation = run["final_ablation"]
        run["epochs"][-1]["test_loss"] = 0.4321
        for test in (run["final_test"], ablation["reference"], ablation["check"]):
            test["loss"] = 0.4321
    indices = "599,609,615,619"
    early = write(tmp_path / "early", [*FINISHED["B"].values(), *(blocks.early(arm, seed) for arm in "WN"
                                                                 for seed in KNOWN_SEEDS)])
    fixed = write(tmp_path / "fixed", list(FINISHED["E"].values()))
    logs = tmp_path / "logs"
    logs.mkdir()
    for index in indices.split(","):
        (logs / f"bn-followup-1_{index}.err").write_text("")
    folder, rest = write(tmp_path / "runs", trial), [str(logs), str(early), str(fixed), "--expect"]
    assert health.main([str(folder), *rest, indices]) == 0
    printed = capsys.readouterr().out
    assert printed.count("PASS") == 4 and not any(
        digits in printed for digits in ("8765", "87.65", "4321", "43.21"))
    assert "615 BW seed 6" in printed and "619 B seed 6" in printed
    assert health.main([str(folder), *rest, "599-600,609,615,619"]) == 1
    assert "index 600: 0 runs, expected 1" in capsys.readouterr().out
    assert health.main([str(folder), *rest, "599,609,615"]) == 1
    assert "index 619: 1 runs, expected 0" in capsys.readouterr().out
    (logs / "older").mkdir()
    (logs / "older" / "bn-followup-0_599.err").write_text("")
    assert health.main([str(folder), *rest, indices]) == 1
    assert "2 logs, of which only one can be this run's" in capsys.readouterr().out
    (logs / "older" / "bn-followup-0_599.err").unlink()
    (logs / "bn-followup-1_599.err").write_text("Traceback (most recent call last)")
    assert health.main([str(folder), *rest, indices]) == 1 and "Traceback" in capsys.readouterr().out
    (logs / "bn-followup-1_599.err").unlink()
    assert health.main([str(folder), *rest, indices]) == 1 and "no log" in capsys.readouterr().out
    (logs / "bn-followup-1_599.err").write_text("")
    other = copy.deepcopy(trial)
    other[0]["environment"]["gromo_sha"] = "other"
    assert health.main([str(write(tmp_path / "commits", other)), *rest, indices]) == 1
    assert "do not share one commit" in capsys.readouterr().out
    for name, changed in itertools.product(("torch", "driver", "cudnn"), ([0], [0, 1, 2, 3])):
        other = copy.deepcopy(trial)
        for position in changed:
            other[position]["environment"][name] = "3"
        assert health.main([str(write(tmp_path / f"{name}{len(changed)}", other)), *rest, indices]) == 1
        printed = capsys.readouterr().out
        assert "stop and decide: the finished runs have other versions" in printed and printed.count("PASS") == 4
    other = copy.deepcopy(trial)
    other[2]["status"] = "killed"
    assert health.main([str(write(tmp_path / "killed", other)), *rest, indices]) == 1
    printed = capsys.readouterr().out
    assert "status killed" in printed and "no finished run of BW to compare with" in printed
    assert (printed.count("PASS"), printed.count("FAIL")) == (2, 2)
    (fixed / "516.json").unlink()
    with pytest.raises(ValueError, match="missing: E seed 8"):
        health.main([str(folder), *rest, indices])
    (tmp_path / "empty").mkdir()
    assert health.main([str(tmp_path / "empty"), *rest, indices]) == 2
