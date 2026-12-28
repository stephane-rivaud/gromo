"""Tests of ``cause_analysis.py`` and ``cause_health.py`` on synthetic records. No model is built.

Usage::

    python -m pytest experiments/bn_growth/checks/test_cause_analysis.py

``cause_compare.py`` applies the same functions to the harness's own records, so that the layout assumed here cannot
drift from the real one.
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cause_analysis as analysis  # noqa: E402
import cause_health as health  # noqa: E402
import test_early_blocks_analysis as blocks  # noqa: E402
import test_early_widening_analysis as widening  # noqa: E402
import test_tiny_widths_analysis as tiny  # noqa: E402
import width_analysis  # noqa: E402
from branch_analysis import Estimate  # noqa: E402
from test_procedure_analysis import change, write  # noqa: E402
from test_width_analysis import UNIT_NOISE  # noqa: E402

ABOVE, BELOW, SMALL, UNCLEAR = analysis.ABOVE, analysis.BELOW, analysis.SMALL, analysis.UNCLEAR
SEEDS = range(10, 20)
LEVELS = {"TG2": 92.7, "Q": 92.4, "P2": 92.5}
#: The options that new runs have and finished ones have not, as the harness records them when they are not used.
UNUSED = {"openings_from_source": False, "refreshed_scores": None}


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("low", "high", "expected"), [
    (0.001, 0.1, ABOVE), (0.001, 0.9, ABOVE), (0.0, 0.199, SMALL), (-0.4, 0.199, SMALL), (-0.4, 0.0, SMALL),
    (-0.4, -0.001, BELOW), (0.0, 0.2, UNCLEAR), (-0.4, 0.9, UNCLEAR)])
def test_answers(low: float, high: float, expected: str) -> None:
    """The planned limits: the whole interval above or below 0, or else its upper end strictly below 0.2."""
    assert analysis.answer(Estimate((low + high) / 2, -9, 9, low, high, 0.5, 10)) == expected


#: The plan's table: a condition on (step - random, step - start, random - start) and its row, read from the top.
TABLE: tuple[tuple[Callable[[str, str, str], bool], str], ...] = (
    (lambda step, lead, _random: step == ABOVE and lead == ABOVE, "1a"),
    (lambda step, _lead, _random: step == ABOVE, "1b"),
    (lambda step, lead, random: step in (SMALL, BELOW) and ABOVE in (random, lead), "2"),
    (lambda step, _lead, _random: step in (SMALL, BELOW), "3"), (lambda *_answers: True, "4"))


def test_every_combination_is_read_as_planned() -> None:
    """All combinations of the three answers have the plan's row, and every row a reading and a next step."""
    reached = set()
    for step, lead, random in itertools.product((ABOVE, BELOW, SMALL, UNCLEAR), repeat=3):
        row = analysis.row_of({"TG2 - Q": step, "TG2 - P2": lead, "Q - P2": random})
        assert row == next(name for condition, name in TABLE if condition(step, lead, random))
        reached.add(row)
    assert reached == set(analysis.ROWS) == {"1a", "1b", "2", "3", "4"}
    assert "start at zero" in analysis.ROWS["1a"][1] and "not shown to beat the start" in analysis.ROWS["1b"][0]
    assert all("drop TINY's step" in analysis.ROWS[row][1] for row in ("2", "3"))
    assert "random channels" in analysis.ROWS["2"][1] and "from the start" in analysis.ROWS["3"][1]
    assert analysis.ROWS["4"][0] == "undecided" and "no seeds are added" in analysis.ROWS["4"][1]


def values(levels: Mapping[str, float], half_widths: Mapping[str, float] | None = None) -> dict[str, list[float]]:
    """Accuracies per arm and seed. An arm differs from one without noise with its half-width of the interval."""
    noise = {arm: width / tiny.UNIT_HALF_WIDTH for arm, width in (half_widths or {}).items()}
    return {arm: [level + 0.2 * place + noise.get(arm, 0) * UNIT_NOISE[place] for place in range(len(SEEDS))]
            for arm, level in levels.items()}


def test_contrasts_by_hand() -> None:
    """Every difference has the right arms and sign."""
    found = analysis.contrasts(values({"TG2": 1.0, "Q": 2.0, "P2": 4.0}))
    assert {name: (round(sum(per_seed) / 10, 9), len(per_seed)) for name, per_seed in found.items()} == {
        "TG2 - Q": (-1, 10), "TG2 - P2": (-3, 10), "Q - P2": (-2, 10)}


@pytest.mark.parametrize(("gain", "half_width", "expected"), [
    (0.11, 0.1, ABOVE), (0.09, 0.1, SMALL), (0.11, 0.12, UNCLEAR), (-0.09, 0.1, SMALL), (-0.11, 0.1, BELOW)])
def test_answers_use_the_95_interval_of_ten_seeds(gain: float, half_width: float, expected: str) -> None:
    """Every contrast is judged on its own t interval with 9 degrees of freedom."""
    for name in analysis.CONTRASTS:
        first, second = name.split(" - ")
        levels = dict.fromkeys(LEVELS, 92.0) | {first: 92.0 + gain}
        assert analysis.decide(values(levels, {second: half_width}))["answers"][name] == expected


@pytest.mark.parametrize(("levels", "row"), [
    ({"TG2": 92.3}, "1a"), ({"TG2": 92.3, "P2": 92.3}, "1b"), ({"TG2": 92.3, "Q": 92.3}, "2"), ({}, "3"),
    ({"Q": 92.3}, "2"), ({"P2": 92.3}, "3")])
def test_causes_reach_their_rows(levels: Mapping[str, float], row: str) -> None:
    """With little noise, each cause of the gain leads to the row that names it."""
    result = analysis.decide(values(dict.fromkeys(LEVELS, 92.0) | levels, {"P2": 0.05}))
    assert (result["row"], result["reading"], result["next"]) == (row, *analysis.ROWS[row])


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def refreshed(event: Mapping[str, Any]) -> dict[str, Any]:
    """Logged scores that fit their singular values. The best block is the one after the block that grew."""
    own, best = event["equal_cost"], (event["layer_index"] + 1) % health.BLOCKS
    spectra = [[round((0.04 if block == best else 0.03) / (rank + 1), 6) for rank in range(64)]
               for block in range(health.BLOCKS)]
    neurons = [sum(value**2 for value in values_[:amount]) for values_, amount in zip(spectra, own["amounts"])]
    whole = [score + 0.1 for score in neurons]
    index = neurons.index(max(neurons))
    return {"rule": own["rule"], "amounts": own["amounts"], "neurons": neurons, "score": whole,
            "choices": {"neurons": index, "score": index}, "index": index, "singular_values": spectra, "batches": 50,
            "loss_before_eval": 1.05, "peak_memory_gib": None, "seconds": 12.0}


def known(seed: int) -> dict[str, Any]:
    """A finished run of TG."""
    run = tiny.grown(seed)
    for number, event in enumerate(run["growth"]):
        event |= {"loss_before_eval": 1.2, "loss_before_train": 1.0, "loss_installed_eval": 1.1 - 0.001 * number,
                  "loss_installed_train": 0.99 - 0.0001 * number, "seconds": 25.0}
    return run


def renamed(run: dict[str, Any], seed: int, index: int) -> dict[str, Any]:
    """The run under another seed and follow-up index, with images of its own."""
    run["config"] |= UNUSED | {"seed": seed, "followup_index": index}
    if seed >= 10:
        run["data_order"] = [f"{seed} {epoch}" for epoch in range(len(run["data_order"]))]
        run["initial_test"] = {"loss": 2.35, "accuracy": 0.1}
    return run | {"run": f"index {index}"}


def grown(seed: int, accuracy: float = 0.9) -> dict[str, Any]:
    """A run of TG2: the options and the start of the TG run of seed ``seed - 10``."""
    run = renamed(known(seed - 10), seed, 656 + seed - 10)
    run["config"]["refreshed_scores"] = 50
    for event in run["growth"]:
        event["refreshed"] = refreshed(event)
    blocks.ending(run, accuracy)
    return run


def from_source(run: dict[str, Any], source: Mapping[str, Any]) -> dict[str, Any]:
    """The run at the final widths of another one."""
    widths = source["final_widths"]
    size = width_analysis.parameters(widths)
    for epoch in run["epochs"]:
        epoch["parameters"] = size
    run["config"] |= tiny.UNUSED | {
        "hidden_widths": health.tiny.as_text(widths), "widths_from_index": source["config"]["followup_index"],
        "widths_source_dir": ["somewhere"]}
    return run | {
        "hidden_widths": list(widths), "initial_parameters": size, "final_parameters": size,
        "widths_source": {"path": "x", "run": source["run"], "host": source["environment"]["host"],
                          "gromo_sha": source["environment"]["gromo_sha"], "final_parameters": size}}


def final(seed: int, accuracy: float = 0.9) -> dict[str, Any]:
    """A run of P2."""
    return from_source(renamed(tiny.equal_shares(seed - 10, accuracy), seed, 676 + seed - 10), grown(seed))


def copied(source: Mapping[str, Any], index: int, accuracy: float = 0.9) -> dict[str, Any]:
    """A run of Q, or of the GPU check: the copy of a run that TINY grew."""
    seed = source["config"]["seed"]
    run = from_source(renamed(tiny.equal_shares(seed % 10, accuracy), seed, index), source)
    openings, opened = [], [0] * health.BLOCKS
    for block, amount, date in [*((block, width, 0) for block, width in enumerate(tiny.START)),
                                *((event["layer_index"], event["added_neurons"], event["epoch"])
                                  for event in source["growth"])]:
        openings.append((block, opened[block], opened[block] + amount, date))
        opened[block] += amount
    run["final_ablation"]["events"] = [{"events": [number], "recalibrated_accuracy": 0.8}
                                       for number in range(len(openings))]
    blocks.ending(blocks.reopened(run, openings), accuracy)
    run["config"] |= {
        "openings_from_source": True, "open_start": "default", "restart_dates": "1,20",
        "start_widths": health.tiny.as_text(tiny.START), "target_widths": health.tiny.as_text(tiny.EQUAL),
        "open_layers": ",".join(str(block) for block, _first, _last, _date in openings),
        "open_amounts": ",".join(str(last - first) for _block, first, last, _date in openings),
        "open_epochs": ",".join(str(date) for _block, _first, _last, date in openings)}
    for number, event in enumerate(run["growth"]):
        block = event["layer_index"]
        if number < health.BLOCKS:
            event["channels_installed"]["fan_out_new"] = 0.98 * math.sqrt(
                width_analysis.OUTPUTS[block] / tiny.EQUAL[block] / 3)
        elif event["epoch"] == run["growth"][number - 1]["epoch"]:
            # The openings of one date follow each other.
            before = run["growth"][number - 1]
            event |= {f"test_{name}_before": before[f"test_{name}_after"] for name in ("loss", "accuracy")}
            event["test_loss_after"] = before["test_loss_after"] + 0.01
    return run | {"started_from_growing": source["started_from_growing"], "initial_test": dict(source["initial_test"])}


def stopped(run: dict[str, Any]) -> dict[str, Any]:
    """The first nine epochs of a run."""
    run = copy.deepcopy(run)
    run["config"]["stop_after_epoch"] = 9
    for name in ("epochs", "data_order"):
        run[name] = run[name][:9]
    last = run["epochs"][-1]
    run["final_test"] = {"loss": last["test_loss"], "accuracy": last["test_accuracy"]}
    return run | {"status": "stopped", "stopped_after_epoch": 9}


def trial(index: int) -> dict[str, Any]:
    """A run of the GPU check."""
    if index == 688:
        return stopped(copied(known(0), index))
    run = stopped(renamed(known(0) if index == 686 else tiny.widened(0), 0, index))
    if index == 687:
        run["config"] |= tiny.UNUSED | {"replicate_tag": 2}
        run["growth"] = [event for event in run["growth"] if event["epoch"] <= 9]
        return run
    run["config"]["refreshed_scores"] = 50
    for event in run["growth"]:
        event["refreshed"] = refreshed(event)
    return run


BUILDERS: dict[str, Callable[[int, float], dict[str, Any]]] = {
    "TG2": grown, "Q": lambda seed, level: copied(grown(seed), 666 + seed - 10, level), "P2": final}


def folders(path: Path, levels: Mapping[str, float] | None = None, half_widths: Mapping[str, float] | None = None
            ) -> str:
    """A folder with the 33 new runs."""
    accuracy = values(LEVELS | (levels or {}), half_widths)
    runs = [build(seed, accuracy[arm][seed - 10] / 100) for arm, build in BUILDERS.items() for seed in SEEDS]
    return str(write(path / "runs", [*runs, *map(trial, (686, 687, 688))]))


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def test_analysis_from_the_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Records go to their arms, and the report holds the verdict of the rules on the final accuracy."""
    folder = folders(tmp_path, {}, {"TG2": 0.1})
    assert analysis.main([folder, "--output", str(tmp_path / "result.json")]) == 0
    printed, result = capsys.readouterr().out, json.loads((tmp_path / "result.json").read_text())
    assert printed.startswith("TG2 - Q: above 0 (+0.3000 [+0.2000, +0.4000], SD 0.1398)\nTG2 - P2: above 0 (+0.2000")
    assert f"row 1a: {analysis.ROWS['1a'][0]}\nnext: {analysis.ROWS['1a'][1]}\n" in printed
    assert "a grown network beats its own widths a second time" in printed
    assert "extra images" in printed and "Adam restarts" in printed and "not one of 0.1" in printed
    assert "\n  means: TG2 93.6000, Q 93.3000, P2 93.4000\n" in printed
    assert "\n  Q: " + " ".join(f"{92.4 + 0.2 * place:.2f}" for place in range(10)) + "\n" in printed
    primary = result["contrasts"]["final test accuracy, points"]
    assert {name: entry["estimate"]["n"] for name, entry in primary.items()} == dict.fromkeys(analysis.CONTRASTS, 10)
    assert primary["Q - P2"]["estimate"]["mean"] == pytest.approx(-0.1)
    assert result["widths"] == [grown(10)["final_widths"]] * 10
    assert result["million multiply-adds"][0] == pytest.approx(
        width_analysis.multiply_adds(grown(10)["final_widths"]) / 1e6)
    assert result["minutes of a TG2 run"]["refreshed scores"] == pytest.approx(24 * 12 / 60)
    assert result["minutes of a TG2 run"]["growth steps"] == pytest.approx(24 * 25 / 60)
    assert result["minutes of a TG2 run"]["whole run"] == pytest.approx(grown(10)["seconds"] / 60)
    assert result["choices"]["steps"] == result["scores"]["by place"]["all steps"]["steps"] == 240
    chosen = [10 * tiny.CHOSEN.count(block) for block in range(8)]
    assert result["choices"]["steps per block"] == chosen
    # In these records the refreshed scores choose the next block.
    assert result["scores"]["refreshed steps per block"] == chosen[-1:] + chosen[:-1]
    assert f"blocks that the refreshed scores choose: {chosen[-1:] + chosen[:-1]}\n" in printed


def test_the_verdict_reads_the_final_accuracy(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The accuracy with recalibrated BatchNorm, here far lower for TG2, leads to no verdict."""
    folder = folders(tmp_path)
    for path in Path(folder).glob("65[6-9].json"):
        run = json.loads(path.read_text())
        run["final_ablation"]["reference"]["recalibrated_accuracy"] = 0.5
        path.write_text(json.dumps(run))
    assert analysis.main([folder, "--output", str(tmp_path / "result.json")]) == 0
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["row"] == "1a"
    secondary = result["contrasts"]["final test accuracy with recalibrated BatchNorm, points"]
    assert secondary["TG2 - Q"]["estimate"]["mean"] < -10 and secondary["Q - P2"]["estimate"]["mean"] > -1
    assert capsys.readouterr().out.startswith("TG2 - Q: above 0 (+0.3000 [")


@pytest.mark.parametrize(("start", "words"), [
    (92.7, "not above 0: it stays open, it is not refuted"),
    (93.7, "below 0: here the grown network is worse than its own widths")])
def test_a_lead_that_is_not_above_0(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], start: float, words: str) -> None:
    """The plan's words for the lead over the same widths from the start, unless it is refuted."""
    assert analysis.main([folders(tmp_path, {"P2": start})]) == 0
    printed = capsys.readouterr().out
    assert "row 1b: " in printed and f"from the start real? {words}\n" in printed


def test_what_is_refused(tmp_path: Path) -> None:
    """A missing, unfinished or second run, or an arm with other widths, stops the analysis."""
    folder = Path(folders(tmp_path))
    for name, message in (("658.json", "arm TG2: seeds"), ("675.json", "arm Q: seeds"), ("676.json", "arm P2: seeds")):
        path = folder / name
        text = path.read_text()
        path.unlink()
        with pytest.raises(ValueError, match=message):
            analysis.main([str(folder)])
        path.write_text(json.dumps(json.loads(text) | {"status": "running"}))
        with pytest.raises(ValueError, match="status running"):
            analysis.main([str(folder)])
        path.write_text(text)
    run = json.loads((folder / "680.json").read_text())
    (folder / "680.json").write_text(json.dumps(run | {"hidden_widths": tiny.EVEN}))
    with pytest.raises(ValueError, match="seed 14: the arms end with other widths"):
        analysis.main([str(folder)])
    (folder / "680.json").write_text(json.dumps(run))
    (folder / "again.json").write_text((folder / "670.json").read_text())
    with pytest.raises(ValueError, match="a second run"):
        analysis.main([str(folder)])


def scored(own: tuple[float, float], fresh: tuple[float, float], drops: tuple[float, float], best: float,
           epoch: int = 3) -> dict[str, Any]:
    """A growth step of block 1: its scores (of the new channels, whole) with the run's and with refreshed statistics,
    its loss drops in train and eval mode, and the best refreshed score of another block.
    """
    lagging = 1.5 if epoch == 3 else 0.9
    return {"layer_index": 1, "epoch": epoch,
            "equal_cost": {"neurons": [0.0, own[0]], "score": [0.0, own[1]], "index": 1},
            "refreshed": {"neurons": [best, fresh[0]], "score": [0.0, fresh[1]], "index": int(fresh[0] >= best),
                          "loss_before_eval": 1.1},
            "loss_before_train": 1.0, "loss_installed_train": 1.0 - drops[0],
            "loss_before_eval": lagging, "loss_installed_eval": lagging - drops[1]}


def scored_runs() -> dict[int, dict[str, Any]]:
    """Three seeds with one step after epoch 3 and one after epoch 4.

    The refreshed whole score is 10 times the drop in train mode, and the run's score of the new channels 10 times the
    drop in eval mode, plus 5 at the second step. The refreshed score of the block that grew is 12% below the best one
    at the first step, and 5% at the second.
    """
    drops = {10: ((0.4, 0.1), (0.1, 0.7)), 11: ((0.3, 0.3), (0.25, 0.5)), 12: ((0.2, 0.2), (0.6, 0.9))}
    return {seed: {"growth": [
        scored((10 * first[1], 1.0), (4.4, 10 * first[0]), first, 5.0),
        scored((10 * second[1] + 5, 1.0), (1.0, 10 * second[0]), second, 1.05, 4)]}
        for seed, (first, second) in drops.items()}


def test_score_reading_by_hand() -> None:
    """Every correlation reads its own score, loss and grouping, and the steps are counted by their place."""
    found = analysis.score_reading(scored_runs())
    correlations = found["correlations"]
    assert correlations["refreshed, whole, train mode"] == {
        "all steps": pytest.approx(1), "between seeds": pytest.approx(1)}
    own = correlations["as in the run, new channels, eval mode"]
    # Without the mean of each step number the 5 of the second step is gone; without that of each seed it is not.
    assert own["between seeds"] == pytest.approx(1) and own["all steps"] < 0.99
    assert correlations["as in the run, whole, train mode"] == {"all steps": None, "between seeds": None}
    assert correlations["refreshed, whole, eval mode"]["all steps"] < 0.5
    assert found["refreshed steps per block"] == [6, 0, 0, 0, 0, 0, 0, 0]
    places = found["by place"]
    assert {name: entry["steps"] for name, entry in places.items()} == {
        "all steps": 6, "first of a date": 6}
    assert places["all steps"]["clearly others"] == 3 and places["all steps"]["other choices"] == 6
    assert places["all steps"]["lag"] == {"as in the run": pytest.approx(0.2), "refreshed": pytest.approx(0.1)}
    assert places["all steps"]["correlation"] == {"as in the run": None, "refreshed": pytest.approx(1)}


def test_steps_after_one_epoch_are_told_apart() -> None:
    """Only the first step of a date follows training."""
    runs = scored_runs()
    for run in runs.values():
        run["growth"][1]["epoch"] = 3
    places = analysis.score_reading(runs)["by place"]
    assert {name: entry["steps"] for name, entry in places.items()} == {
        "all steps": 6, "first of a date": 3, "later of a date": 3}
    assert places["first of a date"]["lag"]["as in the run"] == pytest.approx(0.5)
    assert places["later of a date"]["lag"]["as in the run"] == pytest.approx(-0.1)
    assert (places["first of a date"]["clearly others"], places["later of a date"]["clearly others"]) == (3, 0)


def test_what_following_means() -> None:
    """A score follows the drop in train mode if the intervals of both correlations are above 0."""
    found = analysis.score_reading(scored_runs())["followed"]
    perfect = {"correlation": pytest.approx(1), "low95": pytest.approx(1), "high95": pytest.approx(1)}
    assert found["refreshed"] == {"all steps": perfect, "between seeds": perfect, "follows": True}
    nothing = {"correlation": None, "low95": None, "high95": None}
    assert found["as in the run"] == {"all steps": nothing, "between seeds": nothing, "follows": None}


def test_seeds_that_disagree_do_not_show_that_a_score_follows() -> None:
    """The correlation is above 0, but a resample of one seed three times, 1 in 27, gives -1 or 1."""
    runs = scored_runs()
    for step, score in zip(runs[12]["growth"], (2.6, 2.5), strict=True):
        step["refreshed"]["score"][1] = score
    found = analysis.score_reading(runs)["followed"]["refreshed"]
    assert found["all steps"] == {
        "correlation": pytest.approx(0.515, abs=1e-3), "low95": pytest.approx(-1), "high95": pytest.approx(1)}
    assert found["follows"] is False


@pytest.mark.parametrize(("shared", "all_steps"), [(1.0, 0.98), (-1.0, -0.98)])
def test_a_trend_over_the_steps_is_not_enough(shared: float, all_steps: float) -> None:
    """A score that knows only the number of the step does not follow; nor is a useful one read from its trend."""
    signs = [(1 if place % 2 else -1, 1 if place % 4 > 1 else -1) for place in range(12)]
    runs = {seed: {"growth": [
        scored((1.0, 1.0), (1.0, shared * trend + 0.1 * other), (trend + 0.1 * own, 0.5), 2.0, epoch)
        for epoch, trend in ((3, 1.0), (4, 0.0))]} for seed, (own, other) in enumerate(signs)}
    found = analysis.score_reading(runs)["followed"]["refreshed"]
    low, high = sorted((found["all steps"]["low95"] * shared, found["all steps"]["high95"] * shared))
    assert found["all steps"]["correlation"] == pytest.approx(all_steps, abs=0.03) and 0.9 < low < high
    assert found["between seeds"]["correlation"] == pytest.approx(0, abs=1e-9)
    assert found["between seeds"]["low95"] < -0.2 and found["between seeds"]["high95"] > 0.2
    assert found["follows"] is False


def test_the_report_puts_every_number_beside_its_name(tmp_path: Path) -> None:
    """Every number of the descriptions is another one here, so that none can stand in the place of another."""
    runs = analysis.group_runs(Path(folders(tmp_path)), analysis.NEW)
    result = analysis.analyse(runs)
    result["widths"] = [[seed] * 8 for seed in analysis.SEEDS]
    entry = {"all steps": {"correlation": 0.11, "low95": 0.12, "high95": 0.13},
             "between seeds": {"correlation": 0.14, "low95": 0.15, "high95": 0.16}, "follows": True}
    other = {"all steps": {"correlation": -0.21, "low95": -0.22, "high95": 0.23},
             "between seeds": {"correlation": -0.24, "low95": -0.25, "high95": 0.26}, "follows": False}
    result["scores"] |= {
        "followed": {"as in the run": other, "refreshed": entry},
        "correlations": {"refreshed, whole, eval mode": {"all steps": 0.31, "between seeds": 0.32}},
        "by place": {"first of a date": {
            "steps": 41, "other choices": 42, "clearly others": 43, "lag": {"as in the run": 0.44, "refreshed": 0.45},
            "correlation": {"as in the run": 0.46, "refreshed": 0.47}}}}
    printed, words = analysis.report(result), "loss before growth, eval minus train mode"
    for line in (
            "  scores as in the run: -0.21 [-0.22, +0.23], -0.24 [-0.25, +0.26]: not shown",
            "  scores refreshed: +0.11 [+0.12, +0.13], +0.14 [+0.15, +0.16]: it follows",
            "  the condition for a test of growing with refreshed statistics is met "
            "(it is necessary, not sufficient)",
            "  refreshed, whole, eval mode: +0.31, +0.32",
            "  first of a date (41): another block at 42; the block that grew scores over 10% below the best at 43",
            f"    as in the run: {words} +0.4400; whole score with train-mode drop +0.46",
            f"    refreshed: {words} +0.4500; whole score with train-mode drop +0.47"):
        assert line in printed.splitlines(), line
    for place, seed in enumerate(analysis.SEEDS):
        assert f"final widths {','.join([str(seed)] * 8)}" in next(
            line for line in printed.splitlines() if line.startswith(f"  seed {seed}: ")), place
    for follows, answer in ((False, "statistics is not met"), (None, "statistics cannot be judged")):
        result["scores"]["followed"]["refreshed"] = entry | {"follows": follows}
        assert answer in analysis.report(result)


def test_centred() -> None:
    """Each value loses the mean of its group."""
    assert analysis.centred([1.0, 5.0, 3.0, 9.0], [0, 1, 0, 1]) == [-1.0, -2.0, 1.0, 2.0]


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


def finished() -> dict[str, dict[int, dict[str, Any]]]:
    """The finished runs that the health check reads, for seeds 0 and 1."""
    return {"TG": {seed: known(seed) for seed in (0, 1)}, "E": {seed: tiny.equal_shares(seed) for seed in (0, 1)},
            "BW": {0: tiny.widened(0)}}


def problems_of(run: dict[str, Any], source: dict[str, Any] | None = None, log: str | None = "") -> list[str]:
    """What the health check says of a run, with the finished runs and the TG2 run of its seed."""
    seed = run["config"]["seed"]
    return health.run_problems(run, log, finished(), {seed: source or grown(seed)} if seed >= 10 else {})


def new(arm: str, seed: int = 10) -> dict[str, Any]:
    """A new run at the usual accuracy."""
    return BUILDERS[arm](seed, 0.9)


@pytest.mark.parametrize("run", [*(new(arm, seed) for arm in BUILDERS for seed in (10, 11)),
                                 *map(trial, (686, 687, 688))], ids=lambda run: str(run["config"]["followup_index"]))
def test_healthy_runs_pass(run: dict[str, Any]) -> None:
    """Every kind of run has a record without problems."""
    assert problems_of(run) == []


def without_refresh(run: dict[str, Any]) -> None:
    """Step 5 logs the step's own scores as the refreshed ones."""
    event = run["growth"][4]
    event["refreshed"] |= event["equal_cost"]


TG2_FAULTS: list[tuple[Callable[[dict[str, Any]], None], str]] = [
    (change("status", "running"), "status running"), (change("config/stats_batches", 8), "option stats_batches"),
    (change("config/refreshed_scores", None), "option refreshed_scores"),
    (change("config/start_widths", "1,1,1,1,1,1,1,1"), "option start_widths"),
    (change("config/split_statistics", 32), "option split_statistics"),
    (change("config/openings_from_source", True), "option openings_from_source"),
    (change("initial_test/loss", 2.3), "the start of another seed"), (change("initial_parameters", 5), "parameters at"),
    (change("started_from_growing", []), "other copied tensors"),
    (change("growth/4/refreshed", None), "step 5: no refreshed scores"),
    (change("growth/4/refreshed/batches", 5), "step 5: refreshed scores of other channels, or after another refresh"),
    (change("growth/4/refreshed/amounts", [1] * 8), "step 5: refreshed scores of other channels"),
    (change("growth/4/refreshed/index", 7), "step 5: the block that the refreshed scores choose"),
    (change("growth/4/refreshed/neurons/7", 1e-6), "step 5: refreshed scores that do not follow from the singular"),
    (without_refresh, "step 5: refreshed scores that are the step's own"),
    (change("growth/4/refreshed/loss_before_eval", 1.2), "step 5: refreshed scores that are the step's own"),
    (change("growth/4/refreshed/loss_before_eval", None), "step 5: a refreshed score that is not finite"),
    (change("growth/4/loss_before_train", None), "step 5: a loss that is not finite"),
    (change("data_order", known(0)["data_order"]), "the images of another seed"),
    (change("growth/4/equal_cost/neurons/6", 9.0), "step 5: the choice of the block"),
    (change("growth/4/gap_train", 2e-6), "step 5: an installed loss is not the searched one"),
    (change("growth/5/epoch", 5), "the dates of the growth steps"), (change("final_widths/3", 9), "the final widths"),
    (change("epochs/9/lr", 1.0), "learning rates"), (change("epochs/9/train_loss", None), "not finite"),
    (change("data_order/9", "10 8"), "data order"), (change("epochs/9/optimizer_steps", [780]), "Adam's steps"),
    (change("epochs/3/channels/2/fan_out_new", 0.01), "did not train, events [2]"),
    (change("final_ablation/events", []), "left out an event"),
    (change("environment/host", "margpu020"), "ran on margpu020"),
]


@pytest.mark.parametrize(("fault", "found"), TG2_FAULTS)
def test_faults_of_grown_runs(fault: Callable[[dict[str, Any]], None], found: str) -> None:
    """Every fault of a TG2 run is reported for what it is."""
    run = new("TG2")
    fault(run)
    assert any(found in problem for problem in problems_of(run)), problems_of(run)


COPY_FAULTS: list[tuple[Callable[[dict[str, Any]], None], str]] = [
    (change("status", "failed"), "status failed"), (change("config/adam_lr", 1.0), "option adam_lr"),
    (change("config/open_start", "zero"), "option open_start"), (change("config/restart_dates", None), "restart_dates"),
    (change("config/open_epochs", "0"), "option open_epochs"), (change("config/widths_from_index", 657), "widths_from"),
    (change("config/hidden_widths", "1"), "option hidden_widths"),
    (change("widths_source/run", "TG 1"), "the widths come from another run"),
    (change("growth/9/epoch", 4), "dates, blocks or amounts of the openings"),
    (change("growth/9/added_neurons", 1), "dates, blocks or amounts of the openings"),
    (change("growth/9/channel_range", [0, 1]), "dates, blocks or amounts of the openings"),
    (change("open_channels/0", 1), "the channels that are open at the end"),
    (change("final_parameters", 1), "parameters"), (change("hidden_widths/0", 1), "other widths than the source's"),
    (change("initial_test/loss", 2.35002), "another test loss before training than the source run's"),
    (change("started_from_growing", []), "other copied tensors"),
    (change("growth/2/channels_installed/fan_out_new", 0.1), "other outgoing weights than default"),
    (change("growth/12/channels_installed/fan_out_new", 0.0), "other outgoing weights than default"),
    (change("growth/12/channels_installed/gain_new", 0.5), "another gain or bias"),
    (change("growth/8/test_loss_before", 9.0), "an opening does not start from what came before it"),
    (change("growth/9/test_loss_before", 9.0), "an opening does not start from what came before it"),
    (change("growth/9/test_loss_after", None), "an opening holds a value that is not finite"),
    (change("epochs/9/lr", 1.0), "learning rates"), (change("data_order/9", "x"), "data order: not that of index 656"),
    (change("epochs/9/optimizer_steps", [780]), "Adam's steps"),
    (change("final_ablation/events", []), "left out an event"),
    (change("final_ablation/reference/recalibrated_accuracy", None), "lacks an accuracy"),
]


def test_an_opening_that_changes_nothing_is_reported() -> None:
    """The second opening of a date has the test loss that the first one left."""
    run = new("Q")
    run["growth"][9]["test_loss_after"] = run["growth"][9]["test_loss_before"]
    assert "an opening changed nothing" in problems_of(run)


@pytest.mark.parametrize(("fault", "found"), COPY_FAULTS)
def test_faults_of_copies(fault: Callable[[dict[str, Any]], None], found: str) -> None:
    """Every fault of a copy is reported for what it is."""
    run = new("Q")
    fault(run)
    assert any(found in problem for problem in problems_of(run)), problems_of(run)


@pytest.mark.parametrize(("fault", "found"), [
    (change("hidden_widths/0", 1), "widths"), (change("widths_source/run", "TG 1"), "another run than"),
    (change("config/widths_from_index", 666), "option widths_from_index"),
    (change("config/seed", 11), "not a run of this stage"),
    (change("config/restart_dates", "1,20"), "option restart_dates"),
    (change("config/openings_from_source", True), "option openings_from_source"),
    (change("epochs/9/lr", 1.0), "learning rates"), (change("final_parameters", 1), "parameters"),
    (change("data_order/0", "x"), "data order: not that of index 656"), (change("growth", [{}]), "the network grew"),
    (change("final_ablation/check/loss", 9.0), "the final ablation changed the network")])
def test_faults_of_final_widths(fault: Callable[[dict[str, Any]], None], found: str) -> None:
    """Every fault of a P2 run is reported for what it is."""
    run, source = new("P2"), grown(10)
    fault(run)
    problems = health.run_problems(run, "", finished(), {10: source, 11: source})
    assert any(found in problem for problem in problems), problems


@pytest.mark.parametrize(("index", "fault", "found"), [
    (686, change("epochs/8/train_loss", 0.1), "repeat: 1 differences, first /epochs[8]/train_loss"),
    (686, change("growth/7/gap_eval", 1e-9), "repeat: 1 differences, first /growth[7]/gap_eval"),
    (686, change("growth/7/refreshed", None), "step 8: no refreshed scores"),
    (686, change("config/refreshed_scores", 5), "option refreshed_scores"),
    (686, change("status", "done"), "status done"),
    (687, change("config/replicate_tag", None), "option replicate_tag"),
    (687, change("data_order/3", "x"), "repeat: 1 differences, first /data_order[3]"),
    (687, change("growth/9/test_loss_after", 0.0), "repeat: 1 differences"),
    (688, change("initial_test/loss", 2.31), "another test loss before training than the source run's"),
    (688, change("stopped_after_epoch", 8), "stopped after epoch 8"),
    (688, change("epochs/8/channels/3/gain_new", None), "a channel state that is missing or not finite"),
    (688, change("epochs/8/channels/3/fan_out_new", 0), "open channels whose outgoing weights stayed 0"),
    (688, change("data_order/3", "x"), "data order: not that of index 623"),
    (688, change("epochs/8/lr", 1.0), "learning rates"),
    (688, change("epochs/8/optimizer_steps", [780]), "Adam's steps"),
    (688, change("growth/31/channel_range", [0, 1]), "dates, blocks or amounts of the openings")])
def test_faults_of_the_gpu_check(index: int, fault: Callable[[dict[str, Any]], None], found: str) -> None:
    """A run of the GPU check that is not what it repeats or copies is reported."""
    run = trial(index)
    fault(run)
    assert any(found in problem for problem in problems_of(run)), problems_of(run)


def test_an_array_job_may_name_the_source_folder_for_every_run() -> None:
    """Only the copies and the final widths read it, but every run of the job records it."""
    for run in (new("TG2"), *map(trial, (686, 687, 688))):
        run["config"]["widths_source_dir"] = ["/some/job/results"]
        assert problems_of(run) == []


def test_a_short_repeat_is_reported() -> None:
    """A repeat or a copy with fewer epochs than its record says is not healthy."""
    for index in (686, 687, 688):
        run = trial(index)
        run["epochs"] = run["epochs"][:-1]
        assert problems_of(run), index


def test_a_copy_and_final_widths_need_a_healthy_source() -> None:
    """Neither is healthy if the TG2 run of the seed is not, or is missing."""
    source = grown(10)
    source["growth"][3]["gap_train"] = 1e-3
    for arm in ("Q", "P2"):
        assert problems_of(new(arm), source) == ["the TG2 run that it copies is not healthy"]
        assert health.run_problems(new(arm), "", finished(), {}) == [
            "no finished TG2 run of the seed to compare with"]


def test_smaller_statistics_batches_after_a_memory_failure() -> None:
    """The plan's remedy passes: a TG2 run with statistics in batches of 64, and what copies it."""
    source = grown(10)
    source["config"]["split_statistics"] = 64
    assert problems_of(source) == [] and problems_of(new("Q"), source) == [] and problems_of(new("P2"), source) == []


def test_a_run_needs_its_log() -> None:
    """A run without a log is not healthy, and neither is one whose log names an error."""
    assert problems_of(new("P2"), log=None) == ["no log"]
    assert problems_of(new("Q"), log="cusolver error") == ["cusolver"]


def test_health_from_the_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The whole stage passes; a missing run, a bad log, another commit or another version does not. No result shows."""
    runs, logs = folders(tmp_path), tmp_path / "logs"
    logs.mkdir()
    for index in range(656, 689):
        (logs / f"bn-followup-1_{index}.err").write_text("")
    records = {"fixed": [tiny.equal_shares(seed) for seed in range(10)],
               "widening": [*(tiny.widened(seed) for seed in range(10)), widening.new("ER", 0), widening.new("ER", 1)],
               "tiny": [*(known(seed) for seed in range(10)), tiny.fixed_width("R", 0)]}
    for found in records.values():
        for run in found:
            run["environment"] |= {"torch": "2", "driver": "1", "cudnn": 1}
    paths = [str(write(tmp_path / name, found)) for name, found in records.items()]
    options = [runs, str(logs), *paths, "--expect"]
    code = health.main([*options, "656-688"])
    printed = capsys.readouterr().out
    assert code == 0, printed
    assert printed.count("PASS") == 33 and "accuracy" not in printed and "loss" not in printed
    assert "final widths" not in printed
    assert health.main([*options, "656-688", "--show-widths"]) == 0
    assert capsys.readouterr().out.count("final widths") == 10
    assert health.main([*options, "656-687"]) == 1
    assert "index 688: 1 runs, expected 0" in capsys.readouterr().out
    log = logs / "bn-followup-1_666.err"
    log.write_text("cusolver error")
    assert health.main([*options, "656-688"]) == 1
    assert "666 Q seed 10 margpu030 FAIL" in capsys.readouterr().out
    log.write_text("")
    (logs / "bn-followup-2_666.err").write_text("")
    assert health.main([*options, "656-688"]) == 1
    assert "2 logs, of which only one can be this run's" in capsys.readouterr().out
    (logs / "bn-followup-2_666.err").unlink()
    path = Path(runs) / "661.json"
    text = path.read_text()
    path.write_text(json.dumps(json.loads(text) | {"data_order": grown(10)["data_order"]}))
    assert health.main([*options, "656-688"]) == 1
    assert "seeds 10 and 15 saw the same images" in capsys.readouterr().out
    path.write_text(text)
    path = Path(runs) / "687.json"
    run = json.loads(path.read_text())
    for name, message in (("gromo_sha", "do not share one commit"), ("torch", "stop and decide")):
        path.write_text(json.dumps(run | {"environment": run["environment"] | {name: "other"}}))
        assert health.main([*options, "656-688"]) == 1
        assert message in capsys.readouterr().out
