"""Tests of ``tiny_widths_analysis.py`` and ``tiny_widths_health.py`` on synthetic records. No model is built.

Usage::

    python -m pytest experiments/bn_growth/checks/test_tiny_widths_analysis.py

``tiny_widths_compare.py`` applies the same health functions to the harness's own records, so that the layout assumed
here cannot drift from the real one.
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
import test_early_blocks_analysis as blocks  # noqa: E402
import test_early_widening_analysis as widening  # noqa: E402
import tiny_widths_analysis as analysis  # noqa: E402
import tiny_widths_health as health  # noqa: E402
import width_analysis  # noqa: E402
from branch_analysis import Estimate  # noqa: E402
from test_procedure_analysis import change, write  # noqa: E402
from test_width_analysis import UNIT_NOISE  # noqa: E402


ABOVE, BELOW, SMALL, UNCLEAR = analysis.ABOVE, analysis.BELOW, analysis.SMALL, analysis.UNCLEAR
SEEDS = range(10)
#: Half-width of the 95% interval of ``UNIT_NOISE`` (t with 9 degrees of freedom).
UNIT_HALF_WIDTH = 2.262157 / math.sqrt(10)
LEVELS = {"TG": 92.7, "P": 92.8, "R": 92.5, "E": 92.45, "BW": 92.4, "N": 91.6}
#: Seed 0, written out from the plan: the start, equal shares, and the even split.
START, EQUAL, EVEN = ([11, 23, 23, 32] * 2, [11, 23, 45, 90] * 2, [132, 103, 63, 52, 132, 83, 53, 47])
#: The options that new runs have and finished ones have not, as the harness records them when they are not used.
UNUSED = {"start_widths": None, "target_widths": None, "first_growth_epoch": 1, "growths_per_date": 1,
          "split_statistics": None, "widths_from_index": None, "widths_source_dir": None}
#: Blocks that TINY's steps choose in the synthetic runs, and their final widths.
CHOSEN = [0, 4, 0, 4, 1, 5, 1, 5, 0, 4, 2, 6, 1, 5, 2, 6, 0, 4, 1, 5, 2, 6, 3, 7]


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("low", "high", "expected"), [
    (0.001, 0.2, ABOVE), (0.001, 0.9, ABOVE), (0.0, 0.299, SMALL), (-0.4, 0.299, SMALL), (-0.4, 0.0, SMALL),
    (-0.4, -0.001, BELOW), (0.0, 0.3, UNCLEAR), (-0.4, 0.9, UNCLEAR)])
def test_answers(low: float, high: float, expected: str) -> None:
    """The planned limits: the whole interval above or below 0, or else its upper end strictly below 0.3."""
    assert analysis.answer(Estimate((low + high) / 2, -9, 9, low, high, 0.5, 10)) == expected


#: The plan's table: a condition on (TG - BW, P - E) and its row, to be read from the top.
TABLE: tuple[tuple[Callable[[str, str], bool], int], ...] = (
    (lambda grown, _widths: grown == ABOVE, 1), (lambda _grown, widths: widths == ABOVE, 2),
    (lambda grown, widths: grown in (SMALL, BELOW) and widths in (SMALL, BELOW), 3), (lambda *_answers: True, 4))


def test_every_combination_is_read_as_planned() -> None:
    """All combinations of the five answers: the row, its reading and the next step."""
    for grown, widths, choice, split, cost in itertools.product((ABOVE, BELOW, SMALL, UNCLEAR), repeat=5):
        answers = {"TG - BW": grown, "P - E": widths, "P - R": choice, "R - E": split, "TG - P": cost}
        row, no_choice = analysis.row_of(answers), choice in (SMALL, BELOW)
        assert row == next(number for condition, number in TABLE if condition(grown, widths))
        text, after = analysis.reading(row, answers), analysis.next_step(row, answers)
        if row == 1:
            assert text.startswith("TINY's grown network beats BW")
            assert text.endswith("; the widths are a reason") == (widths == ABOVE)
            assert ("the gain comes from TINY's growth step" in text) == (widths in (SMALL, BELOW))
            assert after.startswith("keep TINY's step") and ("grows the even split" in after) == no_choice
        elif row == 2:
            assert ("growing loses the gain" in text and "not shown that growing" not in text) == (cost == BELOW)
            assert after == ("the next plan grows the even split with random channels at BW's dates" if no_choice
                             else "the next plan is about TINY's growth step")
        else:
            assert text == ("widths chosen this way are not worth having" if row == 3 else "undecided")
            assert after.startswith("stop choosing blocks by this rule") == (row == 3)
            assert ("equal shares stay" in after) == (split != ABOVE)
            assert ("the user decides" in after) == (split == ABOVE)


@pytest.mark.parametrize(("found", "computation", "expected"), [
    (ABOVE, 1.2, "TINY's choice is better than an even split"), (ABOVE, 1.21, "the user decides on one more control"),
    (UNCLEAR, 2.0, "not decided"), (SMALL, 2.0, "nothing worth having to an even split"),
    (BELOW, 1.0, "nothing worth having to an even split")])
def test_the_choice_is_read_with_its_computation(found: str, computation: float, expected: str) -> None:
    """P - R alone says whether TINY chose well, unless P computes over 20% more."""
    assert analysis.choice_reading(found, computation).endswith(expected)


def values(levels: Mapping[str, float], half_widths: Mapping[str, float] | None = None) -> dict[str, list[float]]:
    """Accuracies per arm and seed. An arm differs from one without noise with its half-width of the interval."""
    noise = {arm: width / UNIT_HALF_WIDTH for arm, width in (half_widths or {}).items()}
    return {arm: [level + 0.2 * seed + noise.get(arm, 0) * UNIT_NOISE[seed]
                  for seed in (range(6) if arm == "N" else SEEDS)] for arm, level in levels.items()}


def test_contrasts_by_hand() -> None:
    """Every difference has the right arms, sign and seeds."""
    levels = {"TG": 1.0, "P": 2.0, "R": 4.0, "E": 8.0, "BW": 16.0, "N": 32.0}
    found = analysis.contrasts(values(levels))
    assert {name: (round(sum(per_seed) / len(per_seed), 9), len(per_seed)) for name, per_seed in found.items()} == {
        "TG - BW": (-15, 10), "P - E": (-6, 10), "P - R": (-2, 10), "R - E": (-4, 10), "TG - P": (-1, 10),
        "BW - E": (8, 10), "TG - N": (-31, 6), "P - N": (-30, 6)}


@pytest.mark.parametrize(("gain", "half_width", "expected"), [
    (0.21, 0.2, ABOVE), (0.19, 0.2, UNCLEAR), (0.09, 0.2, SMALL), (0.11, 0.2, UNCLEAR), (-0.19, 0.2, SMALL),
    (-0.21, 0.2, BELOW)])
def test_answers_use_the_95_interval_of_ten_seeds(gain: float, half_width: float, expected: str) -> None:
    """Every ruled contrast is judged on its own t interval with 9 degrees of freedom."""
    for name in analysis.RULED:
        first, second = name.split(" - ")
        levels = dict.fromkeys(LEVELS, 92.0) | {first: 92.0 + gain}
        assert analysis.decide(values(levels, {second: half_width}), 1.0)["answers"][name] == expected


def test_every_answer_is_read_from_its_own_contrast() -> None:
    """TG beats BW, but P is R and R is E: the choice of blocks and the even split bring nothing. Then R beats E."""
    levels = dict.fromkeys(LEVELS, 92.0) | {"TG": 93.0}
    found = analysis.decide(values(levels), 1.0)
    assert found["row"] == 1 and found["choice of blocks"].startswith("the score adds nothing")
    assert found["even split"] == "it is not shown to beat equal shares"
    found = analysis.decide(values(levels | {"R": 92.5}), 1.0)
    assert found["row"] == 1 and found["even split"].startswith("equal shares are not the best widths")


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def equal_shares(seed: int, accuracy: float = 0.9) -> dict[str, Any]:
    """A finished run of E. In these records every seed has the widths of seed 0."""
    run = widening.fixed(seed, accuracy)
    run["initial_test"] = {"loss": 2.4, "accuracy": 0.1}
    return run


def widened(seed: int, accuracy: float = 0.9) -> dict[str, Any]:
    """A finished run of BW."""
    run = widening.new("BW", seed, accuracy)
    run["initial_test"] = {"loss": 2.3, "accuracy": 0.1}
    return run


def early(repeat_fields: bool = True) -> dict[str, Any]:
    """TINY's early run of seed 0, with what the health check reads of it."""
    run = equal_shares(0)
    run["config"] |= {
        "followup_index": 537, "hidden_widths": None, "force_layers": "0,1", "growth_amounts": "1,1", "growth_every": 1,
        "last_growth_epoch": 20, "pair_records": True, "select_by": "score", "control_image_order": "2,40",
        "statistical_threshold": 0.0}
    if repeat_fields:
        run["growth"] = [{"epoch": epoch, "layer_index": epoch % 8, "neuron_steps": [{"step": 10, "epoch": epoch}],
                          "gap_eval": 0.0} for epoch in range(1, 21)]
    return run


def step(number: int, block: int, widths: list[int], target: list[int]) -> dict[str, Any]:
    """The record of a growth step (from 1) of a network with these widths, which are updated."""
    amounts = health.step_amounts(START, target, number, widths)
    spectra = [[round(0.02 / (rank + 1), 6) for rank in range(64)] for _block in range(8)]
    # The block that grows has larger singular values, but another one a larger update of its weights.
    spectra[block] = [round(0.05 / (rank + 1), 6) for rank in range(64)]
    neurons = [sum(value**2 for value in values[:amount]) for values, amount in zip(spectra, amounts)]
    updates = [1.0 if other == (block + 1) % 8 else 0.1 for other in range(8)]
    whole = [new + update for new, update in zip(neurons, updates)]
    first, amount = widths[block], amounts[block]
    widths[block] += amount
    return {
        "epoch": 3 + (number - 1) // 4, "layer_index": block, "forced": False, "rejected": False, "amplitude": 0.5,
        "identity_init": True, "added_neurons": amount, "requested_neurons": amount,
        "channel_range": [first, first + amount], "parameters": width_analysis.parameters(widths),
        "gap_eval": 1e-8, "gap_train": -1e-8, "line_search": [1.0, 0.9], "event": number - 1,
        "channels_installed": {"fan_out_new": 0.01, "gain_new": 1.0}, "first_order_improvements": list(whole),
        "new_neuron_improvements": list(neurons), "parameter_update_decreases": updates,
        "equal_cost": {"rule": "neurons-equal-cost", "amounts": amounts, "neurons": neurons, "score": whole,
                       "choices": {"neurons": block, "score": (block + 1) % 8}, "index": block,
                       "singular_values": spectra},
    }


def grown(seed: int, accuracy: float = 0.9) -> dict[str, Any]:
    """A run that TINY grows."""
    run, original = equal_shares(seed, accuracy), early()
    run["config"] = original["config"] | UNUSED | health.grown_options(seed, START, EQUAL)
    run["config"]["followup_index"] = 623 + seed
    widths = list(START)
    run["growth"] = [step(number, block, widths, EQUAL) for number, block in enumerate(CHOSEN, 1)]
    for epoch in run["epochs"]:
        epoch["optimizer_steps"] = [390 * (1 if epoch["epoch"] <= 20 else epoch["epoch"] - 20)]
        epoch["channels"] = [{"event": number, "fan_out_new": 0.02} for number, event in enumerate(run["growth"])
                             if event["epoch"] < epoch["epoch"]]
    run["final_ablation"]["events"] = [{"events": [number], "recalibrated_accuracy": accuracy - 0.01}
                                       for number in range(24)]
    del run["hidden_widths"]
    size = width_analysis.parameters(widths)
    return run | {"final_widths": widths, "final_parameters": size, "initial_test": {"loss": 2.3, "accuracy": 0.1},
                  "initial_parameters": width_analysis.parameters(START), "run": f"TG {seed}",
                  "started_from_growing": widened(seed)["started_from_growing"]}


def fixed_width(arm: str, seed: int, accuracy: float = 0.9) -> dict[str, Any]:
    """A run of P or R."""
    run, source = equal_shares(seed, accuracy), grown(seed)
    widths = source["final_widths"] if arm == "P" else EVEN
    size = width_analysis.parameters(widths)
    for epoch in run["epochs"]:
        epoch["parameters"] = size
    run["config"] |= UNUSED | {
        "followup_index": {"P": 633, "R": 643}[arm] + seed, "hidden_widths": health.as_text(widths)}
    run |= {"hidden_widths": list(widths), "initial_parameters": size, "final_parameters": size}
    if arm == "P":
        run["config"] |= {"widths_from_index": 623 + seed, "widths_source_dir": ["somewhere"]}
        run["widths_source"] = {"path": "x", "run": source["run"], "host": source["environment"]["host"],
                                "gromo_sha": source["environment"]["gromo_sha"],
                                "final_parameters": source["final_parameters"]}
    return run


BUILDERS: dict[str, Callable[[int, float], dict[str, Any]]] = {
    "TG": grown, "P": lambda seed, level: fixed_width("P", seed, level),
    "R": lambda seed, level: fixed_width("R", seed, level), "E": equal_shares, "BW": widened,
    "N": lambda seed, level: blocks.early("N", seed, level)}


def repeat(index: int) -> dict[str, Any]:
    """The first nine epochs of a finished run."""
    run = copy.deepcopy({653: early, 654: lambda: equal_shares(0), 655: lambda: widened(0)}[index]())
    run["config"] |= UNUSED | {"followup_index": index, "stop_after_epoch": 9}
    run["growth"] = [event for event in run["growth"] if event["epoch"] <= 9]
    if index == 653:
        run["growth"][-1]["neuron_steps"] = []
    for name in ("epochs", "data_order"):
        run[name] = run[name][:9]
    return run | {"status": "stopped", "stopped_after_epoch": 9}


def folders(path: Path, levels: Mapping[str, float], half_widths: Mapping[str, float] | None = None) -> list[str]:
    """The four folders that the analysis reads, with other runs that they hold."""
    accuracy = values(LEVELS | levels, half_widths)
    runs = {arm: [build(seed, accuracy[arm][seed] / 100) for seed in range(len(accuracy[arm]))]
            for arm, build in BUILDERS.items()}
    return [str(write(path / "runs", [*runs["TG"], *runs["P"], *runs["R"], *map(repeat, (653, 654, 655))])),
            str(write(path / "fixed", runs["E"])),
            str(write(path / "widening", [*runs["BW"], *(widening.new("ER", seed) for seed in SEEDS)])),
            str(write(path / "early", [*runs["N"], *(widening.known_b(seed) for seed in range(6))]))]


def test_analysis_from_the_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Records go to their arms, and the report holds the verdicts of the rules."""
    paths = folders(tmp_path, {}, {"TG": 0.1})
    assert analysis.main([*paths, "--output", str(tmp_path / "result.json")]) == 0
    printed, result = capsys.readouterr().out, json.loads((tmp_path / "result.json").read_text())
    assert printed.startswith("TG - BW: above 0 (+0.3000 [+0.2000, +0.4000], SD 0.1398)\nP - E: above 0 (+0.3500")
    assert "row 1: TINY's grown network beats BW; the widths are a reason\n" in printed
    # What is only reported stands without a verdict.
    assert printed.split("row 1")[0].count("\n") == 4 and "what growing costs: TG - P -0.1000" in printed
    primary = result["contrasts"]["final test accuracy, points"]
    assert {name: entry["estimate"]["n"] for name, entry in primary.items()} == {
        **dict.fromkeys(("TG - BW", "P - E", "P - R", "R - E", "TG - P", "BW - E"), 10), "TG - N": 6, "P - N": 6}
    assert result["widths"]["TG"][0] == grown(0)["final_widths"] and result["widths"]["R"][0] == EVEN
    assert result["million multiply-adds"]["E"][0] == pytest.approx(width_analysis.multiply_adds(EQUAL) / 1e6)
    assert result["computation of P over R"] == pytest.approx(
        width_analysis.multiply_adds(grown(0)["final_widths"]) / width_analysis.multiply_adds(EVEN))
    assert result["hidden parameters"]["N"][0] < result["hidden parameters"]["BW"][0]
    counts = [10 * CHOSEN.count(block) for block in range(8)]
    assert result["choices"]["steps per block"] == counts and result["choices"]["both agree"] == 0
    assert result["choices"]["steps per block by the whole score"] == counts[-1:] + counts[:-1]


def test_rules_read_the_final_accuracy(tmp_path: Path) -> None:
    """The accuracy with recalibrated BatchNorm, here far lower for TG, leads to no verdict."""
    paths = folders(tmp_path, {})
    for path in Path(paths[0]).glob("62[3-9].json"):
        run = json.loads(path.read_text())
        run["final_ablation"]["reference"]["recalibrated_accuracy"] = 0.5
        path.write_text(json.dumps(run))
    assert analysis.main([*paths, "--output", str(tmp_path / "result.json")]) == 0
    assert json.loads((tmp_path / "result.json").read_text())["row"] == 1


def test_what_is_refused(tmp_path: Path) -> None:
    """A missing, unfinished or second run stops the analysis, whichever folder it is in."""
    paths = folders(tmp_path, {})
    for folder, name, message in ((0, "625.json", "arm TG: seeds"), (0, "642.json", "arm P: seeds"),
                                  (0, "643.json", "arm R: seeds"), (1, "517.json", "missing: E of seeds"),
                                  (2, "609.json", "missing: BW of seeds"), (3, "598.json", "missing: N of seeds")):
        path = Path(paths[folder]) / name
        text = path.read_text()
        path.unlink()
        with pytest.raises(ValueError, match=message):
            analysis.main(paths)
        path.write_text(json.dumps(json.loads(text) | {"status": "killed"}))
        with pytest.raises(ValueError, match="status killed"):
            analysis.main(paths)
        path.write_text(text)
    (Path(paths[0]) / "again.json").write_text((Path(paths[0]) / "630.json").read_text())
    with pytest.raises(ValueError, match="a second run"):
        analysis.main(paths)


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


def problems_of(run: dict[str, Any], source: dict[str, Any] | None = None, log: str | None = "") -> list[str]:
    """What the health check says of a run, with the finished runs of seeds 0 and 1 and a TG run to compare with."""
    finished = {"E": {seed: equal_shares(seed) for seed in (0, 1)}, "BW": {seed: widened(seed) for seed in (0, 1)}}
    originals = {537: early(), 508: finished["E"][0], 609: finished["BW"][0]}
    seed = run["config"]["seed"]
    return health.run_problems(run, log, finished, originals, {("TG", seed): source or grown(seed)})


def test_the_plan_of_seed_0() -> None:
    """The start, the even split and the first amounts, written out in the plan and its evidence."""
    assert health.start_widths(widened(0)) == START
    assert health.even_split(START, EQUAL) == EVEN
    assert health.step_amounts(START, EQUAL, 1, START) == [40, 26, 13, 6, 40, 20, 10, 5]
    assert health.CHANNEL_PARAMETERS == (1154, 1730, 3458, 6914, 1154, 2306, 4610, 9218)


@pytest.mark.parametrize("run", [grown(0), grown(1), fixed_width("P", 1), fixed_width("R", 0),
                                 *map(repeat, (653, 654, 655))], ids=lambda run: str(run["config"]["followup_index"]))
def test_healthy_runs_pass(run: dict[str, Any]) -> None:
    """Every kind of run has a record without problems."""
    assert problems_of(run) == []


def swapped_choice(run: dict[str, Any]) -> None:
    """Step 5 grows the block that the whole score prefers, with a record that says so."""
    found = run["growth"][4]["equal_cost"]
    found["index"] = found["choices"]["score"]


def scaled(*names: str) -> Callable[[dict[str, Any]], None]:
    """A function that raises some scores of the block that grew at step 5 by 1%."""
    def apply(run: dict[str, Any]) -> None:
        event = run["growth"][4]
        for name in names:
            scores = event
            for key in name.split("/"):
                scores = scores[key]
            scores[event["layer_index"]] *= 1.01
    return apply


GROWN_FAULTS: list[tuple[Callable[[dict[str, Any]], None], str]] = [
    (change("status", "failed"), "status failed"), (change("config/stats_batches", 8), "option stats_batches"),
    (change("config/pair_records", True), "option pair_records"),
    (change("config/restart_dates", None), "option restart_dates"),
    (change("config/start_widths", "1,1,1,1,1,1,1,1"), "option start_widths"),
    (change("config/split_statistics", 32), "option split_statistics"),
    (change("growth/4/equal_cost/rule", "score"), "step 5: the choice of the block"),
    (change("growth/4/equal_cost/choices/score", 7), "step 5: the choice of the block"),
    (change("growth/4/identity_init", False), "step 5: it installed nothing"),
    (scaled("equal_cost/neurons", "new_neuron_improvements"), "step 5: scores that do not follow from the singular"),
    (scaled("first_order_improvements"), "step 5: scores that are not those of the installed"),
    (change("initial_test/loss", 2.30002), "another test loss before training"),
    (change("initial_parameters", 5), "parameters at the start"),
    (change("started_from_growing", []), "other copied tensors"),
    (change("growth/5/epoch", 5), "the dates of the growth steps"), (swapped_choice, "step 5: the choice of the block"),
    (change("growth/4/equal_cost/neurons/6", 9.0), "step 5: the choice of the block"),
    (change("growth/4/equal_cost/neurons/6", 1e-5), "step 5: scores that do not follow from the singular values"),
    (change("growth/4/new_neuron_improvements/1", 1e-5), "step 5: scores that are not those of the installed"),
    (change("growth/4/equal_cost/amounts/3", 1), "step 5: the numbers of channels"),
    (change("growth/4/added_neurons", 1), "step 5: the channels that it installed"),
    (change("growth/4/channel_range", [0, 9]), "step 5: the place of the new channels"),
    (change("growth/4/parameters", 9), "step 5: the parameters after it"),
    (change("growth/4/rejected", True), "step 5: it installed nothing"),
    (change("growth/4/forced", True), "step 5: it installed nothing"),
    (change("growth/4/gap_train", 2e-6), "step 5: an installed loss is not the searched one"),
    (change("growth/4/gap_eval", None), "step 5: an installed loss is not the searched one"),
    (change("growth/4/gap_eval", math.nan), "step 5: an installed loss is not the searched one"),
    (change("growth/4/line_search", [None]), "step 5: a value that is not finite"),
    (change("final_widths/3", 9), "the final widths"), (change("final_parameters", 9), "the final widths"),
    (change("epochs/9/lr", 1.0), "learning rates"), (change("epochs/9/train_loss", None), "not finite"),
    (change("data_order/9", "x"), "data order"), (change("epochs/9/optimizer_steps", [780]), "Adam's steps"),
    (change("epochs/20/optimizer_steps", [780]), "Adam's steps"),
    (change("epochs/3/channels/2/fan_out_new", 0.01), "did not train, events [2]"),
    (change("final_ablation/events", []), "left out an event"),
    (change("environment/host", "margpu020"), "ran on margpu020"),
]


@pytest.mark.parametrize(("fault", "found"), GROWN_FAULTS)
def test_faults_of_grown_runs(fault: Callable[[dict[str, Any]], None], found: str) -> None:
    """Every fault of a TG run is reported for what it is."""
    run = grown(0)
    fault(run)
    assert any(found in problem for problem in problems_of(run)), problems_of(run)


@pytest.mark.parametrize(("arm", "fault", "found"), [
    ("P", change("hidden_widths/0", 1), "widths"), ("P", change("widths_source/run", "TG 1"), "another run than"),
    ("P", change("config/widths_from_index", 624), "option widths_from_index"),
    ("P", change("config/hidden_widths", None), "the widths asked for"),
    ("R", change("hidden_widths", EQUAL), "widths"), ("R", change("config/adam_lr", 1.0), "option adam_lr"),
    ("R", change("config/growths_per_date", 4), "option growths_per_date"),
    ("R", change("config/split_statistics", 64), "option split_statistics"),
    ("P", change("config/split_statistics", 64), "option split_statistics"),
    ("R", change("epochs/9/lr", 1.0), "learning rates"), ("P", change("epochs/9/lr", 1.0), "learning rates"),
    ("R", change("final_parameters", 1), "parameters"), ("R", change("data_order/0", "x"), "data order"),
    ("R", change("growth", [{}]), "the network grew"), ("R", change("config/restart_dates", "1,20"), "option restart"),
    ("R", change("final_ablation/check/loss", 9.0), "the final ablation changed the network")])
def test_faults_of_fixed_width_runs(arm: str, fault: Callable[[dict[str, Any]], None], found: str) -> None:
    """Every fault of a P or R run is reported for what it is."""
    run = fixed_width(arm, 0)
    fault(run)
    assert any(found in problem for problem in problems_of(run)), problems_of(run)


def test_smaller_statistics_batches_after_a_memory_failure() -> None:
    """The plan's remedy passes: a TG run with statistics in batches of 64, and the P run with its widths."""
    source = grown(0)
    source["config"]["split_statistics"] = 64
    assert problems_of(source) == [] and problems_of(fixed_width("P", 0), source) == []


def test_a_run_needs_its_log() -> None:
    """A run without a log is not healthy, and neither is one whose log names an error."""
    assert problems_of(fixed_width("R", 0), log=None) == ["no log"]
    assert problems_of(fixed_width("R", 0), log="cusolver error") == ["cusolver"]


def test_p_needs_a_healthy_source() -> None:
    """P is not healthy if the TG run that gave its widths is not, or is missing."""
    source = grown(0)
    source["growth"][3]["gap_train"] = 1e-3
    assert "the TG run that gave the widths is not healthy" in problems_of(fixed_width("P", 0), source)
    run = fixed_width("P", 0)
    found = health.run_problems(run, "", {"E": {0: equal_shares(0)}, "BW": {0: widened(0)}}, {537: early()}, {})
    assert found == ["no finished TG run of the seed to compare with"]


@pytest.mark.parametrize(("index", "fault", "found"), [
    (653, change("epochs/8/train_loss", 0.1), "repeat: 1 differences, first /epochs[8]/train_loss"),
    (653, change("growth/7/neuron_steps", []), "repeat: 1 differences, first /growth[7]/neuron_steps"),
    (653, change("growth/8/gap_eval", 1e-9), "repeat: 1 differences, first /growth[8]/gap_eval"),
    (654, change("config/first_growth_epoch", 3), "option first_growth_epoch"),
    (654, change("data_order/3", "x"), "repeat: 1 differences, first /data_order[3]"),
    (654, change("initial_test/loss", 0.0), "repeat, the start"), (654, change("status", "done"), "status done"),
    (655, change("config/restart_dates", None), "option restart_dates"),
    (655, change("epochs", []), "0 epochs")])
def test_faults_of_repeats(index: int, fault: Callable[[dict[str, Any]], None], found: str) -> None:
    """A repeat that differs from the finished run anywhere is reported."""
    run = repeat(index)
    fault(run)
    assert any(found in problem for problem in problems_of(run)), problems_of(run)


def test_health_from_the_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The whole stage passes; a missing run, a bad log, another commit or another version does not. No result shows."""
    paths, logs = folders(tmp_path, {}), tmp_path / "logs"
    logs.mkdir()
    for index in range(623, 656):
        (logs / f"bn-followup-1_{index}.err").write_text("")
    procedure = write(tmp_path / "procedure", [early()])
    for folder in (tmp_path / "fixed", tmp_path / "widening", procedure):
        for path in folder.glob("*.json"):
            run = json.loads(path.read_text())
            run["environment"] |= {"torch": "2", "driver": "1", "cudnn": 1}
            path.write_text(json.dumps(run))
    # The finished runs of the repeats must be those that the folders hold.
    for index, path in ((654, tmp_path / "fixed/508.json"), (655, tmp_path / "widening/609.json")):
        original, run = json.loads(path.read_text()), repeat(index)
        run |= {"epochs": original["epochs"][:9]}
        (tmp_path / f"runs/{index}.json").write_text(json.dumps(run))
    options = [paths[0], str(logs), paths[1], paths[2], str(procedure), "--expect"]
    code = health.main([*options, "623-655"])
    printed = capsys.readouterr().out
    assert code == 0, printed
    assert printed.count("PASS") == 33 and "accuracy" not in printed and "loss" not in printed
    assert "final widths" not in printed
    assert health.main([*options, "623-655", "--show-widths"]) == 0
    assert capsys.readouterr().out.count("final widths") == 10
    assert health.main([*options, "623-656"]) == 1
    (logs / "bn-followup-1_630.err").write_text("cusolver error")
    assert health.main([*options, "623-655"]) == 1
    assert "630 TG seed 7 margpu030 FAIL" in capsys.readouterr().out
    (logs / "bn-followup-1_630.err").write_text("")
    (logs / "bn-followup-2_630.err").write_text("")
    assert health.main([*options, "623-655"]) == 1
    assert "2 logs, of which only one can be this run's" in capsys.readouterr().out
    (logs / "bn-followup-2_630.err").unlink()
    path = tmp_path / "runs/650.json"
    run = json.loads(path.read_text())
    for name, message in (("gromo_sha", "do not share one commit"), ("torch", "stop and decide")):
        path.write_text(json.dumps(run | {"environment": run["environment"] | {name: "other"}}))
        assert health.main([*options, "623-655"]) == 1
        assert message in capsys.readouterr().out
