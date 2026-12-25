"""Tests of ``branch_analysis.py`` on synthetic records with known effects. No model is built.

Usage::

    python -m pytest experiments/bn_growth/checks/test_branch_analysis.py

Every probe, mode, mark and arm of the synthetic records has a level of its own,
so that reading the wrong one changes a result. ``branch_compare.py`` reads the
harness's own records with the same functions, so that the layout assumed here
cannot drift from the real one.
"""

from __future__ import annotations

import json
import math
import random
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import branch_analysis as analysis  # noqa: E402


STEPS = 780
MARKS = (0, 1, 5, 7, 10, 15, 20, 30, 50, 780)
#: Install advantage of the pairs on the scoring images in train mode.
INSTALLED = {"single": 0.0016, "half": 0.0024}
#: Loss of each regrowth arm over W5, relative to ``none-K``; ``dw-K`` and ``full-R`` have options of their own.
LEVELS = {"none-K": 0.0, "none-R": 0.010, "dw-R": 0.007, "neurons-R": 0.015, "full-K": 0.002, "empty-R": 0.0}
#: Eval-mode install gain per probe, and the share of it that recalibration removes on the other probes.
GAINS = {"train_probe": 0.06, "scoring": 0.12, "test_probe": 0.03}
OTHER_SHARES = {"scoring": 0.3, "test_probe": 0.4}


def trained(losses: Sequence[float], marks: list[dict[str, Any]], accuracy: float = 0.5) -> dict[str, Any]:
    """An arm's record: ``losses[k - 1]`` is the minibatch loss of step ``k``."""
    return {"steps": {"loss": list(losses)}, "marks": marks,
            "epochs": [{"test_accuracy": 0.4}, {"test_accuracy": accuracy}]}


def record(seed: int, event: int, arms: dict[str, Any]) -> dict[str, Any]:
    """A finished run's record, as far as the analysis reads it."""
    return {"status": "branched", "branch": {"epoch_ends": [390, STEPS], "arms": arms},
            "config": {"seed": seed, "branch_event": event, "replicate_tag": None}}


def regrowth_marks(name: str, seed: int, shares: Mapping[str, float], last: int = STEPS) -> list[dict[str, Any]]:
    """Measurements of a regrowth arm. ``shares``: what recalibration removes of the gain of ``full`` and ``dw``."""
    action = name.split("-")[0]
    size = {"full": 1.0, "dw": 0.8, "empty": 0.5, "neurons": -0.2}.get(action, 0.0)
    generator = random.Random(f"{name} {seed}")
    marks = []
    for step in (mark for mark in MARKS if mark <= last):
        scale = size * (1 + 0.1 * generator.random()) / (1 + step)
        losses, recalibrated = {}, {}
        for probe, gain in GAINS.items():
            # Training lowers every loss, so that a loss of another step shows.
            losses[f"{probe}_eval"] = 1.5 - 0.0005 * step - scale * gain
            losses[f"{probe}_train"] = 1.4 - 0.0005 * step - 0.01 * scale * gain
            removed = shares.get(action, 0.5) if probe == "train_probe" else OTHER_SHARES[probe]
            # After step 0, recalibration removes nothing.
            recalibrated[f"{probe}_eval"] = 1.3 - scale * gain * (1 - removed if step == 0 else 1)
        mark: dict[str, Any] = {
            "step": step, "losses": losses,
            "update": {"share": {"none": 0.4, "dw": 1.1}.get(action, 0.9), "share_orthogonal": 0.3, "size": 2.0,
                       "cosine": 0.2, "cosine_trained": None if seed == 3 else 0.1},
        }
        if step in (0, 10, 50, STEPS):
            mark["recalibrated"] = recalibrated
        if name in ("none-K", "dw-K"):
            mark["residual_values"] = {str(value): 0.01 * value / (1 + step) for value in (0.25, 0.5, 1)}
        marks.append(mark)
    return marks


def regrowth_run(seed: int, event: int, lasting: float = 0.0, practised: tuple[float, float] = (0.0, 0.0),
                 noise: float = 0.0005, shares: Mapping[str, float] | None = None) -> dict[str, Any]:
    """A regrowth's record.

    ``lasting`` is the gap ``dw-K/none-K`` over W5, ``practised`` the gaps
    ``full-R/none-K`` over W4 and over W5, ``shares`` the share of the eval-mode
    gain that recalibration removes, for ``full`` and ``dw``.
    """
    generator = random.Random(f"{seed} {event}")
    shares = shares or {"full": 0.8, "dw": 0.7}
    offsets = {name: generator.gauss(0, noise) for name in ("dw-K", "full-R")}
    progress = {1: 0.001, 10: 0.0002}[event]

    def losses_of(name: str) -> list[float]:
        losses = []
        for step in range(1, STEPS + 1):
            level = LEVELS.get(name, 0.0) if step > 390 else 0.02
            if name == "dw-K":
                level = -0.05 if step <= 10 else -(lasting + offsets[name]) if step > 390 else 0.0
            elif name == "full-R":
                level = -(practised[1] if step > 390 else practised[0] if step > 150 else 0.0) - offsets[name]
            elif name == "none-K":
                level = 0.0
            losses.append(2.0 - progress * step + level)
        return losses

    accuracies = {"none-K": 0.60, "dw-K": 0.61, "full-R": 0.58}
    names = ("full-K", "dw-R", "dw-K", "neurons-R", "none-R", "none-K", "full-R")
    arms = {name: trained(losses_of(name), regrowth_marks(name, seed, shares), accuracies.get(name, 0.5))
            for name in names}
    for name in ("full-frozen", "none-frozen"):
        arms[name] = {"marks": regrowth_marks(name, seed, shares, last=50)}
    if event == 10:
        full = arms["full-R"]["steps"]["loss"]
        arms["empty-R"] = trained([loss - 0.004 for loss in full], regrowth_marks("empty-R", seed, shares))
        for name, layer in (("none-K", 4), ("dw-K", 5 if seed < 5 else 4), ("full-R", 4)):
            arms[name]["next_selection"] = {"layer_index": layer}
    return record(seed, event, arms)


def first_run(seed: int, damped: Mapping[str, float] | None = None, lasting: float = 0.0,
              half_rho: float = 1.0, slowing: Mapping[str, float] | None = None,
              noise: float = 0.0003) -> dict[str, Any]:
    """A first growth's record.

    The pairs' advantage is ``INSTALLED`` at step 0. After it, it is ``lasting``
    in every mode, plus ``damped`` (per other install) under KD32.
    """
    generator = random.Random(seed)
    damped, slowing = damped or {}, {"single": 0.1, "pair": 0.12, "half": 0.14} | dict(slowing or {})
    arms = {}
    for install in ("single", "pair", "half"):
        for mode in ("R", "K", "KD32"):
            moved = 3.0 * (slowing[install] if mode == "KD32" else 1.0)
            columns = [moved] if install == "single" else [0.6 * moved, 0.8 * moved]
            rho = {"pair": 0.1, "half": half_rho} if mode == "KD32" else {"pair": 0.9, "half": 0.2}
            marks = []
            for step in MARKS:
                advantage = INSTALLED.get(install, 0.0) if step == 0 else 0.0
                if step > 0 and install != "pair":
                    advantage = lasting + (damped.get(install, 0.0) if mode == "KD32" else 0.0)
                    # Steps outside Q2's marks, and the reset's jolt.
                    advantage += 0.5 if step in (1, 50, STEPS) else 0.007 if mode == "R" else 0.0
                loss = 1.3 + advantage + generator.gauss(0, noise)
                other = 0.0 if install == "pair" else 0.3 if mode == "KD32" else 0.1
                raw = {"single": 0.05, "pair": 0.06, "half": 0.04}[install] / (1 + step)
                marks.append({
                    "step": step, "moved": {"columns": columns, "rows": [9.0]},
                    "neurons": {} if install == "single" else {"rho_out": [0.0, rho[install], 5.0]},
                    "losses": {"scoring_train": loss, "scoring_eval": 1.3 + other, "train_probe_train": 1.3 + 2 * other,
                               "train_probe_eval": 1.4 - raw, "test_probe_eval": 1.5 - 2 * raw},
                    "recalibrated": {f"{probe}_eval": 1.2 - raw / 5 for probe in analysis.PROBES},
                })
            level = {"single": 2.0, "pair": 1.99, "half": 2.02}[install] + {"R": 0.03, "K": 0.0, "KD32": 0.01}[mode]
            arms[f"{install}-{mode}"] = trained([level - 0.001 * step for step in range(1, STEPS + 1)], marks)
    nothing = {"losses": {f"{probe}_{mode}": 1.5 for probe in analysis.PROBES for mode in ("eval", "train")},
               "recalibrated": {f"{probe}_eval": 1.2 for probe in analysis.PROBES}}
    for mode, level in (("R", 2.1), ("K", 2.06)):
        arms[f"none-{mode}"] = trained([level - 0.001 * step for step in range(1, STEPS + 1)],
                                       [{"step": step} | nothing for step in MARKS])
    arms["none-frozen"] = {"marks": [{"step": step} | nothing for step in MARKS if step <= 50]}
    arms["single-frozen"] = {"marks": arms["single-K"]["marks"][:-1]}
    return record(seed, 0, arms)


def stage(seeds: int = 20, by_event: Mapping[int, Mapping[str, Any]] | None = None,
          **regrowth: Any) -> dict[tuple[int, int], dict[str, Any]]:
    """Every run of a stage, with the same options for every seed (``by_event`` overrides ``regrowth``)."""
    runs = {(0, seed): first_run(seed) for seed in range(20)}
    for event in (1, 10):
        options = regrowth | dict((by_event or {}).get(event, {}))
        runs.update({(event, seed): regrowth_run(seed, event, **options) for seed in range(seeds)})
    return runs


def sample(mean: float, deviation: float, number: int = 20) -> list[float]:
    """Values with exactly this mean and sample standard deviation."""
    half = deviation * math.sqrt((number - 1) / number)
    return [mean + (half if index % 2 else -half) for index in range(number)]


@pytest.fixture(scope="module")
def null_result() -> dict[str, Any]:
    """The analysis of a stage in which nothing lasts."""
    return analysis.analyse(stage())


# --- constants and statistics ---------------------------------------------------


def test_the_constants_are_the_plan() -> None:
    assert (analysis.DELTA, analysis.Q2_MARGIN) == (0.0021, 0.0012)
    assert (analysis.RHO_GATE, analysis.DISPLACEMENT_GATE) == (0.5, 0.25)
    assert (analysis.ARTEFACT, analysis.NO_ARTEFACT) == (0.5, 0.2)
    assert (analysis.HALF_WIDTH_SHARE, analysis.PLANNED_SEEDS) == (0.6, 20)
    assert (analysis.BLINDED_SEEDS, analysis.REGROWTH_EVENTS) == ((0, 1, 2, 3, 4, 5), (1, 10))
    assert analysis.LATE_ACCURACY_SLOPE == 1.66e-4
    assert dict(analysis.STAGE.windows) == {
        "W1": (1, 10), "W2": (11, 50), "W3": (51, 150), "W4": (151, 390), "W5": (391, 780)}
    assert (analysis.STAGE.advantage_marks, analysis.STAGE.gate_mark) == ((5, 7, 10, 15, 20, 30), 30)


@pytest.mark.parametrize(("level", "degrees", "expected"), [
    (0.95, 19, 2.093024), (0.90, 19, 1.729133), (0.95, 39, 2.022691), (0.90, 5, 2.015048), (0.95, 1, 12.706205),
])
def test_t_quantiles_are_the_tables(level: float, degrees: int, expected: float) -> None:
    assert analysis.t_quantile(level, degrees) == pytest.approx(expected, abs=1e-5)


def test_t_p_value_is_the_known_one_with_one_and_two_degrees() -> None:
    assert analysis.t_p_value(1.0, 1) == pytest.approx(0.5)
    assert analysis.t_p_value(2.0, 2) == pytest.approx(1 - 2 / 6**0.5)
    assert analysis.t_p_value(0.0, 19) == pytest.approx(1.0)


def test_estimate_on_a_hand_computed_sample() -> None:
    result = analysis.estimate([1.0, 2.0, 3.0])
    wide, narrow = 4.302653 / 3**0.5, 2.919986 / 3**0.5
    assert (result.mean, result.n) == (2.0, 3)
    assert (result.low95, result.high95) == pytest.approx((2 - wide, 2 + wide), abs=1e-5)
    assert (result.low90, result.high90) == pytest.approx((2 - narrow, 2 + narrow), abs=1e-5)
    assert result.p == pytest.approx(0.0741799, abs=1e-6)


@pytest.mark.parametrize("values", [[1.0], [1.0, float("nan")]])
def test_estimate_refuses_one_seed_and_nan(values: list[float]) -> None:
    with pytest.raises(ValueError, match="values"):
        analysis.estimate(values)


def test_holm_on_a_known_family() -> None:
    adjusted = analysis.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_bootstrap_share() -> None:
    share, low, high = analysis.bootstrap_share([1.0, 1.2, 0.8, 1.0], [0.25, 0.3, 0.2, 0.25])
    assert (share, low, high) == pytest.approx((0.75, 0.75, 0.75))
    _share, low, high = analysis.bootstrap_share([1.0] * 10, [0.0] * 5 + [1.0] * 5)
    assert 0.1 < low < 0.3 and 0.7 < high < 0.9
    assert analysis.bootstrap_share([0.1, -0.1, 0.0], [0.0, 0.0, 0.0]) is None


# --- one run --------------------------------------------------------------------


def test_gap_sign_and_window_boundaries() -> None:
    run = regrowth_run(0, 1, lasting=0.01, noise=0.0)
    windows = analysis.STAGE.windows
    assert analysis.gap(run, "dw-K", "none-K", windows["W1"]) == pytest.approx(0.05)
    for name in ("W2", "W3", "W4"):
        assert analysis.gap(run, "dw-K", "none-K", windows[name]) == pytest.approx(0.0, abs=1e-12)
    assert analysis.gap(run, "dw-K", "none-K", windows["W5"]) == pytest.approx(0.01)
    steps = [step for first, last in windows.values() for step in range(first, last + 1)]
    assert steps == list(range(1, STEPS + 1))


def test_a_missing_step_or_mark_is_an_error() -> None:
    run = regrowth_run(0, 1)
    del run["branch"]["arms"]["dw-K"]["steps"]["loss"][-1]
    with pytest.raises(ValueError, match="no steps 391-780"):
        analysis.regrowth_readouts(run)
    with pytest.raises(ValueError, match="no mark at step 11"):
        analysis.mark_of(run, "dw-K", 11)


def test_regrowth_readouts() -> None:
    values = analysis.regrowth_readouts(regrowth_run(0, 10, practised=(-0.02, -0.004), noise=0.0))
    expected = {
        "cost fades": 0.004 - 0.5 * 0.02,
        "none-K progress per step": 0.0002,
        "none-R/none-K W5": -0.010, "dw-R/none-R W5": 0.003, "neurons-R/none-R W5": -0.005,
        "full-R/none-R W5": 0.006, "interaction W5": 0.006 - 0.003 + 0.005,
        "full-K/none-K W5": -0.002, "empty-R/full-R W5": 0.004,
        "retention at the end": 0.7, "none-K share at the end": 0.4,
        "none-K value of 1 dW at the start": 0.01, "none-K value of 1 dW at the end": 0.01 / 781,
        "dw-K-none-K test accuracy at the end, points": 1.0,
        "full-R-none-K test accuracy at the end, points": -2.0,
        "next block differs, dw-K and none-K": 1.0, "next block differs, full-R and none-K": 0.0,
        "next block differs, full-R and dw-K": 1.0,
    }
    assert {name: values[name] for name in expected} == pytest.approx(expected)


def test_install_gains_at_a_regrowth() -> None:
    values = analysis.regrowth_readouts(regrowth_run(0, 1, shares={"full": 0.8, "dw": 0.1}))
    for install, size, share in (("full", 1.0, 0.8), ("dw", 0.8, 0.1)):
        for probe, removed in ({"train_probe": share} | OTHER_SHARES).items():
            raw = values[f"{install} gain, {probe}, raw"]
            assert size * GAINS[probe] <= raw <= 1.1 * size * GAINS[probe]
            assert values[f"{install} gain, {probe}, recalibrated"] == pytest.approx((1 - removed) * raw)
    assert 0 < values["frozen gain at step 50, train_probe"] < values["frozen gain at step 0, train_probe"] < 0.07
    assert 0 < values["dw-K/none-K test probe at the end"] < 0.001


def test_first_readouts() -> None:
    values = analysis.first_readouts(first_run(0, damped={"single": 0.004, "half": 0.006}, lasting=0.001, noise=0.0))
    expected = {
        "single-K/none-K W2": 0.06, "single-R/none-R W2": 0.07, "pair-K/single-K W5": 0.01,
        "single-K/single-R W1": 0.03, "pair-KD32/single-KD32 W3": 0.01,
        "installed advantage over single": 0.0016, "installed advantage over half": 0.0024,
        "advantage over single, KD32 - K, scoring_train": 0.004, "advantage over half, KD32 - K, scoring_train": 0.006,
        "advantage over single, K, scoring_train": 0.001, "advantage over single, KD32, scoring_train": 0.005,
        "advantage over half, R, scoring_train": 0.008, "advantage over half, K - R, scoring_train": -0.007,
        "advantage over half, KD32 - K, scoring_eval": 0.2, "advantage over half, K, train_probe_train": 0.2,
        "rho_out, half - pair": 0.9,
        "column displacement KD32/K, single": 0.1, "column displacement KD32/K, half": 0.14,
        "single gain, train_probe, raw": 0.15, "single gain, train_probe, recalibrated": 0.01,
        "frozen gain at step 0, train_probe": 0.15, "frozen gain at step 1, train_probe": 0.125,
    }
    assert {name: values[name] for name in expected} == pytest.approx(expected)


def test_the_optional_arms_can_be_missing() -> None:
    run, first = regrowth_run(0, 10), first_run(0)
    arms = run["branch"]["arms"]
    for name in ("empty-R", "full-frozen", "none-frozen"):
        del arms[name]
    for name in analysis.SELECTION_ARMS:
        del arms[name]["next_selection"]
    del first["branch"]["arms"]["single-frozen"], first["branch"]["arms"]["none-frozen"]
    names = [*analysis.regrowth_readouts(run), *analysis.first_readouts(first)]
    assert not [name for name in names if "empty" in name or "frozen" in name or "next block" in name]


# --- Q1 ---------------------------------------------------------------------------


def interval(mean: float, half90: float, half95: float, p: float) -> analysis.Estimate:
    """An estimate with these half-widths."""
    return analysis.Estimate(mean, mean - half90, mean + half90, mean - half95, mean + half95, p, 20)


@pytest.mark.parametrize(("pooled", "adjusted", "verdict"), [
    (interval(0.0, 0.00209, 0.0026, 1.0), 1.0, "training does it"),
    (interval(0.0, 0.00211, 0.0026, 1.0), 1.0, "inconclusive"),
    (interval(0.0010, 0.0010, 0.0012, 0.10), 0.3, "training does it"),
    (interval(-0.0010, 0.0012, 0.0014, 0.15), 0.3, "inconclusive"),
    (interval(0.00211, 0.0010, 0.0012, 0.001), 0.003, "lasting gain"),
    (interval(-0.00211, 0.0010, 0.0012, 0.001), 0.003, "lasting cost"),
    (interval(0.00209, 0.0010, 0.0012, 0.001), 0.003, "inconclusive"),
    (interval(0.0030, 0.0024, 0.0029, 0.04), 0.08, "inconclusive"),
    (interval(0.0030, 0.0028, 0.0034, 0.08), 0.08, "inconclusive"),
])
def test_the_primary_verdict_at_its_margins(pooled: analysis.Estimate, adjusted: float, verdict: str) -> None:
    assert analysis.primary_verdict(pooled, [pooled, pooled], adjusted) == verdict


def question_1(primary: Sequence[float], before: Sequence[float], after: Sequence[float]) -> dict[str, Any]:
    """Q1 on given values per seed of the primary and of ``full-R/none-K`` over W4 and W5, equal at both events."""
    readouts = [{"dw-K/none-K W5": one, "full-R/none-K W4": two, "full-R/none-K W5": three,
                 "cost fades": -three + 0.5 * two, "none-K progress per step": 0.001}
                for one, two, three in zip(primary, before, after, strict=True)]
    return analysis.question_1({1: readouts, 10: readouts}, ("W4", "W5"))


def test_the_family_of_three_is_corrected() -> None:
    nothing = sample(0.0, 0.002)
    # Alone, t = 2.2 and p = 0.04.
    result = question_1(sample(0.0025, 0.0025 * 20**0.5 / 2.2), nothing, nothing)
    test = result["tests"]["dw-K/none-K W5"]
    assert 0.03 < test.p < 0.05 and result["adjusted_p"]["dw-K/none-K W5"] == pytest.approx(3 * test.p)
    assert result["verdict"] == "inconclusive"
    assert question_1(sample(0.0025, 0.002), nothing, nothing)["verdict"] == "lasting gain"


@pytest.mark.parametrize(("before", "after", "practised", "fading"), [
    (-0.03, -0.005, "cost", "fades"),
    (-0.03, -0.029, "cost", "does not clearly fade"),
    (-0.03, -0.016, "cost", "does not clearly fade"),
    (0.01, 0.01, "gain", "no clear cost over W4"),
    (0.0, 0.004, "gain", "no clear cost over W4"),
    (0.0, 0.0, "no clear difference", "no clear cost over W4"),
])
def test_the_event_as_practised(before: float, after: float, practised: str, fading: str) -> None:
    result = question_1(sample(0.0, 0.001), sample(before, 0.0005), sample(after, 0.0005))
    assert (result["practised"], result["fading"]) == (practised, fading)


def test_training_does_it(null_result: dict[str, Any]) -> None:
    assert null_result["Q1"]["verdict"] == "training does it"
    assert null_result["seeds"] == {0: 20, 1: 20, 10: 20}


@pytest.mark.parametrize(("lasting", "verdict"), [(0.004, "lasting gain"), (-0.004, "lasting cost")])
def test_a_lasting_effect(lasting: float, verdict: str) -> None:
    result = analysis.analyse(stage(lasting=lasting))["Q1"]
    assert result["verdict"] == verdict
    # The plain arm gains 0.001 per step at event 1 and 0.0002 at event 10.
    for event, progress in ((1, 0.001), (10, 0.0002)):
        lead = result["time_leads"][event]["dw-K/none-K"]
        assert lead["steps"] == pytest.approx(lasting / progress, rel=0.1)
        assert lead["bound"] == pytest.approx(lead["steps"] * 1.66e-4)
        assert result["time_leads"][event]["none-R/none-K"]["steps"] == pytest.approx(-0.010 / progress)
    assert "empty-R/full-R" in result["time_leads"][10] and "empty-R/full-R" not in result["time_leads"][1]


def test_events_that_disagree() -> None:
    result = analysis.analyse(stage(by_event={1: {"lasting": 0.006}, 10: {"lasting": 0.0}}))["Q1"]
    assert result["verdict"] == "event-dependent"
    assert result["tests"]["dw-K/none-K W5"].mean == pytest.approx(0.003, abs=0.0005)


# --- Q2 ---------------------------------------------------------------------------


@pytest.mark.parametrize(("options", "gate", "verdict"), [
    ({"damped": {"single": 0.003, "half": 0.003}}, True, "supported"),
    ({}, True, "rejected"),
    ({"lasting": 0.002}, True, "no effect of the step size, and the advantage lasts"),
    ({"damped": {"single": 0.003}}, True, "inconclusive"),
    ({"damped": {"half": 0.003}}, True, "inconclusive"),
    ({"damped": {"single": -0.003, "half": -0.003}}, True, "inconclusive"),
    ({"damped": {"single": 0.0007, "half": 0.0007}}, True, "supported, but below the margin"),
    ({"damped": {"single": 0.0014, "half": 0.0014}}, True, "supported"),
    ({"damped": {"single": 0.003, "half": 0.003}, "half_rho": 0.55}, False, "inconclusive"),
    ({"damped": {"single": 0.003, "half": 0.003}, "half_rho": 0.65}, True, "supported"),
    ({"damped": {"single": 0.003, "half": 0.003}, "slowing": {"pair": 0.27}}, False, "inconclusive"),
    ({"damped": {"single": 0.003, "half": 0.003}, "slowing": {"pair": 0.24}}, True, "supported"),
    ({"slowing": {"half": 0.27}}, False, "inconclusive"),
    ({"noise": 0.01}, True, "inconclusive"),
])
def test_question_2(options: dict[str, Any], gate: bool, verdict: str) -> None:
    result = analysis.question_2([analysis.first_readouts(first_run(seed, **options)) for seed in range(20)])
    assert (result["gate"], result["verdict"]) == (gate, verdict)


def question_2(single: Sequence[float], half: Sequence[float], under_damping: Sequence[float] = (0.0, 0.0),
               mean_installed: Mapping[str, float] = INSTALLED) -> dict[str, Any]:
    """Q2 on given differences KD32 - K per seed, with the gate passed.

    ``under_damping`` is the share of the install advantage left under KD32, over single and over half.
    """
    readouts = []
    for index, values in enumerate(zip(single, half, strict=True)):
        readout = {"rho_out, half - pair": 1.0}
        readout |= {f"column displacement KD32/K, {install}": 0.1 for install in ("single", "pair", "half")}
        for name, value, share in zip(("single", "half"), values, under_damping, strict=True):
            installed = mean_installed[name] + 0.0001 * (index % 5 - 2)
            readout |= {
                f"installed advantage over {name}": installed,
                f"advantage over {name}, KD32 - K, scoring_train": value,
                f"advantage over {name}, KD32, scoring_train": share * installed,
                f"advantage over {name}, K, scoring_train": 0.25 * installed + 0.003,
            }
        readouts.append(readout)
    return analysis.question_2(readouts)


def test_question_2_corrects_for_its_two_tests_and_uses_90_percent_intervals() -> None:
    # Alone, each has t = 2.2 and p = 0.04.
    close = sample(0.0025, 0.0025 * 20**0.5 / 2.2)
    result = question_2(close, close)
    assert result["tests"]["single"].p < 0.05 < result["adjusted_p"]["single"] and result["verdict"] == "inconclusive"
    # 90% half-width 0.00115 and 95% half-width 0.00139.
    assert question_2(*[sample(0.0, 0.00115 * 20**0.5 / 1.729133)] * 2)["verdict"] == "rejected"
    assert question_2(*[sample(0.0, 0.00125 * 20**0.5 / 1.729133)] * 2)["verdict"] == "inconclusive"
    assert question_2(sample(0.0, 0.001), sample(0.0, 0.005))["verdict"] == "inconclusive"


def test_question_2_tells_a_lost_advantage_from_a_kept_one() -> None:
    same = sample(0.0, 0.001)
    assert question_2(same, same, under_damping=(0.45, 0.45))["verdict"] == "rejected"
    kept = question_2(same, same, under_damping=(0.55, 0.55))
    assert kept["verdict"] == "no effect of the step size, and the advantage lasts"
    assert kept["kept_under_KD32"] == pytest.approx({"single": 0.55, "half": 0.55})
    assert kept["regressions"]["half, K"] == pytest.approx({"slope": 0.25, "intercept": 0.003})
    assert kept["regressions"]["single, KD32"] == pytest.approx({"slope": 0.55, "intercept": 0.0}, abs=1e-9)
    for split in ((0.8, 0.1), (0.1, 0.8), (0.55, 0.45)):
        assert question_2(same, same, under_damping=split)["verdict"] == "inconclusive"


def test_question_2_without_an_install_advantage_over_single_neurons() -> None:
    same, behind = sample(0.0, 0.001), {"single": -0.0002, "half": 0.0024}
    # Under KD32 the pairs are behind both, or just behind one, then ahead of single neurons only, then ahead of both.
    for shares, verdict in (((3.0, -0.4), "rejected"), ((0.25, 0.0), "rejected"), ((-10.0, 0.0), "inconclusive"),
                            ((-10.0, 0.8), "no effect of the step size, and the advantage lasts")):
        assert question_2(same, same, under_damping=shares, mean_installed=behind)["verdict"] == verdict


# --- Q3 and placement -----------------------------------------------------------------


@pytest.mark.parametrize(("shares", "full", "dw"), [
    ({"full": 0.8, "dw": 0.05}, "artefact", "not an artefact"),
    ({"full": 0.35, "dw": 0.8}, "partial", "artefact"),
    ({"full": 0.15, "dw": 0.25}, "not an artefact", "partial"),
    ({"full": 0.45, "dw": 0.55}, "partial", "artefact"),
])
def test_question_3(shares: dict[str, float], full: str, dw: str) -> None:
    result = analysis.analyse(stage(shares=shares))["Q3"]
    assert {name: value["verdict"] for name, value in result.items()} == {
        "event 1, full": full, "event 1, dw": dw, "event 10, full": full, "event 10, dw": dw}
    assert result["event 1, full"]["shares"]["train_probe"][0] == pytest.approx(shares["full"])
    assert result["event 1, full"]["shares"]["scoring"][0] == pytest.approx(OTHER_SHARES["scoring"])


def test_the_share_of_seeds_whose_next_block_differs(null_result: dict[str, Any]) -> None:
    readouts = null_result["readouts"]
    assert readouts[10]["next block differs, dw-K and none-K"].mean == pytest.approx(0.25)
    assert "next block differs, dw-K and none-K" not in readouts[1]
    assert readouts[1]["none-K cosine_trained at the end"].n == 19


# --- the stage ------------------------------------------------------------------------


def write(folder: Path, runs: Mapping[tuple[int, int], dict[str, Any]]) -> None:
    """Write the runs as the harness names them."""
    for (event, seed), run in runs.items():
        tag = run["config"]["replicate_tag"]
        suffix = "" if tag is None else f"_rep{tag}"
        (folder / f"seed{seed}_br{event}{suffix}.json").write_text(json.dumps(run))


def test_the_blinded_rule_shows_no_mean_and_no_sign(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    printed = []
    for sign in (1, -1):
        folder = tmp_path / str(sign)
        folder.mkdir()
        write(folder, stage(6, lasting=sign * 0.01, noise=0.0))
        assert analysis.main(["variance", str(folder)]) == 0
        printed.append(capsys.readouterr().out)
    assert printed[0] == printed[1] and "extend" in printed[0]
    assert set(analysis.variance_rule(stage(6))) == {"second_moment", "projected_half_width", "limit", "extend"}


def test_the_blinded_rule_decides_on_the_half_width() -> None:
    assert not analysis.variance_rule(stage(6, noise=0.0005))["extend"]
    assert analysis.variance_rule(stage(6, noise=0.01))["extend"]
    rule = analysis.variance_rule(stage(8, lasting=0.002, noise=0.0))
    assert rule["second_moment"] == pytest.approx(4e-6)
    assert rule["projected_half_width"] == pytest.approx(1.729133 * (4e-6 / 20) ** 0.5, rel=1e-5)
    assert rule["limit"] == pytest.approx(0.6 * 0.0021)
    runs = stage(8, lasting=0.002, noise=0.0)
    for seed, lasting in ((5, 0.008), (6, 1.0)):
        runs.update({(event, seed): regrowth_run(seed, event, lasting=lasting, noise=0.0) for event in (1, 10)})
    assert analysis.variance_rule(runs)["second_moment"] == pytest.approx((5 * 0.002**2 + 0.008**2) / 6)
    with pytest.raises(ValueError, match="missing"):
        analysis.variance_rule(stage(5))


def test_the_blinded_rule_applies_while_other_runs_are_unfinished(tmp_path: Path) -> None:
    runs = stage(8)
    runs[1, 7]["status"], runs[10, 6]["status"] = "running", "failed"
    write(tmp_path, runs)
    assert analysis.main(["variance", str(tmp_path)]) == 0
    with pytest.raises(ValueError, match="status"):
        analysis.main(["analyse", str(tmp_path)])
    runs[1, 5]["status"] = "running"
    write(tmp_path, runs)
    with pytest.raises(ValueError, match="missing"):
        analysis.main(["variance", str(tmp_path)])


def test_the_extended_stage_uses_every_seed() -> None:
    result = analysis.analyse(stage(40))
    assert result["seeds"] == {0: 20, 1: 40, 10: 40}
    assert result["Q1"]["tests"]["dw-K/none-K W5"].n == 40


@pytest.mark.parametrize("event", [1, 10])
def test_an_unfit_event_leaves_its_seed_out_of_both_regrowths(event: int) -> None:
    runs = stage(40)
    runs[event, 27] = {"status": "unfit", "config": runs[event, 27]["config"], "branch": {"arms": {}}}
    # The seed's other event must not count either.
    runs[11 - event, 27] = regrowth_run(27, 11 - event, lasting=5.0)
    result = analysis.analyse(runs)
    assert result["seeds"] == {0: 20, 1: 39, 10: 39}
    assert result["left_out"] == {0: [], 1: [27], 10: [27]}
    assert result["Q1"]["verdict"] == "training does it" and result["Q1"]["tests"]["dw-K/none-K W5"].n == 39
    assert "[27]" in analysis.text_of(result)


def test_an_unfit_event_is_refused_in_the_seeds_of_stage_pb(tmp_path: Path) -> None:
    runs = stage(40)
    runs[1, 3] = runs[1, 3] | {"status": "unfit"}
    with pytest.raises(ValueError, match="seed 3 is unfit"):
        analysis.analyse(runs)
    with pytest.raises(ValueError, match="missing"):
        analysis.variance_rule(runs)
    runs = stage(40)
    runs[1, 27] = runs[1, 27] | {"status": "failed"}
    write(tmp_path, runs)
    with pytest.raises(ValueError, match="status failed"):
        analysis.main(["analyse", str(tmp_path)])


def test_missing_seeds_are_refused() -> None:
    runs = stage()
    del runs[1, 7]
    with pytest.raises(ValueError, match="event 1"):
        analysis.analyse(runs)
    uneven = stage() | {key: run for key, run in stage(40).items() if key[0] == 1}
    with pytest.raises(ValueError, match="different seeds"):
        analysis.analyse(uneven)


def test_main_leaves_replicates_out_and_writes_strict_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "runs"
    folder.mkdir()
    write(folder, stage())
    replicate = regrowth_run(1, 1, lasting=99.0)
    replicate["config"]["replicate_tag"] = 1
    write(folder, {(1, 1): replicate})
    output = tmp_path / "analysis.json"
    assert analysis.main(["analyse", str(folder), "--output", str(output)]) == 0
    printed = capsys.readouterr().out
    assert "Q1: training does it" in printed and "Q2: rejected" in printed and "event 1, full: artefact" in printed
    assert json.loads(output.read_text())["Q1"]["tests"]["dw-K/none-K W5"]["n"] == 20
