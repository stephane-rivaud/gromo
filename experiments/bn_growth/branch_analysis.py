"""Analysis of the branching runs (follow-up indices 375-497), fixed before any of them ran.

Usage::

    python branch_analysis.py variance FOLDER_OF_RUNS
    python branch_analysis.py analyse FOLDER_OF_RUNS [--output FILE.json]

``variance`` is the blinded sample-size rule. It reads the first six seeds of
events 1 and 10 and prints the second moment of the primary contrast and the
decision, never a mean or a sign. Not running it means a fixed n = 20.

``analyse`` applies every rule below once, after ``branch_health.py`` passed on
every record. Nothing here may change after the first readout is opened.

A run of seeds 20-39 whose event grew no block of the kind under study ends as
``unfit``, before any arm is trained. Its seed is then left out of both events 1
and 10 (or of event 0), and named. In seeds 0-19 no such run is accepted: the
events of stage PB's runs are all of the planned kind.

The unit is the seed, and contrasts are paired by seed. The *gap* ``X/Y`` over a
window is the mean over its steps of (loss of Y - loss of X), in nats, on the
minibatches that both arms train on: positive means that X is lower. The loss of
step ``k`` is the one that the ``k``-th optimizer step starts from.

Q1 (does training do a regrowth's update ``dW`` anyway?)
    Primary: ``dw-K/none-K`` over W5, averaged over events 1 and 10, against a
    margin ``DELTA``. *Training does it*: the 90% interval lies inside the margin.
    *Lasting gain* or *lasting cost*: the point is at least the margin away from
    0, the 95% interval excludes 0, and so does Holm's test over the family of
    three. *Event-dependent*: the two events' points lie in different regions of
    the margin. Otherwise *inconclusive*.
    Secondary, in the same family: ``full-R/none-K`` over W5, and whether its cost
    fades: cost over W5 minus half the cost over W4, below 0. That only means
    something if there is a clear cost over W4 (its 95% interval lies above 0).
Q2 (do pairs keep their advantage when the new columns take small steps?)
    Event 0. For c = single and half, the advantage ``L_c - L_pair`` on the
    scoring images in train mode, averaged over six marks, under KD32 minus under
    K. Gate: at step 30 the half control's ``rho_out`` still exceeds the pairs' by
    0.5, and the columns moved at most a quarter as far as under K (medians over
    seeds). *Supported*: the gate passes and both differences are above 0 by
    Holm's test; *supported, but below the margin* if both 90% intervals also lie
    within ``Q2_MARGIN``. If only the latter holds, small steps change nothing.
    That is *rejected* (the structure survives but the advantage still goes) if
    the pairs have lost more than half of their mean install advantage under KD32
    over both controls, and *no effect of the step size, and the advantage lasts*
    if over neither. Otherwise, a split between the controls included,
    *inconclusive*. Where the pairs had no install advantage on average, they
    have lost it if they are behind under KD32.
Q3 (is the eval-mode gain of an install a BatchNorm artefact?)
    At step 0 of events 1 and 10, ``1 - gain after recalibration / raw gain`` in
    eval mode on the train probe, a ratio of means with a bootstrap over seeds.
    *Artefact*: the interval lies above 0.5; *not an artefact*: below 0.2;
    otherwise *partial*.

Everything else that is printed is descriptive.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

Run = Mapping[str, Any]

REGROWTH_EVENTS = (1, 10)
#: Q1's margin in nats: about a quarter of stage PB's mean train-mode install drops (0.0098 at event 1, 0.0070 at 10).
DELTA = 0.0021
#: Q2's margin in nats: half of the pairs' install advantage over the half control (0.0024 in stage PB). It is most of
#: their advantage over single neurons (0.0014), so equivalence says less there.
Q2_MARGIN = 0.0012
RHO_GATE, DISPLACEMENT_GATE = 0.5, 0.25
ARTEFACT, NO_ARTEFACT = 0.5, 0.2
#: Test accuracy, in points, that the runs of stage PB gain per step late in training.
LATE_ACCURACY_SLOPE = 1.66e-4
BLINDED_SEEDS = tuple(range(6))
PLANNED_SEEDS = 20
#: The blinded rule extends the stage if the projected 90% half-width exceeds this share of ``DELTA``.
HALF_WIDTH_SHARE = 0.6
BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED = 10_000, 0
PROBES = ("train_probe", "scoring", "test_probe")
#: Arms compared at regrowths: what lasts of ``dW``, the event as practised, and its parts.
REGROWTH_GAPS = (
    ("dw-K", "none-K"), ("full-R", "none-K"), ("full-K", "none-K"), ("none-R", "none-K"), ("dw-R", "none-R"),
    ("neurons-R", "none-R"), ("full-R", "none-R"), ("neurons-own-K", "none-K"), ("empty-R", "full-R"),
)
FIRST_GAPS = (("single-K", "none-K"), ("single-R", "none-R"), ("pair-K", "single-K"), ("pair-KD32", "single-KD32"),
              ("single-K", "single-R"), ("pair-K", "pair-R"), ("half-K", "half-R"))
SELECTION_ARMS = ("none-K", "dw-K", "full-R")


class Schedule(NamedTuple):
    """Steps at which a run is read. The default is the stage's; the CPU checks use a shorter one."""

    #: First and last step of each window, both included.
    windows: Mapping[str, tuple[int, int]] = {
        "W1": (1, 10), "W2": (11, 50), "W3": (51, 150), "W4": (151, 390), "W5": (391, 780),
    }
    advantage_marks: tuple[int, ...] = (5, 7, 10, 15, 20, 30)
    gate_mark: int = 30


STAGE = Schedule()


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def incomplete_beta(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function ``I_x(a, b)``, by its continued fraction (Lentz's method)."""
    if x <= 0 or x >= 1:
        return float(x >= 1)
    if x > (a + 1) / (a + b + 2):
        return 1 - incomplete_beta(b, a, 1 - x)
    tiny = 1e-300
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)) / a
    numerator, denominator = 1.0, 1 - (a + b) * x / (a + 1)
    denominator = 1 / (denominator if abs(denominator) > tiny else tiny)
    fraction = denominator
    for m in range(1, 1000):
        even = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        odd = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        for term in (even, odd):
            denominator = 1 + term * denominator
            denominator = 1 / (denominator if abs(denominator) > tiny else tiny)
            numerator = 1 + term / numerator
            numerator = numerator if abs(numerator) > tiny else tiny
            fraction *= numerator * denominator
        if abs(numerator * denominator - 1) < 1e-15:
            break
    return front * fraction


def t_p_value(statistic: float, degrees: int) -> float:
    """Two-sided p-value of a t statistic."""
    return incomplete_beta(degrees / 2, 0.5, degrees / (degrees + statistic**2))


def t_quantile(level: float, degrees: int) -> float:
    """Half-width, in standard errors, of a two-sided interval of this level (0.95 with 19 degrees: 2.093)."""
    low, high = 0.0, 1e4
    for _ in range(200):
        middle = (low + high) / 2
        low, high = (middle, high) if t_p_value(middle, degrees) > 1 - level else (low, middle)
    return (low + high) / 2


class Estimate(NamedTuple):
    """A mean over seeds with its 90% and 95% intervals, and the two-sided p-value of 0."""

    mean: float
    low90: float
    high90: float
    low95: float
    high95: float
    p: float
    n: int

    def inside(self, margin: float) -> bool:
        """Whether the 90% interval lies inside ``+-margin``."""
        return -margin < self.low90 and self.high90 < margin


def estimate(values: Sequence[float]) -> Estimate:
    """Paired t estimate of a mean over seeds.

    Raises
    ------
    ValueError
        with fewer than two seeds, or a value that is not finite
    """
    if len(values) < 2 or not all(math.isfinite(value) for value in values):
        raise ValueError(f"{len(values)} values, or one that is not finite")
    mean, error = statistics.fmean(values), statistics.stdev(values) / math.sqrt(len(values))
    half90, half95 = (t_quantile(level, len(values) - 1) * error for level in (0.90, 0.95))
    p = t_p_value(mean / error, len(values) - 1) if error > 0 else float(mean == 0)
    return Estimate(mean, mean - half90, mean + half90, mean - half95, mean + half95, p, len(values))


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm's adjusted p-values."""
    adjusted, largest = {}, 0.0
    for rank, name in enumerate(sorted(p_values, key=p_values.__getitem__)):
        largest = max(largest, min(1.0, (len(p_values) - rank) * p_values[name]))
        adjusted[name] = largest
    return adjusted


def bootstrap_share(raw: Sequence[float], kept: Sequence[float]) -> tuple[float, float, float] | None:
    """``1 - mean(kept) / mean(raw)`` with its 95% percentile interval over seeds, None if ``raw`` has no clear gain."""
    generator, shares, number = random.Random(BOOTSTRAP_SEED), [], len(raw)
    for _ in range(BOOTSTRAP_SAMPLES):
        chosen = [generator.randrange(number) for _ in range(number)]
        gain = sum(raw[index] for index in chosen)
        if gain <= 0:
            return None
        shares.append(1 - sum(kept[index] for index in chosen) / gain)
    shares.sort()
    tail = int(0.025 * BOOTSTRAP_SAMPLES)
    return 1 - sum(kept) / sum(raw), shares[tail], shares[-tail - 1]


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------


def mark_of(run: Run, arm: str, step: int) -> Mapping[str, Any]:
    """An arm's measurements after ``step`` optimizer steps.

    Raises
    ------
    ValueError
        if the arm was not measured there
    """
    for mark in run["branch"]["arms"][arm]["marks"]:
        if mark["step"] == step:
            return mark
    raise ValueError(f"{arm} has no mark at step {step}")


def window_loss(run: Run, arm: str, window: tuple[int, int]) -> float:
    """Mean minibatch loss of an arm over the steps of a window.

    Raises
    ------
    ValueError
        if the arm has fewer steps
    """
    first, last = window
    losses = run["branch"]["arms"][arm]["steps"]["loss"][first - 1 : last]
    if len(losses) != last - first + 1:
        raise ValueError(f"{arm} has no steps {first}-{last}")
    return statistics.fmean(losses)


def gap(run: Run, lower: str, upper: str, window: tuple[int, int]) -> float:
    """The gap ``lower/upper`` over a window: positive if ``lower`` has the lower loss."""
    return window_loss(run, upper, window) - window_loss(run, lower, window)


def gaps(run: Run, pairs: Sequence[tuple[str, str]], schedule: Schedule) -> dict[str, float]:
    """Every gap of the pairs whose arms both ran, over every window."""
    arms = run["branch"]["arms"]
    return {f"{lower}/{upper} {name}": gap(run, lower, upper, window)
            for lower, upper in pairs if lower in arms and upper in arms
            for name, window in schedule.windows.items()}


def mean_advantage(run: Run, other: str, mode: str, schedule: Schedule, kind: str = "scoring_train") -> float:
    """Loss of ``other`` minus the pairs', on a probe, averaged over the marks of Q2."""
    return statistics.fmean(
        mark_of(run, f"{other}-{mode}", step)["losses"][kind] - mark_of(run, f"pair-{mode}", step)["losses"][kind]
        for step in schedule.advantage_marks
    )


def displacement(run: Run, arm: str, step: int) -> float:
    """Distance of an arm's new output columns from their installed values."""
    return math.hypot(*mark_of(run, arm, step)["moved"]["columns"])


def first_readouts(run: Run, schedule: Schedule = STAGE) -> dict[str, float]:
    """The numbers read from a run at a first growth."""
    values = gaps(run, FIRST_GAPS, schedule)
    for other in ("single", "half"):
        for kind in ("scoring_train", "scoring_eval", "train_probe_train"):
            damped, plain, reset = (mean_advantage(run, other, mode, schedule, kind) for mode in ("KD32", "K", "R"))
            values[f"advantage over {other}, KD32 - K, {kind}"] = damped - plain
            values[f"advantage over {other}, K - R, {kind}"] = plain - reset
            values[f"advantage over {other}, R, {kind}"] = reset
            values[f"advantage over {other}, K, {kind}"] = plain
            values[f"advantage over {other}, KD32, {kind}"] = damped
        values[f"installed advantage over {other}"] = (
            mark_of(run, f"{other}-K", 0)["losses"]["scoring_train"]
            - mark_of(run, "pair-K", 0)["losses"]["scoring_train"]
        )
    step = schedule.gate_mark
    half, pair = (statistics.median(mark_of(run, f"{install}-KD32", step)["neurons"]["rho_out"])
                  for install in ("half", "pair"))
    values["rho_out, half - pair"] = half - pair
    for install in ("single", "pair", "half"):
        values[f"column displacement KD32/K, {install}"] = (
            displacement(run, f"{install}-KD32", step) / displacement(run, f"{install}-K", step)
        )
    return values | install_gains(run, "none-K", {"single": "single-K"}) | frozen_gains(run, "single-frozen")


def install_gains(run: Run, without: str, installs: Mapping[str, str]) -> dict[str, float]:
    """Eval-mode gain of each install over the arm without it at step 0, raw and with recalibrated statistics."""
    values, before = {}, mark_of(run, without, 0)
    for name, arm in installs.items():
        after = mark_of(run, arm, 0)
        for probe in PROBES:
            loss = f"{probe}_eval"
            values[f"{name} gain, {probe}, raw"] = before["losses"][loss] - after["losses"][loss]
            values[f"{name} gain, {probe}, recalibrated"] = before["recalibrated"][loss] - after["recalibrated"][loss]
    return values


def frozen_gains(run: Run, installed: str) -> dict[str, float]:
    """Eval-mode gain of an install at every mark of the frozen arms, where only BatchNorm statistics move."""
    arms = run["branch"]["arms"]
    if installed not in arms or "none-frozen" not in arms:
        return {}
    return {
        f"frozen gain at step {after['step']}, train_probe":
            before["losses"]["train_probe_eval"] - after["losses"]["train_probe_eval"]
        for before, after in zip(arms["none-frozen"]["marks"], arms[installed]["marks"], strict=True)
    }


def regrowth_readouts(run: Run, schedule: Schedule = STAGE) -> dict[str, float]:
    """The numbers read from a run at a regrowth. The optional arms' are there if the arms ran."""
    values, windows = gaps(run, REGROWTH_GAPS, schedule), schedule.windows
    names = list(windows)
    for name in names:
        values[f"interaction {name}"] = (values[f"full-R/none-R {name}"] - values[f"dw-R/none-R {name}"]
                                         - values[f"neurons-R/none-R {name}"])
        values[f"none-K loss {name}"] = window_loss(run, "none-K", windows[name])
    last, before = names[-1], names[-2]
    values["cost fades"] = -values[f"full-R/none-K {last}"] + 0.5 * values[f"full-R/none-K {before}"]
    # Loss that plain training removes per step, from the middle of one window to the middle of the next.
    distance = (sum(windows[last]) - sum(windows[before])) / 2
    values["none-K progress per step"] = (
        values[f"none-K loss {before}"] - values[f"none-K loss {last}"]) / distance
    end = run["branch"]["epoch_ends"][-1]
    ends = {arm: mark_of(run, arm, end) for arm in ("none-K", "dw-K")}
    for arm, mark in ends.items():
        for key in ("share", "share_orthogonal", "size", "cosine", "cosine_trained"):
            if mark["update"][key] is not None:
                values[f"{arm} {key} at the end"] = mark["update"][key]
        for amplitude, value in mark["residual_values"].items():
            values[f"{arm} value of {amplitude} dW at the end"] = value
            values[f"{arm} value of {amplitude} dW at the start"] = (
                mark_of(run, arm, 0)["residual_values"][amplitude])
    values["retention at the end"] = ends["dw-K"]["update"]["share"] - ends["none-K"]["update"]["share"]
    for lower, upper in (("dw-K", "none-K"), ("full-R", "none-K")):
        values[f"{lower}/{upper} test probe at the end"] = (
            mark_of(run, upper, end)["losses"]["test_probe_eval"]
            - mark_of(run, lower, end)["losses"]["test_probe_eval"])
        accuracies = [run["branch"]["arms"][arm]["epochs"][-1]["test_accuracy"] for arm in (lower, upper)]
        values[f"{lower}-{upper} test accuracy at the end, points"] = 100 * (accuracies[0] - accuracies[1])
    values |= install_gains(run, "none-K", {"full": "full-R", "dw": "dw-R"}) | frozen_gains(run, "full-frozen")
    arms = run["branch"]["arms"]
    if all("next_selection" in arms[arm] for arm in SELECTION_ARMS):
        chosen = {arm: arms[arm]["next_selection"]["layer_index"] for arm in SELECTION_ARMS}
        for one, other in (("dw-K", "none-K"), ("full-R", "none-K"), ("full-R", "dw-K")):
            values[f"next block differs, {one} and {other}"] = float(chosen[one] != chosen[other])
    return values


# ---------------------------------------------------------------------------
# The stage
# ---------------------------------------------------------------------------


def load_runs(folder: Path, skip_unfinished: bool = False) -> dict[tuple[int, int], dict[str, Any]]:
    """The branching records of a folder by event and seed, replicates left out and ``unfit`` ones included.

    Raises
    ------
    ValueError
        if a record is not finished, unless ``skip_unfinished`` leaves it out
    """
    runs = {}
    for path in sorted(folder.glob("*_br*.json")):
        run = json.loads(path.read_text())
        if run["config"]["replicate_tag"] is not None:
            continue
        if run["status"] not in ("branched", "unfit"):
            if skip_unfinished:
                continue
            raise ValueError(f"{path.name}: status {run['status']}")
        runs[run["config"]["branch_event"], run["config"]["seed"]] = run
    return runs


def seeds_of(runs: Mapping[tuple[int, int], Run], events: Sequence[int]) -> tuple[list[int], list[int]]:
    """Seeds to analyse at some events, and those left out because one of these events was ``unfit``.

    Raises
    ------
    ValueError
        if the runs are not those of seeds 0-19, or 0-39, at every event, or if one of seeds 0-19 was ``unfit``
    """
    present = [sorted(seed for other, seed in runs if other == event) for event in events]
    for event, seeds in zip(events, present, strict=True):
        if seeds not in (list(range(PLANNED_SEEDS)), list(range(2 * PLANNED_SEEDS))):
            raise ValueError(f"event {event}: seeds {seeds} are neither 0-19 nor 0-39")
        if seeds != present[0]:
            raise ValueError(f"events {events[0]} and {event} have different seeds")
    left_out = [seed for seed in present[0] if any(runs[event, seed]["status"] == "unfit" for event in events)]
    if left_out and left_out[0] < PLANNED_SEEDS:
        raise ValueError(f"events {list(events)}: seed {left_out[0]} is unfit, unlike in stage PB")
    return [seed for seed in present[0] if seed not in left_out], left_out


def primary_values(runs: Mapping[tuple[int, int], Run], seeds: Sequence[int], schedule: Schedule) -> list[float]:
    """Q1's primary contrast per seed: ``dw-K/none-K`` over the last window, averaged over the regrowth events."""
    window = list(schedule.windows.values())[-1]
    return [statistics.fmean(gap(runs[event, seed], "dw-K", "none-K", window) for event in REGROWTH_EVENTS)
            for seed in seeds]


def variance_rule(runs: Mapping[tuple[int, int], Run], schedule: Schedule = STAGE) -> dict[str, Any]:
    """The blinded sample-size rule: whether to extend events 1 and 10 to seeds 20-39. Holds no mean and no sign.

    Raises
    ------
    ValueError
        if one of the first six seeds is missing
    """
    missing = [(event, seed) for event in REGROWTH_EVENTS for seed in BLINDED_SEEDS
               if (event, seed) not in runs or runs[event, seed]["status"] != "branched"]
    if missing:
        raise ValueError(f"missing (event, seed): {missing}")
    second_moment = statistics.fmean(value**2 for value in primary_values(runs, BLINDED_SEEDS, schedule))
    half_width = t_quantile(0.90, PLANNED_SEEDS - 1) * math.sqrt(second_moment / PLANNED_SEEDS)
    limit = HALF_WIDTH_SHARE * DELTA
    return {"second_moment": second_moment, "projected_half_width": half_width, "limit": limit,
            "extend": half_width > limit}


def region(value: float, margin: float) -> int:
    """-1, 0 or 1: below, inside or above ``+-margin``."""
    return int(value >= margin) - int(value <= -margin)


def primary_verdict(pooled: Estimate, events: Sequence[Estimate], adjusted_p: float) -> str:
    """Q1's verdict (see the module's docstring)."""
    if len({region(event.mean, DELTA) for event in events}) > 1:
        return "event-dependent"
    if pooled.inside(DELTA):
        return "training does it"
    if abs(pooled.mean) >= DELTA and pooled.p < 0.05 and adjusted_p < 0.05:
        return "lasting gain" if pooled.mean > 0 else "lasting cost"
    return "inconclusive"


def time_leads(readouts: Sequence[Mapping[str, float]], last: str) -> dict[str, dict[str, float]]:
    """Each gap of an event over the last window, in steps of the plain arm's progress at that event.

    ``bound`` is what that lead is worth in final accuracy, in points, if it
    lasted to the end of training. Empty if the plain arm makes no progress.
    """
    progress = statistics.fmean(values["none-K progress per step"] for values in readouts)
    if progress <= 0:
        return {}
    leads = {}
    for lower, upper in REGROWTH_GAPS:
        column = [values[f"{lower}/{upper} {last}"] for values in readouts if f"{lower}/{upper} {last}" in values]
        if column:
            steps = statistics.fmean(column) / progress
            leads[f"{lower}/{upper}"] = {"steps": steps, "bound": steps * LATE_ACCURACY_SLOPE}
    return leads


def question_1(readouts: Mapping[int, Sequence[Mapping[str, float]]], windows: Sequence[str]) -> dict[str, Any]:
    """Q1's three tests. ``readouts`` holds one dictionary per seed, in the same order for every event."""
    before, last = windows[-2:]

    def pooled(name: str) -> Estimate:
        return estimate([statistics.fmean(pair) for pair in zip(
            *([values[name] for values in readouts[event]] for event in REGROWTH_EVENTS), strict=True)])

    primary, practised, fades = f"dw-K/none-K {last}", f"full-R/none-K {last}", "cost fades"
    tests = {name: pooled(name) for name in (primary, practised, fades)}
    adjusted = holm({name: test.p for name, test in tests.items()})
    events = {event: estimate([values[primary] for values in readouts[event]]) for event in REGROWTH_EVENTS}
    gain_before = pooled(f"full-R/none-K {before}")
    fading = "fades" if adjusted[fades] < 0.05 and tests[fades].mean < 0 else "does not clearly fade"
    return {
        "tests": tests, "adjusted_p": adjusted, "events": events,
        "verdict": primary_verdict(tests[primary], list(events.values()), adjusted[primary]),
        "practised": ("no clear difference" if adjusted[practised] >= 0.05
                      else "gain" if tests[practised].mean > 0 else "cost"),
        "practised_before": gain_before,
        "fading": f"no clear cost over {before}" if gain_before.high95 >= 0 else fading,
        "time_leads": {event: time_leads(readouts[event], last) for event in REGROWTH_EVENTS},
    }


def question_2(readouts: Sequence[Mapping[str, float]]) -> dict[str, Any]:
    """Q2's gate, two tests and verdict."""
    tests = {other: estimate([values[f"advantage over {other}, KD32 - K, scoring_train"] for values in readouts])
             for other in ("single", "half")}
    adjusted = holm({name: test.p for name, test in tests.items()})
    structure = statistics.median(values["rho_out, half - pair"] for values in readouts)
    slowing = {install: statistics.median(values[f"column displacement KD32/K, {install}"] for values in readouts)
               for install in ("single", "pair", "half")}
    gate = structure >= RHO_GATE and max(slowing.values()) <= DISPLACEMENT_GATE
    installed, damped = ({name: statistics.fmean(values[key.format(name)] for values in readouts) for name in tests}
                         for key in ("installed advantage over {}", "advantage over {}, KD32, scoring_train"))
    # The share is only printed: an install advantage near 0 or below it would turn the verdict around.
    kept = {name: damped[name] / installed[name] for name in tests}
    lost = {name: damped[name] < 0.5 * max(installed[name], 0.0) for name in tests}
    above = all(adjusted[name] < 0.05 and test.mean > 0 for name, test in tests.items())
    small = all(test.inside(Q2_MARGIN) for test in tests.values())
    verdict = "inconclusive"
    if gate and above:
        verdict = "supported, but below the margin" if small else "supported"
    elif gate and small and all(lost.values()):
        verdict = "rejected"
    elif gate and small and not any(lost.values()):
        verdict = "no effect of the step size, and the advantage lasts"
    # Secondary: how much of the install advantage a seed keeps, by least squares with an intercept.
    regressions = {
        f"{name}, {mode}": statistics.linear_regression(
            [values[f"installed advantage over {name}"] for values in readouts],
            [values[f"advantage over {name}, {mode}, scoring_train"] for values in readouts])._asdict()
        for name in tests for mode in ("K", "KD32")
    }
    return {"gate": gate, "rho_out_gap": structure, "column_displacement": slowing, "tests": tests,
            "adjusted_p": adjusted, "kept_under_KD32": kept, "regressions": regressions, "verdict": verdict}


def question_3(readouts: Mapping[int, Sequence[Mapping[str, float]]]) -> dict[str, Any]:
    """Q3's BatchNorm shares by event, install and probe. The verdicts are on the train probe."""
    result: dict[str, Any] = {}
    for event in REGROWTH_EVENTS:
        for arm in ("full", "dw"):
            shares = {probe: bootstrap_share([values[f"{arm} gain, {probe}, raw"] for values in readouts[event]],
                                             [values[f"{arm} gain, {probe}, recalibrated"]
                                              for values in readouts[event]])
                      for probe in PROBES}
            share = shares["train_probe"]
            verdict = ("no raw gain" if share is None else "artefact" if share[1] > ARTEFACT
                       else "not an artefact" if share[2] < NO_ARTEFACT else "partial")
            result[f"event {event}, {arm}"] = {"verdict": verdict, "shares": shares}
    return result


def described(readouts: Sequence[Mapping[str, float]]) -> dict[str, Estimate]:
    """Every readout that at least two seeds have, as an estimate over these seeds."""
    names = dict.fromkeys(name for values in readouts for name in values)
    columns = {name: [values[name] for values in readouts if name in values] for name in names}
    return {name: estimate(column) for name, column in columns.items() if len(column) > 1}


def analyse(runs: Mapping[tuple[int, int], Run], schedule: Schedule = STAGE) -> dict[str, Any]:
    """Every rule and every descriptive readout.

    Returns
    -------
    dict[str, Any]
        the three questions, and the readouts by event

    Raises
    ------
    ValueError
        if a seed is missing, or events 1 and 10 have different seeds
    """
    seeds, left_out = {}, {}
    for events in ((0,), REGROWTH_EVENTS):
        used, unfit = seeds_of(runs, events)
        seeds |= dict.fromkeys(events, used)
        left_out |= dict.fromkeys(events, unfit)
    first = [first_readouts(runs[0, seed], schedule) for seed in seeds[0]]
    regrowths = {event: [regrowth_readouts(runs[event, seed], schedule) for seed in seeds[event]]
                 for event in REGROWTH_EVENTS}
    return {
        "seeds": {event: len(numbers) for event, numbers in seeds.items()},
        "left_out": left_out,
        "Q1": question_1(regrowths, list(schedule.windows)),
        "Q2": question_2(first),
        "Q3": question_3(regrowths),
        "readouts": {0: described(first), **{event: described(values) for event, values in regrowths.items()}},
    }


def text_of(result: Mapping[str, Any]) -> str:
    """The analysis as text: the three questions, then the descriptive readouts."""
    def line(name: str, value: Estimate) -> str:
        return (f"  {name}: {value.mean:+.5f}  90% [{value.low90:+.5f}, {value.high90:+.5f}]"
                f"  95% [{value.low95:+.5f}, {value.high95:+.5f}]  n = {value.n}")

    first, second, third = result["Q1"], result["Q2"], result["Q3"]
    lines = [f"seeds by event: {result['seeds']}; left out as unfit: {result['left_out']}", "",
             f"Q1: {first['verdict']} (margin {DELTA}); the event as practised: {first['practised']}; "
             f"its cost: {first['fading']}"]
    lines += [line(f"{name} (Holm p {first['adjusted_p'][name]:.4f})", test) for name, test in first["tests"].items()]
    lines += [line(f"primary at event {event}", value) for event, value in first["events"].items()]
    lines.append(line("full-R/none-K, one window earlier", first["practised_before"]))
    for event, leads in first["time_leads"].items():
        lines += [f"  event {event}, {name}: worth {lead['steps']:+.0f} steps of plain training, "
                  f"or {lead['bound']:+.4f} points at the end if it lasted" for name, lead in leads.items()]
    lines += ["", f"Q2: {second['verdict']} (margin {Q2_MARGIN}); gate {'passed' if second['gate'] else 'failed'}: "
              f"rho_out gap {second['rho_out_gap']:.3f}, column displacement "
              + ", ".join(f"{name} {value:.3f}" for name, value in second["column_displacement"].items())]
    lines += [line(f"pairs over {name}, KD32 - K (Holm p {second['adjusted_p'][name]:.4f})", test)
              for name, test in second["tests"].items()]
    lines += [f"  share of the install advantage over {name} kept under KD32: {share:.2f}"
              for name, share in second["kept_under_KD32"].items()]
    lines += [f"  advantage over {name}, on the installed one: slope {fit['slope']:+.2f}, "
              f"intercept {fit['intercept']:+.5f}" for name, fit in second["regressions"].items()]
    lines += ["", "Q3: share of the eval-mode gain that recalibration removes"]
    for name, value in third.items():
        shares = "; ".join(f"{probe} " + ("no raw gain" if share is None else
                                          f"{share[0]:.2f} [{share[1]:.2f}, {share[2]:.2f}]")
                           for probe, share in value["shares"].items())
        lines.append(f"  {name}: {value['verdict']} ({shares})")
    for event, readouts in result["readouts"].items():
        lines += ["", f"Descriptive, event {event}"] + [line(name, value) for name, value in readouts.items()]
    return "\n".join(lines)


def plain(value: Any) -> Any:
    """The result with estimates as dictionaries and string keys, for JSON."""
    if isinstance(value, Estimate):
        return value._asdict()
    if isinstance(value, Mapping):
        return {str(key): plain(item) for key, item in value.items()}
    return value


def main(argv: Sequence[str] | None = None) -> int:
    """Run the blinded rule or the analysis on a folder of records.

    Returns
    -------
    int
        exit code
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("variance", "analyse"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, default=None, help="also write the analysis as JSON")
    arguments = parser.parse_args(argv)
    # The blinded rule applies while other jobs run; it refuses if one of its own twelve is missing.
    runs = load_runs(arguments.folder, skip_unfinished=arguments.command == "variance")
    if arguments.command == "variance":
        rule = variance_rule(runs)
        print(f"second moment {rule['second_moment']:.3e}, projected 90% half-width {rule['projected_half_width']:.5f} "
              f"at n = {PLANNED_SEEDS}, limit {rule['limit']:.5f}: "
              + ("extend events 1 and 10 to seeds 20-39" if rule["extend"] else "keep n = 20"))
        return 0
    result = analyse(runs)
    print(text_of(result))
    if arguments.output is not None:
        arguments.output.write_text(json.dumps(plain(result), indent=1, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
