"""Health check of the growth-procedure runs (follow-up indices 519-561). It prints no loss and no accuracy.

Usage::

    python procedure_health.py RUNS LOGS FIXED_WIDTH_RUNS STAGE_PB_RUNS --expect 519-561

The arguments are folders. It is used on every record before any readout is opened. For every run of an arm
(``procedure_analysis.ARMS``):

1. its options are those of stage PB's single-neuron run of the same seed, the control, but for the arm's changes;
2. its growth events have the planned dates, blocks and amounts, all installed, and it ends at the planned widths:
   those of the fixed-width run of its seed that the arm is compared with;
3. it holds every epoch, at the control's learning rates, with finite numbers, and it learned;
4. it saw the images of the fixed-width runs of its seed, in the same order (``data_order``);
5. up to its first growth event it is the control bit for bit, the scores of the control's rule at that event
   included; with early dates, which the control does not have, these scores are those of the seed's other early arms.
   Its first install does not depend on whether Adam's state is kept: it is that of the arm that differs in this alone;
6. Adam's state was kept at every event in the arms that keep it, and in no other;
7. it has one log, without a sign of a broken GPU, and it did not run on margpu020. If a run is repeated, move the
   record and the log of the discarded attempt away.

Index 561 must repeat the control of seed 1 bit for bit, over every epoch, growth event and ablation, on another
node, and its recomputed scores of the control's rule must be the control's.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any, NamedTuple

import procedure_analysis as analysis
import width_analysis
from branch_health import GAP_TOLERANCE, SUSPICIOUS, VOLATILE, differences, hardware_problems, index_list, not_finite
from branch_health import summary, without
from procedure_analysis import REPLAY_INDEX
from width_health import epoch_problems, order_problems

Run = Mapping[str, Any]

#: Options that name a run and its files, or that say which GPU to ask for.
FILE_OPTIONS = frozenset({"followup_index", "output_dir", "data_root", "force_source_dir"})
#: The spread sequence for seed 0, copied from the plan: blocks, and numbers of new neurons.
SPREAD_BLOCKS = (0, 1, 2, 3, 4, 5, 6, 7, 3, 7, 2, 6, 3, 7, 2, 6, 3, 7, 3, 7)
SPREAD_AMOUNTS = (11, 23, 23, 32, 11, 23, 23, 32, 20, 20, 13, 13, 16, 16, 9, 9, 13, 13, 9, 9)
#: What only the new runs record about an event.
NEW_FIELDS = ("requested_neurons", "zero_amplitude_wins", "directions_below_threshold", "control_rule")
#: What describes the choice of the block, or the proposals for the blocks that did not grow.
CHOICE_FIELDS = ("forced", "capped_selection", "free_choice_index", "first_order_improvements",
                 "new_neuron_improvements")
#: What an event's record says about the optimizer or the steps after it.
LATER_FIELDS = ("optimizer_state", "neuron_steps")
#: Parameter tensors outside the blocks, and those of a block: two filters, a gain and a bias, and the input
#: BatchNorm's gain and bias. Adam has no state for a block that is still empty, nor for one that an event opens;
#: widening a block extends the first four.
OUTER_PARAMETERS, BLOCK_PARAMETERS, WIDENED_PARAMETERS = 14, 6, 4
#: Optimizer steps after an install at which its neurons are logged.
NEURON_STEPS = (10, 50, 100, 200, 400)


class Plan(NamedTuple):
    """What a run is meant to do."""

    blocks: tuple[int, ...]
    amounts: tuple[int, ...]
    #: Epochs (from 1) after which it grows.
    dates: tuple[int, ...]
    #: Options that differ from the control's.
    options: Mapping[str, Any]
    #: Epochs that are the control's, bit for bit.
    shared_epochs: int
    kept: bool


def spread_amounts(widths: Sequence[int]) -> tuple[int, ...]:
    """New neurons per event of the spread sequence that ends at ``widths``.

    Largest remainders, the earlier event first if they are equal.
    """
    amounts = [0] * len(SPREAD_BLOCKS)
    for block, width in enumerate(widths):
        events = [event for event, grown in enumerate(SPREAD_BLOCKS) if grown == block]
        exact = {event: Fraction(width * SPREAD_AMOUNTS[event], sum(SPREAD_AMOUNTS[e] for e in events))
                 for event in events}
        for event in events:
            amounts[event] = int(exact[event])
        while sum(amounts[event] for event in events) < width:
            amounts[max(events, key=lambda event: (exact[event] - amounts[event], -event))] += 1
    return tuple(amounts)


def planned(run_arm: str, control: Run) -> Plan:
    """The plan of an arm for the control's seed, from the control's record alone."""
    spread, early, kept = analysis.ARMS[run_arm]
    if spread:
        blocks = SPREAD_BLOCKS
        amounts = spread_amounts(width_analysis.spread(width_analysis.grown_widths(control)))
    else:
        blocks = tuple(event["layer_index"] for event in control["growth"])
        amounts = tuple(event["added_neurons"] for event in control["growth"])
    options = {
        "selection_cap": None, "statistical_threshold": 0.0, "keep_optimizer_state": bool(kept),
        "force_layers": ",".join(map(str, blocks)), "growth_amounts": ",".join(map(str, amounts)),
        "growth_every": 1 if early else 2, "last_growth_epoch": 20 if early else 40,
        "control_image_order": "2,40" if early else None,
    }
    dates = tuple(range(1, 21)) if early else tuple(range(2, 41, 2))
    return Plan(blocks, amounts, dates, options, dates[0], bool(kept))


def option_problems(run: Run, control: Run, changed: Mapping[str, Any]) -> list[str]:
    """Options that are neither the control's nor the planned changes. An option the control lacks must be off."""
    options, before = run["config"], control["config"]
    expected = {name: None for name in options if name not in before} | dict(before) | dict(changed)
    return [f"option {name}" for name, value in expected.items() if name not in FILE_OPTIONS
            and not (options[name] == value or (name not in before and name not in changed and not options[name]))]


def event_problems(run: Run, plan: Plan) -> list[str]:
    """Growth events that are not the planned ones, or that did not install what they should have."""
    events, problems = run["growth"], []
    found = [(event["epoch"], event["layer_index"], event["added_neurons"]) for event in events]
    if found != list(zip(plan.dates, plan.blocks, plan.amounts, strict=True)):
        problems.append("dates, blocks or amounts of the growth events")
    if any(event["rejected"] or not event["amplitude"] > 0 or not event["forced"] for event in events):
        problems.append("an event that installed nothing")
    if any(event["requested_neurons"] != event["added_neurons"]
           or not 0 <= event["directions_below_threshold"] <= event["added_neurons"]
           or len(event["control_rule"]["scores"]) <= max(plan.blocks)
           or not isinstance(event["zero_amplitude_wins"], bool) for event in events):
        problems.append("the records about the control's rule")
    gaps = [event[name] for event in events for name in ("gap_eval", "gap_train")]
    if any(gap is None or abs(gap) > GAP_TOLERANCE for gap in gaps):
        problems.append("an installed loss is not the searched one")
    if any(True for event in events for _path in not_finite([event["control_rule"], event["line_search"]])):
        problems.append("an event holds a value that is not finite")
    return problems


def size_problems(run: Run, plan: Plan) -> list[str]:
    """Parameters, after every event and at the end, that the planned widths would not have."""
    widths, problems = [0] * len(width_analysis.OUTPUTS), []
    for event, block, amount in zip(run["growth"], plan.blocks, plan.amounts):
        widths[block] += amount
        if event["parameters"] != width_analysis.parameters(widths):
            problems.append("parameters after an event")
            break
    if run["final_parameters"] != width_analysis.parameters(widths):
        problems.append("final parameters")
    return problems


def optimizer_problems(run: Run, plan: Plan, steps_per_epoch: int = 390) -> list[str]:
    """Whether Adam's state was kept, and whether the steps after each install were logged, as planned."""
    problems, opened = [], set()
    for event, block in zip(run["growth"], plan.blocks):
        extended = WIDENED_PARAMETERS if block in opened else 0
        expected = {"kept": OUTER_PARAMETERS + BLOCK_PARAMETERS * len(opened) - extended, "extended": extended,
                    "fresh": BLOCK_PARAMETERS * (len(width_analysis.OUTPUTS) - len(opened))} if plan.kept else None
        opened.add(block)
        state = event.get("optimizer_state")
        if state != expected:
            problems.append("Adam's state was kept" if expected is None else
                            "Adam's state was not kept" if state is None else
                            "Adam's state was kept for other parameters")
    ends = (*plan.dates[1:], run["config"]["epochs"])
    for event, date, end in zip(run["growth"], plan.dates, ends):
        due = [step for step in NEURON_STEPS if step <= (end - date) * steps_per_epoch]
        if [entry["step"] for entry in event.get("neuron_steps", [])] != due:
            problems.append("the logged steps after an install")
    return sorted(set(problems))


def prefix_problems(run: Run, control: Run, epochs: int) -> list[str]:
    """Differences from the control in the epochs before the first event."""
    ignored = VOLATILE | {"parameters_after_growth"}
    return summary("the first epochs", differences(run["epochs"][:epochs], control["epochs"][:epochs], "", ignored))


def rule_problems(event: Mapping[str, Any], original: Mapping[str, Any]) -> list[str]:
    """Differences between the control's scores and choice of a block and those an event recomputed on its network."""
    rule, choice = event["control_rule"], original["capped_selection"]
    same = (rule["scores"], rule["index"]) == (choice["scores"], choice["index"])
    return [] if same else [f"epoch {event['epoch']}: the scores of the control's rule are not the control's"]


def first_install_problems(run: Run, partner: Run) -> list[str]:
    """Differences between the first installs of two arms that differ only in what happens to Adam's state.

    The partner may be the control, which recorded less and chose the block itself. Either run may be the bad one.
    """
    left_out = LATER_FIELDS if "requested_neurons" in partner["growth"][0] else (
        *LATER_FIELDS, *NEW_FIELDS, *CHOICE_FIELDS)
    ours, theirs = (without(record["growth"][0], *left_out) for record in (run, partner))
    return summary(f"the first install with and without Adam's state (index {partner['config']['followup_index']})",
                   differences(ours, theirs))


def early_score_problems(run: Run, others: Sequence[Run]) -> list[str]:
    """Early arms of the seed whose first event found other scores of the control's rule, on the same network."""
    ours = run["growth"][0]["control_rule"]
    return [f"the first scores of the control's rule are not those of index {other['config']['followup_index']}"
            for other in others if other["growth"][0]["control_rule"] != ours]


def partner_arm(arm: str) -> str:
    """The arm that differs only in what happens to Adam's state."""
    return arm.removesuffix("K") or "C" if arm.endswith("K") else f"{arm}K"


def partner_of(run: Run, control: Run, others: Sequence[Run]) -> Run | None:
    """The finished run of the seed that differs only in what happens to Adam's state (None: not there yet)."""
    wanted = partner_arm(analysis.arm_of(run))
    return control if wanted == "C" else next((other for other in others if analysis.arm_of(other) == wanted), None)


def ablation_problems(run: Run) -> list[str]:
    """What is wrong with the final evaluation without the channels of each event."""
    record = run.get("final_ablation", {})
    if "reference" not in record or "check" not in record:
        return ["no final ablation"]
    problems = []
    if [entry["events"] for entry in record["events"]] != [[event] for event in range(len(run["growth"]))]:
        problems.append("the final ablation left out an event")
    if record["check"] != run["final_test"] or any(
            record["reference"][name] != value for name, value in run["final_test"].items()):
        problems.append("the final ablation changed the network")
    if any(True for _path in not_finite([record["reference"], record["events"]])):
        problems.append("the final ablation holds a value that is not finite")
    return problems


def arm_problems(run: Run, control: Run, plan: Plan, fixed: Sequence[Run], partner: Run | None,
                 steps_per_epoch: int = 390) -> list[str]:
    """Everything wrong with the record of an arm.

    ``fixed`` holds runs whose training images it must have seen, and ``partner`` the run that differs from it only
    in what happens to Adam's state (None: not there yet).
    """
    problems = (option_problems(run, control, plan.options) + event_problems(run, plan) + size_problems(run, plan)
                + epoch_problems(run, control) + optimizer_problems(run, plan, steps_per_epoch)
                + order_problems(run, fixed) + prefix_problems(run, control, plan.shared_epochs)
                + ablation_problems(run))
    if not plan.options["control_image_order"]:
        # Without early dates, the first event finds the control's network and statistics.
        problems += rule_problems(run["growth"][0], control["growth"][0])
    return problems + (first_install_problems(run, partner) if partner is not None else [])


def replay_problems(run: Run, control: Run, plan: Plan) -> list[str]:
    """Differences between the control and its replay through ``--growth-amounts``, on another node."""
    problems = option_problems(run, control, plan.options)
    if run["environment"]["host"] == control["environment"]["host"]:
        problems.append("the replay ran on the control's node")
    if len(run["growth"]) != len(control["growth"]):
        return [*problems, "events missing"]
    for number, (event, original) in enumerate(zip(run["growth"], control["growth"])):
        problems += rule_problems(event, original)
        block = original["layer_index"]
        problems += [f"event {number}: {name} of the block that grew"
                     for name in ("first_order_improvements", "new_neuron_improvements")
                     if event[name][block] != original[name][block]]
    left_out = ("run", "config", "environment", "growth", "forced_layers", "force_source")
    if "data_order" not in control:
        left_out += ("data_order",)
    ours, theirs = (
        without(record, *left_out)
        | {"growth": [without(event, *NEW_FIELDS, *CHOICE_FIELDS) for event in record["growth"]]}
        for record in (run, control))
    return problems + summary("replay", differences(ours, theirs))


def run_problems(run: Run, log: str | None, references: Mapping[str, Mapping[int, Run]],
                 others: Sequence[Run]) -> list[str]:
    """Everything wrong with a run. A record that cannot be read as planned is a problem of that run.

    ``references`` holds the control and the fixed-width runs by arm and seed, ``others`` the other finished new runs
    of the seed.
    """
    problems = ["no log"] if log is None else sorted(set(SUSPICIOUS.findall(log)))
    if run.get("status") != "done":
        return [*problems, f"status {run.get('status')}"]
    try:
        problems += hardware_problems(run)
        seed = run["config"]["seed"]
        control, fixed = references["C"][seed], [references[arm][seed] for arm in analysis.FIXED]
        if run["config"]["followup_index"] == REPLAY_INDEX:
            if seed != analysis.REPLAY_SEED:
                problems.append(f"the replay of seed {seed}")
            return problems + replay_problems(run, control, planned("C", control)) + order_problems(run, fixed)
        arm = analysis.arm_of(run)
        if arm is None:
            return [*problems, "neither an arm nor the replay"]
        plan = planned(arm, control)
        compared = fixed[1 if analysis.ARMS[arm][0] else 0]
        if run["final_parameters"] != compared["final_parameters"]:
            problems.append("not the size of the fixed-width run it is compared with")
        problems += arm_problems(run, control, plan, fixed, partner_of(run, control, others))
        if analysis.ARMS[arm][1]:
            problems += early_score_problems(run, [other for other in others if analysis.ARMS[
                analysis.arm_of(other) or "C"][1]])
    except (KeyError, TypeError, AttributeError, IndexError, ValueError) as error:
        problems.append(f"unreadable record ({type(error).__name__}: {error})")
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    """Check a folder of runs against their logs, the control and the fixed-width runs.

    Returns
    -------
    int
        0 if exactly the expected runs are there and healthy, 1 if not, 2 if there is nothing to check
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ("runs", "logs", "fixed", "stage_pb"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--expect", type=index_list, required=True, help="the submitted follow-up indices")
    arguments = parser.parse_args(argv)
    runs = sorted((json.loads(path.read_text()) for path in arguments.runs.glob("*.json")),
                  key=lambda run: run["config"]["followup_index"])
    if not runs:
        print("no runs")
        return 2
    logs: dict[int, list[str]] = {}
    for path in sorted(arguments.logs.rglob("bn-followup-*.err")):
        logs.setdefault(int(path.stem.rsplit("_", 1)[-1]), []).append(path.read_text())
    references = analysis.load_references(arguments.fixed, arguments.stage_pb)
    failures, hours = 0, 0.0
    for run in runs:
        index, seed = run["config"]["followup_index"], run["config"]["seed"]
        found = logs.get(index, [])
        others = [other for other in runs if other is not run and other["config"]["seed"] == seed
                  and other.get("status") == "done"]
        problems = [f"{len(found)} logs, of which only one can be this run's"] if len(found) > 1 else []
        problems += run_problems(run, "\n".join(found) if found else None, references, others)
        failures += bool(problems)
        hours += run.get("seconds", 0) / 3600
        memory = max((entry["peak_memory_gib"] or 0 for entry in (*run["epochs"], *run["growth"])), default=0)
        wins = sum(bool(event.get("zero_amplitude_wins")) for event in run["growth"])
        arm = analysis.arm_of(run)
        partner = partner_of(run, references["C"][seed], others) if arm is not None else None
        print(index, "replay" if index == REPLAY_INDEX else arm, f"seed {seed}",
              run["environment"]["host"], "FAIL" if problems else "PASS",
              f"| {run.get('seconds', 0) / 60:.1f} min, {memory:.1f} GiB, "
              f"amplitude 0 would have won {wins} of {len(run['growth'])} events, first install "
              + (f"compared with index {partner['config']['followup_index']}" if partner else "not compared") + " |",
              "; ".join(problems[:6]))
    found = [run["config"]["followup_index"] for run in runs]
    wrong = [f"index {index}: {found.count(index)} runs, expected {arguments.expect.count(index)}"
             for index in sorted({*found, *arguments.expect}) if found.count(index) != arguments.expect.count(index)]
    print("\n".join(wrong) if wrong else "the expected runs are all there")
    variants = {tuple(run["environment"].get(key) for key in ("gromo_sha", "torch", "driver", "cudnn")) for run in runs}
    print(f"{len(runs)} runs, {failures} with problems, {hours:.1f} GPU-hours")
    print(f"commit, torch, driver, cuDNN: {sorted(variants, key=str)}")
    return 1 if failures or wrong or len(variants) != 1 else 0


if __name__ == "__main__":
    sys.exit(main())
