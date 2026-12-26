"""CPU checks of the growth-procedure runs (``--growth-amounts``, ``--control-image-order``): the comparisons.

Usage::

    PYTHONPATH=src python experiments/bn_growth/checks/procedure_compare.py <runs dir>
    PYTHONPATH=src python experiments/bn_growth/checks/procedure_compare.py --unit-part NAME --old-harness <file>

The first form reads the outputs of ``procedure_runs.py`` (one folder per check
run) and prints PASS or FAIL per check, then the count. The second one runs a
part of ``UNIT_PARTS`` in-process, on synthetic images; ``<file>`` is
``cifar_growth.py`` of commit b5621227. Exit code 0 only if every check passes.
The parts are toy-sized: one to three minutes each on two threads.

The ``faults-*`` parts run copies of the harness with one fault each (``FAULTS``),
which ``procedure_health.py`` or the harness must catch, for the reason that the
fault causes.
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
import traceback
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import procedure_analysis as analysis  # noqa: E402
import procedure_health as health  # noqa: E402
import procedure_runs  # noqa: E402
import sign_compare as shared  # noqa: E402
import width_analysis  # noqa: E402
from branch_compare import DATA_SEEDS, refusal, report  # noqa: E402
from branch_health import VOLATILE, differences, summary  # noqa: E402
from width_compare import Fault, Trained, trained  # noqa: E402


HARNESS = shared.HARNESS
check, load, module = shared.check, shared.load, shared.module
#: Options that the harness has gained since b5621227, off by default.
NEW_OPTIONS = {"growth_amounts": None, "control_image_order": None,
               "open_layers": None, "open_amounts": None, "open_dates": None, "open_start": None,
               "start_from_growing": False, "open_epochs": None, "restart_dates": None}
#: Four growth events on the control's dates, one more epoch than the last event needs, on few images.
UNIT = [
    "--device", "cpu", "--optimizer", "adam", "--epochs", "10", "--growth-every", "2", "--last-growth-epoch", "8",
    "--batch-size", "16", "--limit-train-batches", "4", "--stats-batches", "2", "--eval-batch-size", "100",
    "--ablation-recalibration-batches", "2", "--zero-width-bn-fix", "--final-ablation", "--identity-gain-floor", "1",
    "--pair-records", "--scoring-batches", "2", "--scoring-batch-size", "32", "--amplitudes", "0,0.0625,1",
]
STEPS_PER_EPOCH = 4
#: More than the 16 directions that choose the block, so that an event can install fewer, as many, or more.
CAP, SELECTION_CAP = 20, 16
CONTROL = [*UNIT, "--max-added-neurons", str(CAP), "--selection-cap", str(SELECTION_CAP)]
#: Blocks that may grow, and a sequence that opens both, then widens both.
GROWABLE = 2
SPREAD = ((0, 1, 0, 1), (3, 5, 7, 2))
LATE, EARLY = (2, 4, 6, 8), (1, 2, 3, 4)
REPLAY_ONLY = "the replay ran on the control's node"


# ---------------------------------------------------------------------------
# Toy runs
# ---------------------------------------------------------------------------


def toy_control() -> tuple[int, Trained]:
    """A control on the first synthetic data set on which every event installs something, one of them below the cap.

    Raises
    ------
    RuntimeError
        if there is no such data set in ``DATA_SEEDS``, or the run fails
    """
    for data_seed in DATA_SEEDS:
        control = trained(HARNESS, CONTROL, GROWABLE, data_seed)
        if control.error:
            raise RuntimeError(f"the control failed: {control.error}")
        amounts = [event["added_neurons"] for event in control.record["growth"]]
        if min(amounts) < CAP == max(amounts) and not any(event["rejected"] for event in control.record["growth"]):
            return data_seed, control
        print(f"data set {data_seed}: installed {amounts}", flush=True)
    raise RuntimeError("no data set on which the control's events are as needed")


def toy_plan(arm: str, control: dict[str, Any]) -> health.Plan:
    """The plan of an arm on the toy schedule. ``C`` replays the control."""
    spread, early, kept = analysis.ARMS[arm]
    blocks, amounts = SPREAD if spread else (
        tuple(event["layer_index"] for event in control["growth"]),
        tuple(event["added_neurons"] for event in control["growth"]))
    dates = EARLY if early else LATE
    options = {
        "selection_cap": None, "statistical_threshold": 0.0, "keep_optimizer_state": bool(kept),
        "force_layers": ",".join(map(str, blocks)), "growth_amounts": ",".join(map(str, amounts)),
        "growth_every": dates[0], "last_growth_epoch": dates[-1], "control_image_order": "2,8" if early else None,
    }
    return health.Plan(blocks, amounts, dates, options, dates[0], bool(kept))


def options_of(plan: health.Plan) -> list[str]:
    """The command line of a plan."""
    flags = [*UNIT, "--max-added-neurons", str(CAP)]
    for name, value in plan.options.items():
        if value is True:
            flags.append(f"--{name.replace('_', '-')}")
        elif value is not None and value is not False:
            flags += [f"--{name.replace('_', '-')}", str(value)]
    return flags


def toy_problems(result: Trained, control: Trained, plan: health.Plan, partner: Trained | None = None) -> list[str]:
    """What stopped a toy run, or else what ``procedure_health.py`` finds wrong with it."""
    if result.error:
        return [result.error]
    return health.arm_problems(result.record, control.record, plan, [control.record],
                               partner.record if partner is not None else None, STEPS_PER_EPOCH)


# ---------------------------------------------------------------------------
# Unit parts
# ---------------------------------------------------------------------------


def index_problems(harness: Any, old: Any) -> list[str]:
    """Follow-up indices of b5621227 whose options or run name changed, with and without ``--smoke``."""
    before, after = old.followup_configurations(), harness.followup_configurations()
    problems = [] if len(before) == analysis.FIRST_INDEX else [f"{len(before)} old indices"]
    for index, configuration in enumerate(before):
        if after[index] != configuration | NEW_OPTIONS:
            problems.append(f"configuration of {index}")
        for smoke in ([], ["--smoke"]):
            options = [*smoke, "--followup-index", str(index)]
            parsed, parsed_before = harness.parse_arguments(options), old.parse_arguments(options)
            if vars(parsed) != vars(parsed_before) | NEW_OPTIONS:
                problems.append(f"parsed options of {index} {smoke}")
            if harness.run_name(parsed) != old.run_name(parsed_before):
                problems.append(f"name of {index} {smoke}")
    return problems


def grid_control(harness: Any, seed: int) -> dict[str, Any]:
    """The part of a control's record that a plan needs, from the sequences written into the grid."""
    blocks, amounts = (map(int, part.split(",")) for part in harness.GROWN_SEQUENCES[seed])
    return {"growth": [{"layer_index": block, "added_neurons": amount, "rejected": False}
                       for block, amount in zip(blocks, amounts, strict=True)]}


def unit_arguments(old_harness: Path | None) -> None:
    """Follow-up indices, run names and refused options. Parses only."""
    harness = module(HARNESS, "harness_arguments")
    report("U indices 0-518 are those of b5621227, names included",
           ["no old harness"] if old_harness is None else index_problems(harness, module(old_harness, "harness_old")))
    # A later stage follows, which ``opening_compare.py`` checks.
    configurations = harness.followup_configurations()[:562]
    parsed = [harness.parse_arguments(["--followup-index", str(index)]) for index in range(len(configurations))]
    problems = []
    for index in range(analysis.FIRST_INDEX, len(parsed)):
        arguments = parsed[index]
        seed = arguments.seed
        arm = "C" if index == analysis.REPLAY_INDEX else analysis.arm_of({"config": vars(arguments)})
        if arm is None or (arm == "C" and seed != analysis.REPLAY_SEED):
            problems.append(f"seed of {index}")
            continue
        control = grid_control(harness, seed)
        if width_analysis.grown_widths(control) != list(harness.GROWN_WIDTHS[seed]):
            problems.append(f"the sequence of seed {seed} does not end at the control's widths")
        plan = health.planned(arm, control)
        record, original = ({"config": vars(options)} for options in (arguments, parsed[315 + seed]))
        problems += [f"{index}: {problem}" for problem in health.option_problems(record, original, plan.options)]
        if tuple(harness.growth_dates(arguments)) != plan.dates:
            problems.append(f"dates of {index}")
        widths = [sum(amount for block, amount in zip(plan.blocks, plan.amounts) if block == number)
                  for number in range(8)]
        fixed = parsed[(508 if analysis.ARMS[arm][0] else 498) + seed]
        if tuple(widths) != harness.fixed_widths(fixed):
            problems.append(f"final widths of {index}")
    report("U indices 519-561 are the plan's, and end at the widths of 498-503 and 508-513", problems)
    names = [harness.run_name(arguments) for arguments in parsed]
    check("U the 43 new run names are new", len(set(names[519:])) == 43 and not set(names[519:]) & set(names[:519]))

    accepted = ["--epochs", "10", "--last-growth-epoch", "8", "--force-layers", "0,1,0,1", "--growth-amounts",
                "3,5,7,2"]
    message = refusal(harness, [*accepted, "--control-image-order", "2,8"])
    check("U a sequence and an image order are accepted", not message, message)
    refused = {
        "4 growth events": [["--growth-amounts", "3,5,7"], ["--force-layers", "0,1,0"], ["--growth-every", "1"],
                            ["--force-layers", "0,1,0", "--growth-amounts", "3,5,7"], ["--last-growth-epoch", "10"]],
        "must be integers": [["--growth-amounts", "3,5,7,"], ["--growth-amounts", "a,b,c,d"]],
        "at least 1": [["--growth-amounts", "3,5,7,0"]],
        "--growth-amounts excludes": [["--line-search-all"], ["--pair-install"],
                                      ["--line-search-all", "--held-out-search", "--pair-search-all"]],
        "--control-image-order": [["--control-image-order", text] for text in ("2", "a,b", "0,8", "2,8,1", "")],
        "--selection-cap": [["--selection-cap", "4"]],
    }
    # The number of events changes with the dates.
    messages = [(text, options, refusal(harness, [*accepted, *options])) for text, lists in refused.items()
                for options in lists]
    report("U wrong sequences and combinations are refused", [
        f"{' '.join(options)}: {message or 'accepted'}" for text, options, message in messages
        if (text if text != "4 growth events" else "growth events") not in message])
    alone = refusal(harness, ["--epochs", "10", "--last-growth-epoch", "8", "--growth-amounts", "3,5,7,2"])
    check("U amounts without layers are refused", "needs --force-layers" in alone, alone)
    widths = refusal(harness, ["--hidden-widths", "1,0,2,0,3,0,4,5", "--control-image-order", "2,8"])
    check("U fixed widths with another image order are refused", "excludes" in widths, widths)


def unit_replay(_old_harness: Path | None) -> None:
    """A control replayed through the new options repeats itself bit for bit."""
    data_seed, control = toy_control()
    replay = trained(HARNESS, options_of(toy_plan("C", control.record)), GROWABLE, data_seed)
    amounts = [event["added_neurons"] for event in control.record["growth"]]
    print(f"data set {data_seed}: installed {amounts}")
    check("U the replay finishes", not replay.error, replay.error)
    problems = health.replay_problems(replay.record, control.record, toy_plan("C", control.record))
    check("U the replay is the control, bit for bit", problems == [REPLAY_ONLY], "; ".join(problems[:4]))
    check("U it trained on the control's images", replay.images == control.images)
    events = replay.record["growth"]
    check("U the scores of the control's rule cover events that install fewer and more than 16 neurons",
          min(amounts) < SELECTION_CAP < max(amounts)
          and all(len(event["control_rule"]["scores"]) == GROWABLE for event in events), str(amounts))
    check("U nothing is installed below the threshold when the control's amounts are",
          not any(event["directions_below_threshold"] for event in events))


def widened_state_problems(harness: Any) -> list[str]:
    """What is wrong with Adam's state after a layer was widened: the health check only sees how many tensors have one.

    Old entries keep their moments and their place, new ones start with a zero first moment and the mean second
    moment, and the step count goes on.
    """
    torch.manual_seed(0)
    layer, wider = torch.nn.Linear(3, 4), torch.nn.Linear(5, 6)
    optimizer, fresh = torch.optim.Adam(layer.parameters()), torch.optim.Adam(wider.parameters())
    for _ in range(3):
        optimizer.zero_grad()
        layer(torch.randn(8, 3)).square().sum().backward()
        optimizer.step()
    counts = harness.carry_optimizer_state(wider, fresh, harness.optimizer_state_by_name(layer, optimizer))
    if counts != {"kept": 0, "extended": 2, "fresh": 0}:
        return [f"widened state: counts {counts}"]
    problems = []
    for name, parameter in layer.named_parameters():
        before, after = optimizer.state[parameter], fresh.state[wider.get_parameter(name)]
        old = tuple(slice(0, size) for size in parameter.shape)
        new = torch.ones_like(after["exp_avg"], dtype=torch.bool)
        new[old] = False
        for moment, start in (("exp_avg", torch.tensor(0.0)), ("exp_avg_sq", before["exp_avg_sq"].mean())):
            if not torch.equal(after[moment][old], before[moment]):
                problems.append(f"widened state: old entries of {name}, {moment}")
            if not torch.allclose(after[moment][new], start):
                problems.append(f"widened state: new entries of {name}, {moment}")
        if after["step"] != 3:
            problems.append(f"widened state: step count of {name}")
    return problems


def unit_arms(names: tuple[str, ...], _old_harness: Path | None) -> None:
    """The arms, by name, do what they are meant to, on the images of the control."""
    report("U a widened layer keeps Adam's state where it was", widened_state_problems(
        module(HARNESS, "harness_state")))
    data_seed, control = toy_control()
    runs = {"C": control}
    for arm in names:
        plan = toy_plan(arm, control.record)
        runs[arm] = trained(HARNESS, options_of(plan), GROWABLE, data_seed)
        partner = runs.get(arm.removesuffix("K") or "C") if plan.kept else None
        report(f"U the health check passes {arm}", toy_problems(runs[arm], control, plan, partner))
        check(f"U {arm} trains on the control's images, in its order",
              runs[arm].images == control.images and [len(epoch) for epoch in control.images] == [STEPS_PER_EPOCH] * 10)
        check(f"U {arm} starts one optimizer per event", runs[arm].optimizers == 5, str(runs[arm].optimizers))
        if plan.dates == EARLY:
            measured = [image for event in runs[arm].statistics for image in event]
            check(f"U {arm} measures every event on new images, apart from the training minibatches",
                  len(measured) == 8 == len(set(measured))
                  and not set(measured) & {image for epoch in control.images for image in epoch}, str(len(measured)))
        else:
            check(f"U {arm} measures every event on the control's images",
                  runs[arm].statistics == control.statistics and len(control.statistics) == 4)
        if plan.blocks == SPREAD[0]:
            below = [event["directions_below_threshold"] for event in runs[arm].record["growth"]]
            check(f"U {arm} says which events install directions below the control's threshold",
                  0 < below[0] <= SPREAD[1][0] and below[-1] == 0, str(below))
    kept = [arm for arm in names if arm.endswith("K")]
    unlike = [arm for arm in kept
              if runs[arm].record["epochs"][-1] == runs[arm.removesuffix("K") or "C"].record["epochs"][-1]]
    check("U keeping Adam's state changes the training after the first event", bool(kept) and not unlike, str(unlike))


def unit_installs(_old_harness: Path | None) -> None:
    """An event always installs its neurons, or ends the run with an error."""
    short = [*UNIT, "--epochs", "3", "--growth-every", "1", "--last-growth-epoch", "1", "--force-layers", "0"]
    amount = ["--growth-amounts", "4", "--statistical-threshold", "0"]
    huge = ["--amplitudes", "0,1024"]
    free = trained(HARNESS, [*short, *huge, "--max-added-neurons", "4", "--statistical-threshold", "0"], GROWABLE)
    installed = trained(HARNESS, [*short, *huge, *amount], GROWABLE)
    event, original = installed.record["growth"][0], free.record["growth"][0]
    check("U without --growth-amounts, the event is rejected", not free.error and original["rejected"], free.error)
    check("U with it, the event installs, and says that amplitude 0 had the lowest loss",
          not installed.error and not event["rejected"] and event["amplitude"] == 1024 and event["zero_amplitude_wins"]
          and installed.record["final_parameters"] == width_analysis.parameters([4, 0, 0, 0, 0, 0, 0, 0]),
          installed.error)
    check("U the two events searched the same losses", event["line_search"] == original["line_search"])
    usual = trained(HARNESS, [*short, *amount], GROWABLE)
    check("U where amplitude 0 loses, the event says so",
          not usual.error and usual.record["growth"][0]["zero_amplitude_wins"] is False, usual.error)
    for name, options, found in (
        ("no finite loss above amplitude 0", [*amount, "--amplitudes", "0,inf"], "no amplitude above 0"),
        ("fewer proposals than asked for", ["--growth-amounts", "4", "--statistical-threshold", "10"],
         "1 neurons proposed for layer 0, 4 asked for"),
    ):
        stopped = trained(HARNESS, [*short, *options], GROWABLE)
        check(f"U the run stops with an error: {name}",
              found in stopped.error and stopped.record["status"] == "failed", stopped.error or "no error")


STATISTICS = ("itertools.islice(training_batches(data, arguments.batch_size, statistics_generator),",
              "itertools.islice(training_batches(data, arguments.batch_size, generator),")
CONTROL_DRAWS = "            if order_dates is not None and grows_after(epoch + 1, *order_dates):\n"
RULE = "scores = capped_scores(model, CONTROL_SELECTION_CAP, CONTROL_THRESHOLD)"
NOT_ZERO = "        finite = [(loss, amplitude) for loss, amplitude in finite if amplitude != 0.0]\n"
AMOUNT = "None if amounts is None else amounts[event],"
CARRY = "                if saved_state is not None:\n"
#: Fault parts: the arm that a faulty copy runs, and the faults.
FAULTS: dict[str, tuple[str, dict[str, Fault]]] = {
    "faults-replay": ("C", {
        "scores of the control's rule with more directions": Fault(
            ((RULE, RULE.replace("CONTROL_SELECTION_CAP", "20")),), "the scores of the control's rule"),
        "statistics from another random stream": Fault(
            (("        if order_dates is not None:\n            statistics_generator",
              "        if True:\n            statistics_generator"),), "replay: "),
    }),
    "faults-images": ("GT", {
        "statistics from the training images' stream": Fault((STATISTICS,), "data order: not that of"),
        "the control's draws only while the run grows": Fault(
            ((CONTROL_DRAWS, CONTROL_DRAWS.replace("if order_dates", "if grows and order_dates")),),
            "data order: not that of"),
        "one of the control's draws too few": Fault(
            ((CONTROL_DRAWS, CONTROL_DRAWS.replace("(epoch + 1, *order_dates)", "(epoch + 1, order_dates[0], 6)")),),
            "data order: not that of"),
    }),
    "faults-installs": ("G", {
        "the amount of another event": Fault(
            ((AMOUNT, AMOUNT.replace("amounts[event]", "amounts[event - 1]")),), "dates, blocks or amounts"),
        "scores of the control's rule from the proposals to install": Fault(
            ((RULE, "scores = capped_scores(model, CONTROL_SELECTION_CAP)"),), "the scores of the control's rule"),
        "amounts that are ignored": Fault(
            (("propose(arguments.max_added_neurons if amount is None else amount)",
              "propose(arguments.max_added_neurons)"),), "neurons proposed for layer 0, 3 asked for"),
        "amplitude 0 may be chosen": Fault(
            ((NOT_ZERO, "        finite = [(loss, amplitude) for loss, amplitude in finite if amplitude == 0.0]\n"),),
            "an event that installed nothing"),
    }),
    "faults-state": ("GK", {
        "a state that is dropped": Fault(((CARRY, "                if False:\n"),), "Adam's state was not kept"),
        "new entries with a zero second moment": Fault(
            (('if key == "exp_avg_sq" and value.numel() > 0 else 0.0', "if False else 0.0"),),
            "widened state: new entries of weight, exp_avg_sq"),
        "a step count that starts again": Fault(
            (("                state[key] = value.clone() if torch.is_tensor(value) else value\n"
              "        optimizer.state[parameter] = state",
              "                state[key] = torch.zeros_like(value)\n        optimizer.state[parameter] = state"),),
            "widened state: step count"),
        "old entries at the wrong end": Fault(
            (("        old_slice = tuple(slice(0, size) for size in old_shape)\n",
              "        old_slice = tuple(slice(new - old, new) for new, old in zip(new_shape, old_shape))\n"),),
            "widened state: old entries"),
        "a state that is lost for the block that grows": Fault(
            (("        old_shape, old_state = entry\n",
              "        old_shape, old_state = entry\n        if tuple(parameter.shape) != old_shape:\n"
              "            counts[\"fresh\"] += 1\n            continue\n"),),
            "Adam's state was kept for other parameters"),
        "an install that depends on the state": Fault(
            (("                    growth_record[\"optimizer_state\"] = carry_optimizer_state(",
              "                    growth_record[\"amplitude\"] /= 2\n"
              "                    growth_record[\"optimizer_state\"] = carry_optimizer_state("),),
            "the first install with and without Adam's state"),
    }),
}


def unit_faults(part: str, _old_harness: Path | None) -> None:
    """Every faulty copy of a part is caught, for the reason its fault causes."""
    data_seed, control = toy_control()
    arm, faults = FAULTS[part]
    plan = toy_plan(arm, control.record)
    partner = trained(HARNESS, options_of(toy_plan("G", control.record)), GROWABLE, data_seed) if plan.kept else None
    source = HARNESS.read_text()
    for name, fault in faults.items():
        faulty = source
        for old, new in fault.edits:
            if faulty.count(old) != 1:
                raise ValueError(f"{name}: {faulty.count(old)} occurrences of {old!r}")
            faulty = faulty.replace(old, new)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "faulty.py"
            path.write_text(faulty)
            problems = widened_state_problems(module(path, f"harness_{abs(hash(name))}")) if plan.kept else []
            if any(fault.caught_by in problem for problem in problems):
                check(f"U caught: {name}", True, problems[0])
                continue
            result = trained(path, options_of(plan), GROWABLE, data_seed)
        if arm == "C" and not result.error:
            problems = [problem for problem in health.replay_problems(result.record, control.record, plan)
                        if problem != REPLAY_ONLY]
        else:
            problems = toy_problems(result, control, plan, partner)
        caught = [problem for problem in problems if fault.caught_by in problem]
        check(f"U caught: {name}", bool(caught), (caught or problems or ["nothing found"])[0])


UNIT_PARTS: dict[str, Callable[[Path | None], None]] = {
    "arguments": unit_arguments, "replay": unit_replay, "late": partial(unit_arms, ("G", "K", "GK")),
    "early": partial(unit_arms, ("T", "TK", "GT", "GTK")), "installs": unit_installs,
    **{part: partial(unit_faults, part) for part in FAULTS},
}
assert tuple(UNIT_PARTS) == procedure_runs.UNIT_PARTS, "procedure_runs.py runs every unit part"


# ---------------------------------------------------------------------------
# Check runs
# ---------------------------------------------------------------------------


def p1() -> None:
    """Without the new options, the harness writes the same records as b5621227."""
    for name in procedure_runs.UNCHANGED:
        old, new = load(f"p1_{name}_old"), load(f"p1_{name}_new")
        problems = summary("records", differences(new, old, "", VOLATILE | {"environment", "config"}))
        problems += summary("options", differences(
            new["config"], old["config"] | NEW_OPTIONS, "", frozenset({"output_dir"})))
        if new["status"] not in ("done", "stopped", "branched") or not (
                new["growth"] or "branch" in new or new["hidden_widths"]):
            problems.append(f"status {new['status']}, {len(new['growth'])} events")
        report(f"P1 {name}: same records as b5621227", problems)


#: What ``--smoke`` changes: it trains for three short epochs, and lowers the cap with which the control chooses to 2.
#: The new runs keep 16, as at full size. The unit part ``replay`` compares these scores at 16, at every event.
NOT_IN_SMOKE = ("the training loss did not fall", "the scores of the control's rule")


def p2() -> None:
    """The stage's indices run end to end with --smoke, on the images of the control of their seed."""
    harness = module(HARNESS, "harness_p2")
    for group in procedure_runs.SMOKE_GROUPS:
        records = {index: load(f"p2_index{index}") for index in group}
        control = records[group[0]]
        check(f"P2 the control {group[0]} grows", control["status"] == "done" and len(control["growth"]) == 2,
              control["status"])
        by_arm = {analysis.arm_of(record): record for index, record in records.items() if index >= 519}
        for index in group[2:]:
            record = records[index]
            arguments = harness.parse_arguments([*procedure_runs.SMOKE, "--followup-index", str(index)])
            arm = analysis.arm_of(record) or "C"
            blocks = tuple(int(block) for block in arguments.force_layers.split(","))
            changed = health.planned(arm, control).options
            plan = health.Plan(blocks, tuple(harness.growth_amounts(arguments)),
                               tuple(harness.growth_dates(arguments)),
                               {name: getattr(arguments, name) for name in changed}, 1, arguments.keep_optimizer_state)
            problems = [] if record["run"] == harness.run_name(arguments) else [f"named {record['run']}"]
            if record["status"] != "done":
                problems.append(f"status {record['status']}")
            else:
                partner = by_arm.get(arm.removesuffix("K")) if plan.kept else None
                found = health.arm_problems(
                    record, control, plan, [other for other in records.values() if other is not record], partner,
                    arguments.limit_train_batches)
                problems += [problem for problem in found if not any(text in problem for text in NOT_IN_SMOKE)]
            report(f"P2 index {index} end to end ({record['run']})", problems)


def unit_logs() -> None:
    """The unit parts that ran beside the check runs."""
    for part in procedure_runs.UNIT_PARTS:
        path = shared.OUT / f"unit_{part}" / "log.txt"
        lines = path.read_text().splitlines() if path.exists() else []
        failed = [line for line in lines if line.startswith("FAIL")]
        count = re.fullmatch(r"(\d+)/(\d+) checks passed", lines[-1]) if lines else None
        passed = count is not None and count[1] == count[2] and int(count[1]) > 0 and not failed
        check(f"unit part {part}", passed, (failed or lines[-1:] or ["no log"])[0])


def main() -> int:
    """Compare a folder of check runs, or run one unit part.

    Returns
    -------
    int
        0 if every check passed, else 1
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs_dir", nargs="?")
    parser.add_argument("--unit-part", choices=tuple(UNIT_PARTS), default=None)
    parser.add_argument("--old-harness", type=Path, default=None, help="cifar_growth.py of commit b5621227")
    parsed = parser.parse_args()
    functions: dict[str, Callable[[], None]]
    if parsed.unit_part is not None:
        functions = {parsed.unit_part: partial(UNIT_PARTS[parsed.unit_part], parsed.old_harness)}
    elif parsed.runs_dir is not None:
        shared.OUT = Path(parsed.runs_dir)
        functions = {"unit parts": unit_logs, "p1": p1, "p2": p2}
    else:
        parser.error("give <runs dir> or --unit-part")
    for name, function in functions.items():
        try:
            function()
        except Exception as error:  # report and continue
            check(f"{name} raised", False, f"{type(error).__name__}: {error}")
            traceback.print_exc()
    passed = sum(ok for _name, ok in shared.results)
    sys.stderr.flush()
    print(f"\n{passed}/{len(shared.results)} checks passed", flush=True)
    return 0 if passed == len(shared.results) else 1


if __name__ == "__main__":
    sys.exit(main())
