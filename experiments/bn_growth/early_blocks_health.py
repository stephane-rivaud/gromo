"""Health check of the early-block runs (follow-up indices 581-598). It prints no loss and no accuracy.

Usage::

    python early_blocks_health.py RUNS LOGS LATE_CHANNEL_RUNS --expect 581-598

The arguments are folders. It is used on every record before any readout is opened. Every run is compared with ``GD``
of its seed (indices 574-579), the run whose channels all open late, from whose record its openings are derived:

1. its options are GD's, but for the openings and the option that restarts Adam;
2. its channels opened when, where and in the numbers that the arm's definition (``planned``) makes of GD's openings,
   and no other channel is open at the end;
3. it holds every epoch, at GD's learning rates, with finite numbers, and it learned;
4. it saw GD's images, in the same order (``data_order``);
5. it started from the same copied tensors, and the channels that an event of GD also opens have GD's medians of the
   outgoing weights, the gain and the bias at the opening, bit for bit;
6. its channels open with BatchNorm gain 1 and bias 0, and outgoing weights of PyTorch's default size; an opening
   after an epoch changes the test loss, and the median size of its outgoing weights changes in the next epoch;
7. Adam restarted after each of the epochs after which GD restarted it: its number of steps, at the end of every epoch;
8. until its openings first differ from its twin's, it is that run, bit for bit: ``W`` is GD through epoch 3, and
   ``B`` and ``N`` are each other through epoch 9. A difference is reported for both, and either may be the bad one;
9. the final ablation covers every event and leaves the network as it was, and everything ``early_blocks_analysis.py``
   reads is there;
10. it has one log, without a sign of a broken GPU, and it did not run on margpu020. If a run is repeated, move the
    record and the log of the discarded attempt away.

If the torch, driver or cuDNN version is not GD's, the check fails and the stage stops until that is decided. The
records do not hold the weights. In particular they do not show the incoming weights of the hidden channels, which only
the first two blocks of ``W`` tie to GD's (point 8): ``checks/early_blocks_compare.py`` compares every tensor at the
start of the arms, on the CPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import early_blocks_analysis as analysis
from branch_health import SUSPICIOUS, differences, hardware_problems, index_list, not_finite, summary, without
from opening_health import (VERSIONS, Plan, collected, event_problems, opened_problems, opening_problems,
                            reading_problems, versions)
from procedure_health import ablation_problems, option_problems
from width_health import epoch_problems, order_problems

Run = Mapping[str, Any]

#: Images of CIFAR-10's training set. A last, smaller batch is not used.
TRAINING_IMAGES = 50_000
#: Medians over an event's channels that only their own weights decide.
OWN_WEIGHTS = ("fan_out_new", "gain_new", "bias_new")
#: Arms that share their first epochs.
TWINS = {"B": "N", "N": "B", "W": "GD"}


def planned(arm: str, late: Run) -> Plan:
    """The openings of an arm, from the record of the seed's run whose channels all open late.

    ``W`` opens each block once, at its full width, when the late run first opens it. In ``B`` and ``N`` the first
    channels of every block are open before the first epoch; the later ones open as in the late run (``B``) or never
    (``N``). ``GD`` is the late run itself.
    """
    events = [(event["layer_index"], event["added_neurons"], event["epoch"]) for event in late["growth"]]
    first = [event["channel_range"][0] == 0 for event in late["growth"]]
    if arm == "W":
        widths: dict[int, int] = {}
        for block, amount, _date in events:
            widths[block] = widths.get(block, 0) + amount
        events = [(block, widths[block], date) for (block, _amount, date), opens in zip(events, first) if opens]
    dates: list[int | None] = [date for _block, _amount, date in events]
    if arm in ("B", "N"):
        dates = [0 if opens else date if arm == "B" else None for date, opens in zip(dates, first)]
    restarts = [event["epoch"] for event in late["growth"]]
    options = {} if arm == "GD" else {
        "open_layers": ",".join(str(block) for block, _amount, _date in events),
        "open_amounts": ",".join(str(amount) for _block, amount, _date in events),
        "open_dates": None, "open_epochs": ",".join("never" if date is None else str(date) for date in dates),
        "restart_dates": f"{restarts[0]},{restarts[-1]}",
    }
    opened = [(block, amount, date) for (block, amount, _late), date in zip(events, dates) if date is not None]
    blocks, amounts, opening_dates = zip(*opened)
    return Plan(blocks, amounts, opening_dates, options)


def shared_epochs(plan: Plan, other: Plan) -> int:
    """How many epochs two arms share: the openings after the last of them are the first that differ."""
    ours, theirs = (set(zip(openings.dates, openings.blocks, map(tuple, openings.ranges()), strict=True))
                    for openings in (plan, other))
    return min(date for date, _block, _channels in ours ^ theirs)


def twin_problems(run: Run, twin: Run, epochs: int) -> list[str]:
    """Differences from a run of the seed that must be the same one for some epochs. Either may be the bad one."""
    def beginning(record: Run) -> dict[str, Any]:
        return {"initial_test": record["initial_test"], "started_from_growing": record["started_from_growing"],
                "epochs": [without(epoch, "optimizer_steps") for epoch in record["epochs"][:epochs]],
                "growth": [event for event in record["growth"] if event["epoch"] < epochs]}

    name = f"epochs 1-{epochs} against index {twin['config']['followup_index']}"
    return summary(name, differences(beginning(run), beginning(twin)))


def channel_problems(run: Run, late: Run) -> list[str]:
    """Another start than the late run's: other tensors copied, or other weights in the channels that both open."""
    problems = [] if run["started_from_growing"] == late["started_from_growing"] else ["other copied tensors than GD's"]
    ours, theirs = ({(event["layer_index"], *event["channel_range"]): [event["channels_installed"][name]
                                                                       for name in OWN_WEIGHTS]
                     for event in record["growth"]} for record in (run, late))
    shared = ours.keys() & theirs.keys()
    if not shared:
        problems.append("no channels in common with GD")
    if any(ours[channels] != theirs[channels] for channels in shared):
        problems.append("channels that open with other weights than GD's")
    return problems


def step_problems(run: Run, late: Run) -> list[str]:
    """Epochs at whose end Adam had not taken as many steps as it does if it restarts when the late run's did."""
    limit, batches = run["config"]["limit_train_batches"], TRAINING_IMAGES // run["config"]["batch_size"]
    batches = batches if limit is None else min(limit, batches)
    restarts = [0, *(event["epoch"] for event in late["growth"])]
    wrong = [epoch["epoch"] for epoch in run["epochs"] if epoch["optimizer_steps"] != [
        batches * (epoch["epoch"] - max(date for date in restarts if date < epoch["epoch"]))]]
    return [f"Adam's steps at the end of {len(wrong)} epochs, first {wrong[0]}"] if wrong else []


def training_problems(run: Run) -> list[str]:
    """Channels whose outgoing weights are the same, to the last bit, after their first epoch: they were not open."""
    still = [number for number, event in enumerate(run["growth"])
             if run["epochs"][event["epoch"]]["channels"][number]["fan_out_new"]
             == event["channels_installed"]["fan_out_new"]]
    return [f"open channels that did not train, events {still}"] if still else []


def widening_problems(run: Run, plan: Plan) -> list[str]:
    """A missing or superfluous test without all the later channels, which only an arm that widens has."""
    later = [event for event, channels in enumerate(plan.ranges()) if channels[0] > 0]
    widens, group = bool(later), run["final_ablation"]["groups"].get("regrowths")
    if (group is not None) != widens or (widens and group.get("events", later) != later):
        return ["the final ablation's group of later channels"]
    return ["the final ablation lacks the accuracy without the later channels"] if widens and any(
        True for _path in not_finite([group.get("recalibrated_accuracy")])) else []


def arm_problems(run: Run, arm: str, late: Run, twin: Run | None) -> list[str]:
    """Everything wrong with the record of an arm, against the late run of its seed and its twin (None: missing)."""
    plan = planned(arm, late)
    after_an_epoch = {**run, "growth": [event for event in run["growth"] or () if event["epoch"] != 0]}
    return collected({
        "options": lambda: option_problems(run, late, plan.options),
        "widths": lambda: [] if run["hidden_widths"] == late["hidden_widths"] else ["not GD's widths"],
        "openings": lambda: event_problems(run, plan),
        "epochs": lambda: epoch_problems(run, late),
        "data order": lambda: order_problems(run, [late]),
        "start": lambda: channel_problems(run, late),
        "opened channels": lambda: opened_problems(run, "default"),
        "effect of the openings": lambda: opening_problems(after_an_epoch, "default"),
        "training": lambda: training_problems(run),
        "restarts": lambda: step_problems(run, late),
        "twin": lambda: [f"no finished run of {TWINS[arm]} to compare with"] if twin is None else twin_problems(
            run, twin, shared_epochs(plan, planned(TWINS[arm], late))),
        "ablation": lambda: ablation_problems(run),
        "later channels": lambda: widening_problems(run, plan),
        "readings": lambda: reading_problems(run),
    })


def run_problems(
    run: Run, log: str | None, late: Mapping[int, Run], others: Mapping[tuple[str, int], Run]
) -> list[str]:
    """Everything wrong with a run. A record that cannot be read as planned is a problem of that run.

    ``late`` holds GD's runs by seed, and ``others`` the finished new runs by arm and seed.
    """
    problems = ["no log"] if log is None else sorted(set(SUSPICIOUS.findall(log)))
    if run.get("status") != "done":
        return [*problems, f"status {run.get('status')}"]
    problems += collected({"environment": lambda: hardware_problems(run) + (
        [] if run["environment"].get("gromo_sha") else ["no commit in the record"])})
    seed, arm = run["config"]["seed"], analysis.arm_of(run)
    if arm is None:
        return [*problems, "not a run of this stage"]
    twin = late[seed] if TWINS[arm] == "GD" else others.get((TWINS[arm], seed))
    return problems + collected({"record": lambda: arm_problems(run, arm, late[seed], twin)})


def main(argv: Sequence[str] | None = None) -> int:
    """Check a folder of runs against their logs and the late-channel runs.

    Returns
    -------
    int
        0 if exactly the expected runs are there, healthy, and made with one commit and with GD's versions, 1 if not,
        2 if there is nothing to check
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ("runs", "logs", "late"):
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
    late = analysis.late_runs(arguments.late)
    others = {(analysis.arm_of(run), run["config"]["seed"]): run for run in runs if run.get("status") == "done"}
    failures, hours = 0, 0.0
    for run in runs:
        index = run["config"]["followup_index"]
        found = logs.get(index, [])
        problems = [f"{len(found)} logs, of which only one can be this run's"] if len(found) > 1 else []
        problems += run_problems(run, "\n".join(found) if found else None, late, others)
        failures += bool(problems)
        hours += run.get("seconds", 0) / 3600
        shown = problems[:6] + ([f"and {len(problems) - 6} more"] if len(problems) > 6 else [])
        memory = max((epoch["peak_memory_gib"] or 0 for epoch in run["epochs"]), default=0)
        print(index, analysis.arm_of(run), f"seed {run['config']['seed']}", run["environment"]["host"],
              "FAIL" if problems else "PASS", f"| {run.get('seconds', 0) / 60:.1f} min, {memory:.1f} GiB |",
              "; ".join(shown))
    indices = [run["config"]["followup_index"] for run in runs]
    wrong = [f"index {index}: {indices.count(index)} runs, expected {arguments.expect.count(index)}"
             for index in sorted({*indices, *arguments.expect})
             if indices.count(index) != arguments.expect.count(index)]
    print("\n".join(wrong) if wrong else "the expected runs are all there")
    print(f"{len(runs)} runs, {failures} with problems, {hours:.1f} GPU-hours")
    print(f"commit, torch, driver, cuDNN: {versions(runs, VERSIONS)}")
    commits = versions(runs, VERSIONS[:1])
    if len(commits) > 1:
        print("the new runs do not share one commit")
    known = versions(list(late.values()), VERSIONS[1:])
    changed = versions(runs, VERSIONS[1:]) != known
    if changed:
        print(f"stop and decide: GD's runs have other versions, {known}")
    return 1 if failures or wrong or changed or len(commits) > 1 else 0


if __name__ == "__main__":
    sys.exit(main())
