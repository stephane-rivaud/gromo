"""Health check of the early-widening runs (follow-up indices 599-622). It prints no loss and no accuracy.

Usage::

    python early_widening_health.py RUNS LOGS EARLY_BLOCK_RUNS FIXED_WIDTH_RUNS --expect 599-622

The arguments are folders. It is used on every record before any readout is opened. Every run is compared with ``E`` of
its seed (508-517), the network of the same widths whose channels exist from the start, and with the runs of its seed
that open some of the same channels: ``B`` (581-586 for seeds 0-5, 619-622 for seeds 6-9), ``BW`` and ``ER``.

1. Its options are E's, but for the openings, the start and the restarts of Adam.
2. Its channels opened when, where and in the numbers that ``planned`` derives from E's widths, without the harness's
   own list, and no other channel is open at the end.
3. It holds every epoch, at E's learning rates, with finite numbers, and it learned.
4. It drew its training images in E's order (``data_order``, the state of the random generator before every epoch,
   which does not identify the images themselves).
5. It copied the tensors that the finished B runs copied, and the channels that it opens together with another arm of
   its seed have the same medians of the outgoing weights, the gain and the bias at the opening, bit for bit: the first
   channels of every block for ``BW`` and B, every channel for ``ER`` and B. The later channels of ``BW`` open with
   the median of the outgoing weights that they had while they were closed.
6. Its channels open with BatchNorm gain 1 and bias 0, and outgoing weights of PyTorch's default size; an opening
   after an epoch changes the test loss, and the median size of its outgoing weights changes in the next epoch.
7. Adam restarted after each of epochs 1-20, also those after which nothing opens: its number of steps, at the end of
   every epoch.
8. ``BW`` is B through epoch 3, bit for bit. If both are new, a difference is reported for both, and either may be the
   bad one. ``ER`` shares no epoch with another run.
9. The final ablation covers every event and all the later channels together, and leaves the network as it was, and
   everything ``early_widening_analysis.py`` reads is there.
10. It has one log, without a sign of a broken GPU, and it did not run on margpu020. If a run is repeated, move the
    record and the log of the discarded attempt away.

If the torch, driver or cuDNN version is not that of the finished runs, the check fails and the stage stops until that
is decided. The records do not hold the weights, so a start that is wrong in every arm would pass:
``checks/early_widening_compare.py`` compares every tensor, on the CPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import early_widening_analysis as analysis
from branch_health import SUSPICIOUS, hardware_problems, index_list
from early_blocks_health import OWN_WEIGHTS, step_problems, training_problems, twin_problems, widening_problems
from opening_health import (VERSIONS, Plan, collected, event_problems, opened_problems, opening_problems,
                            reading_problems, versions)
from procedure_health import SPREAD_BLOCKS, ablation_problems, option_problems, spread_amounts
from width_health import epoch_problems, order_problems

Run = Mapping[str, Any]

#: Residual blocks, each of which one of the first events of the spread sequence opens.
BLOCKS = 8
#: Epochs after which Adam restarts, in every arm.
RESTARTS = range(1, 21)
#: Epoch after which ``BW`` opens the later channels of each block that has some.
WIDENINGS = {2: 3, 3: 4, 6: 7, 7: 8}
#: Epochs that ``BW`` and ``B`` share.
SHARED_EPOCHS = min(WIDENINGS.values())
#: The arm that each arm needs a finished run of, to be compared with.
PARTNERS = {"ER": "B", "BW": "B", "B": "BW"}


def planned(arm: str, widths: Sequence[int]) -> Plan:
    """The openings of an arm that ends at these widths, and the options that are not the fixed-width run's.

    ``B`` opens the spread sequence, its first event of each block before the first epoch and event ``n`` (from 0)
    after epoch ``n + 1``. ``ER`` opens the same events before the first epoch. ``BW`` opens the first ones then, and
    what is missing in a block at once.
    """
    blocks, amounts = SPREAD_BLOCKS, spread_amounts(widths)
    dates = tuple(0 if arm == "ER" or event < BLOCKS else event + 1 for event in range(len(blocks)))
    if arm == "BW":
        later = [widths[block] - amounts[block] for block in WIDENINGS]
        blocks, amounts = (*range(BLOCKS), *WIDENINGS), (*amounts[:BLOCKS], *later)
        dates = (*[0] * BLOCKS, *WIDENINGS.values())
    return Plan(blocks, amounts, dates, {
        "open_layers": ",".join(map(str, blocks)), "open_amounts": ",".join(map(str, amounts)), "open_dates": None,
        "open_epochs": ",".join(map(str, dates)), "open_start": "default", "start_from_growing": True,
        "restart_dates": f"{RESTARTS[0]},{RESTARTS[-1]}",
    })


def start_problems(run: Run, arm: str, copied: Sequence[str], others: Mapping[str, Run]) -> list[str]:
    """Another start than planned: other tensors copied, or channels that open with other weights than elsewhere.

    ``others`` holds the finished runs of the seed by arm. A run opens the same channels as another arm if an event of
    each opens exactly these; the number of such events must be the one that the arms' definitions imply.
    """
    problems = [] if run["started_from_growing"] == list(copied) else ["other copied tensors than the finished runs'"]
    def opened(record: Run) -> dict[tuple[int, ...], list[float]]:
        return {(event["layer_index"], *event["channel_range"]): [event["channels_installed"][name]
                                                                  for name in OWN_WEIGHTS]
                for event in record["growth"]}

    ours = opened(run)
    for other, record in others.items():
        theirs = opened(record)
        shared = ours.keys() & theirs.keys()
        if len(shared) != (BLOCKS if "BW" in (arm, other) else len(SPREAD_BLOCKS)):
            problems.append(f"{len(shared)} events in common with {other}")
        if any(ours[channels] != theirs[channels] for channels in shared):
            problems.append(f"channels that open with other weights than {other}'s")
    return problems


def kept_problems(run: Run) -> list[str]:
    """``BW``'s later channels with another median of the outgoing weights than while they were closed.

    A block's later channels are all the channels that its first event does not open, which that event's record calls
    ``other``, and nothing trains them before their own event.
    """
    closed = {event["layer_index"]: event["channels_installed"]["fan_out_other"] for event in run["growth"][:BLOCKS]}
    changed = [event["event"] for event in run["growth"][BLOCKS:]
               if event["channels_installed"]["fan_out_new"] != closed[event["layer_index"]]]
    return [f"channels whose outgoing weights changed before they opened, events {changed}"] if changed else []


def arm_problems(run: Run, arm: str, fixed: Run, copied: Sequence[str], others: Mapping[str, Run]) -> list[str]:
    """Everything wrong with the record of an arm, against E of its seed and the seed's other finished runs by arm."""
    plan, partner = planned(arm, fixed["hidden_widths"]), others.get(PARTNERS[arm])
    after_an_epoch = {**run, "growth": [event for event in run["growth"] or () if event["epoch"] != 0]}
    restarts = {"growth": [{"epoch": epoch} for epoch in RESTARTS]}
    return collected({
        "options": lambda: option_problems(run, fixed, plan.options),
        "widths": lambda: [] if run["hidden_widths"] == fixed["hidden_widths"] else ["not E's widths"],
        "openings": lambda: event_problems(run, plan),
        "epochs": lambda: epoch_problems(run, fixed),
        "data order": lambda: order_problems(run, [fixed]),
        "partner": lambda: [f"no finished run of {PARTNERS[arm]} to compare with"] if partner is None else [],
        "start": lambda: start_problems(run, arm, copied, others),
        "opened channels": lambda: opened_problems(run, "default") + (kept_problems(run) if arm == "BW" else []),
        "effect of the openings": lambda: opening_problems(after_an_epoch, "default"),
        "training": lambda: training_problems(run),
        "restarts": lambda: step_problems(run, restarts),
        "twin": lambda: [] if arm == "ER" or partner is None else twin_problems(run, partner, SHARED_EPOCHS),
        "ablation": lambda: ablation_problems(run),
        "later channels": lambda: widening_problems(run, plan),
        "readings": lambda: reading_problems(run),
    })


def run_problems(run: Run, log: str | None, finished: analysis.Runs, new: Mapping[tuple[str, int], Run]) -> list[str]:
    """Everything wrong with a run. A record that cannot be read as planned is a problem of that run.

    ``finished`` holds E and the known B runs by arm and seed, and ``new`` the finished new runs by arm and seed.
    """
    problems = ["no log"] if log is None else sorted(set(SUSPICIOUS.findall(log)))
    if run.get("status") != "done":
        return [*problems, f"status {run.get('status')}"]
    problems += collected({"environment": lambda: hardware_problems(run) + (
        [] if run["environment"].get("gromo_sha") else ["no commit in the record"])})
    seed, arm = run["config"]["seed"], analysis.arm_of(run)
    if arm is None:
        return [*problems, "not a run of this stage"]
    of_seed = {name: runs[seed] for name, runs in finished.items() if name == "B" and seed in runs}
    of_seed |= {name: other for (name, other_seed), other in new.items() if other_seed == seed}
    others = {name: other for name, other in of_seed.items() if name in PARTNERS and name != arm}
    copied = finished["B"][0]["started_from_growing"]
    return problems + collected({"record": lambda: arm_problems(run, arm, finished["E"][seed], copied, others)})


def main(argv: Sequence[str] | None = None) -> int:
    """Check a folder of runs against their logs and the finished runs.

    Returns
    -------
    int
        0 if exactly the expected runs are there, healthy, and made with one commit and with the versions of the
        finished runs, 1 if not, 2 if there is nothing to check
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ("runs", "logs", "early_blocks", "fixed"):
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
    finished = analysis.finished_runs(arguments.early_blocks, arguments.fixed)
    new = {(analysis.arm_of(run), run["config"]["seed"]): run for run in runs if run.get("status") == "done"}
    failures, hours = 0, 0.0
    for run in runs:
        index = run["config"]["followup_index"]
        found = logs.get(index, [])
        problems = [f"{len(found)} logs, of which only one can be this run's"] if len(found) > 1 else []
        problems += run_problems(run, "\n".join(found) if found else None, finished, new)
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
    known = versions([run for arm in ("B", "E") for run in finished[arm].values()], VERSIONS[1:])
    changed = versions(runs, VERSIONS[1:]) != known
    if changed:
        print(f"stop and decide: the finished runs have other versions, {known}")
    return 1 if failures or wrong or changed or len(commits) > 1 else 0


if __name__ == "__main__":
    sys.exit(main())
