"""Health check of the branching runs (follow-up indices 375-497). It prints no loss, accuracy or contrast.

Usage::

    python branch_health.py FOLDER_OF_RUNS FOLDER_OF_LOGS FOLDER_OF_STAGE_PB_RUNS --expect 375-457 [--canary]

It is used on every record before any readout is opened. For every run:

1. its options are stage PB's single-neuron ones of the same seed, except the branching options;
2. up to the event it repeats that run bit for bit, and so does its default arm after it: the growth record, the
   next two epochs, the new neurons' states and the next event's choice of a block. At event 0 the pairs and the
   half control must repeat stage PB's runs of those installs in the same way. Seeds 20-39 have no such reference:
   their runs at different events must repeat each other instead, where one has another's default arm in its past;
3. its own records agree: every arm starts from the network it should, all arms see the same minibatches and leave
   what they share unchanged, installs lose nothing against their search, and nothing is missing or not finite;
4. its log has no sign of a broken GPU or solver, and it did not run on margpu020.

A replicate must repeat the run it replicates in every arm, on another node. The folder must hold exactly the
expected follow-up indices, and with ``--canary`` every run at event 0 must hold the canary arm.

A run of seeds 20-39 may end as ``unfit``: its event grew no block of the kind under study, which is known before any
arm is trained. ``branch_analysis.py`` leaves that seed out. In seeds 0-19 it is a problem, since stage PB's did fit.

The functions work on any schedule: ``checks/branch_compare.py`` uses them on small CPU runs, and on faulty copies of
the harness that they must catch.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

Run = Mapping[str, Any]

#: Arms that every record of a set must hold, the default last, and those that ``--branch-skip`` may leave out.
CORE_ARMS = {
    "first": ("single-K", "single-KD32", "pair-R", "pair-K", "pair-KD32", "half-R", "half-K", "half-KD32",
              "none-R", "none-K", "single-R"),
    "regrowth": ("full-K", "dw-R", "dw-K", "neurons-R", "none-R", "none-K", "full-R"),
}
CORE_ARMS["placement"] = CORE_ARMS["regrowth"]
OPTIONAL_ARMS = {"first": ("single-frozen", "none-frozen"), "regrowth": ("full-frozen", "none-frozen")}
OPTIONAL_ARMS["placement"] = (*OPTIONAL_ARMS["regrowth"], "empty-R", "neurons-own-K")
CANARY_ARM, CANARY_TWIN = "single-KD1", "single-K"
#: Arms whose next choice of a block is recorded, unless ``placement-probe`` is skipped.
SELECTION_ARMS = ("none-K", "dw-K", "full-R")
VALUE_ARMS = ("none-K", "dw-K")
#: Arms that repeat an unbranched run, and that run's install.
REFERENCE_ARMS = {"single-R": "single", "full-R": "single", "pair-R": "pair", "half-R": "half"}
#: Keys that differ between equal runs, at any depth.
VOLATILE = frozenset({"seconds", "peak_memory_gib", "peak_memory_train_gib"})
#: Options that a branching run has and stage PB's has not, or that name the run and its files.
BRANCH_OPTIONS = frozenset({"branch_event", "branch_set", "branch_skip", "branch_canary", "replicate_tag",
                            "hidden_widths", "growth_amounts", "control_image_order", "open_layers", "open_amounts",
                            "open_dates", "open_start", "start_from_growing", "open_epochs", "restart_dates"})
RUN_OPTIONS = frozenset({"followup_index", "output_dir"})
#: Largest gap between an installed loss and the searched one (as for stage PB: good runs 1.2e-7, a faulty GPU 2.6e-5).
GAP_TOLERANCE = 1e-6
#: Rounding of a share that is 0 or 1 by construction.
ROUNDING = 1e-9
FROZEN_STEPS = 100
COLUMN_SCALE = 1 / 32
SUSPICIOUS = re.compile(
    r"not symmetric|drops the whole spectrum|cusolver|Error|Traceback|non-finite|failed to converge"
)
GPU = "RTX 2080 Ti"
BAD_HOST, BAD_GPU = "margpu020", "b0d82f38-d668-8ea7-a2da-dc32f41245c5"
STAGE_PB_NAMES = {"single": "single-k32", "pair": "pair-k16", "half": "pairhalf-k16"}
BUDGET_HOURS = 40


def differences(ours: Any, theirs: Any, path: str = "", ignored: frozenset[str] = VOLATILE) -> Iterator[str]:
    """Paths at which two JSON values differ. The values are not given: they may be losses.

    Yields
    ------
    str
        a path
    """
    if isinstance(ours, Mapping) and isinstance(theirs, Mapping):
        for key in sorted(set(ours) | set(theirs)):
            if key in ignored:
                continue
            if key not in ours or key not in theirs:
                yield f"{path}/{key} missing"
            else:
                yield from differences(ours[key], theirs[key], f"{path}/{key}", ignored)
    elif isinstance(ours, list) and isinstance(theirs, list):
        if len(ours) != len(theirs):
            yield f"{path} length"
        for index, (one, other) in enumerate(zip(ours, theirs)):
            yield from differences(one, other, f"{path}[{index}]", ignored)
    elif ours != theirs or type(ours) is not type(theirs):
        yield path


def summary(label: str, found: Iterator[str]) -> list[str]:
    """At most one problem for a list of differences: the first, and how many there are."""
    paths = list(found)
    return [f"{label}: {len(paths)} differences, first {paths[0] or 'the value'}"] if paths else []


def without(record: Mapping[str, Any], *keys: str) -> dict[str, Any]:
    """The record without some keys."""
    return {key: value for key, value in record.items() if key not in keys}


def expected_arms(config: Mapping[str, Any]) -> list[str]:
    """Names of the arms that a run with these options must hold, sorted."""
    arms, skipped = config["branch_set"], set(config["branch_skip"].split(","))
    names = [*CORE_ARMS[arms], *(name for name in OPTIONAL_ARMS[arms] if name not in skipped)]
    return sorted(names + [CANARY_ARM] * (config["branch_canary"] and arms == "first"))


def config_problems(run: Run, reference: Run) -> list[str]:
    """Options that are neither stage PB's nor branching options."""
    ignored = BRANCH_OPTIONS | RUN_OPTIONS
    return summary("options", differences(run["config"], reference["config"], "", ignored))


def prefix_problems(run: Run, reference: Run) -> list[str]:
    """Differences from the unbranched run up to the event."""
    event, epochs = run["branch"]["event"], run["epochs"]
    if len(epochs) != run["branch"]["epoch"] or len(run["growth"]) != event:
        return [f"{len(epochs)} epochs and {len(run['growth'])} events before event {event}"]
    # The event's own epoch is recorded before the growth.
    ignored = VOLATILE | {"parameters_after_growth"}
    last = differences(epochs[-1], reference["epochs"][len(epochs) - 1], "", ignored)
    return (summary("epochs before the event", differences(epochs[:-1], reference["epochs"][: len(epochs) - 1]))
            + summary("the event's epoch", last)
            + summary("events before the branch", differences(run["growth"], reference["growth"][:event])))


def repeat_problems(run: Run, name: str, reference: Run) -> list[str]:
    """Differences between an arm and the unbranched run that it must repeat, from the event to the next one."""
    branch, problems = run["branch"], []
    arm, event = branch["arms"][name], branch["event"]
    installed, grown = branch["installs"][arm["install"]], reference["growth"][event]
    problems += summary(f"{name}: growth record", differences(without(installed, "network", "neuron_steps"),
                                                              without(grown, "neuron_steps")))
    first = branch["epoch"]
    after = [without(epoch, "parameters_after_growth")
             for epoch in reference["epochs"][first : first + len(branch["epoch_ends"])]]
    problems += summary(f"{name}: epochs after the event", differences(arm["epochs"], after))
    states = {mark["step"]: mark.get("neurons") for mark in arm["marks"]}
    steps = {entry["step"]: without(entry, "step") for entry in grown["neuron_steps"]}
    missing = sorted(step for step in steps if step not in states)
    problems += [f"{name}: no neuron state at step {step}" for step in missing]
    problems += summary(f"{name}: neuron states", differences(
        {str(step): states[step] for step in steps if step in states},
        {str(step): state for step, state in steps.items() if step in states}))
    if "next_selection" in arm and len(reference["growth"]) > event + 1:
        chosen, following = arm["next_selection"], reference["growth"][event + 1]
        problems += summary(f"{name}: next choice of a block",
                            differences(chosen, {key: following.get(key) for key in chosen}))
    return problems


def reference_problems(run: Run, references: Mapping[str, Run]) -> list[str]:
    """Differences from the unbranched runs of the same seed, by install (``single``, ``pair``, ``half``)."""
    problems = config_problems(run, references["single"]) + prefix_problems(run, references["single"])
    for name, install in REFERENCE_ARMS.items():
        if name in run["branch"]["arms"]:
            problems += repeat_problems(run, name, references[install])
    return problems


def sibling_problems(run: Run, later: Run) -> list[str]:
    """Differences from a run of the same seed at a later event, which repeats this run's default arm on its way."""
    problems = config_problems(run, later) + prefix_problems(run, later)
    if run["status"] == "unfit":
        installed, grown = run["branch"]["installs"]["single"], later["growth"][run["branch"]["event"]]
        problems += summary("growth record", differences(without(installed, "network", "neuron_steps"),
                                                         without(grown, "neuron_steps")))
    else:
        problems += repeat_problems(run, CORE_ARMS[run["branch"]["set"]][-1], later)
    return [f"against index {later['config']['followup_index']}: {problem}" for problem in problems]


def not_finite(value: Any, path: str = "") -> Iterator[str]:
    """Paths of the missing numbers (the harness writes null for a value that is not finite).

    Yields
    ------
    str
        a path
    """
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield from not_finite(item, f"{path}/{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from not_finite(item, f"{path}[{index}]")
    elif value is None:
        yield path


def completeness_problems(run: Run) -> list[str]:
    """Arms, marks, steps or numbers that are missing."""
    config, branch, problems = run["config"], run["branch"], []
    if run["status"] != "branched":
        problems.append(f"status {run['status']}")
    arms, expected = branch.get("arms", {}), expected_arms(config)
    if sorted(arms) != expected:
        return [*problems, f"arms {sorted(set(arms) ^ set(expected))} missing or unexpected"]
    if list(arms)[-1] != CORE_ARMS[config["branch_set"]][-1]:
        problems.append("the default arm did not run last")
    if len(branch["train_images"]) != 2 or len(set(branch["train_images"])) != 1:
        problems.append("the training images changed")
    length = branch["epoch_ends"][-1]
    for name, arm in arms.items():
        frozen, steps = arm["mode"] == "frozen", [mark["step"] for mark in arm["marks"]]
        limit = min(FROZEN_STEPS, config["limit_train_batches"] or FROZEN_STEPS) if frozen else length
        if steps != [mark for mark in branch["marks"] if mark <= limit]:
            problems.append(f"{name}: marks")
        recalibrated = [mark["step"] for mark in arm["marks"] if "recalibrated" in mark]
        if recalibrated != ([] if frozen else branch["recalibration_marks"]):
            problems.append(f"{name}: recalibration marks")
        numbers = [[mark["losses"], mark.get("recalibrated", {}), mark.get("residual_values", {}),
                    {key: value for key, value in mark.get("update", {}).items() if not key.startswith("cosine")}]
                   for mark in arm["marks"]]
        if not frozen:
            numbers += [arm["steps"], [[epoch[key] for key in ("train_loss", "test_loss", "test_accuracy")]
                                       for epoch in arm["epochs"]]]
            if any(len(values) != length for values in arm["steps"].values()) or len(arm["epochs"]) != len(
                    branch["epoch_ends"]):
                problems.append(f"{name}: steps or epochs missing")
            if name in VALUE_ARMS and branch["width"] > 0 and any("residual_values" not in m for m in arm["marks"]):
                problems.append(f"{name}: residual values missing")
        if any(True for _path in not_finite(numbers)):
            problems.append(f"{name}: a value that is not finite")
    probed = config["branch_set"] == "placement" and "placement-probe" not in config["branch_skip"].split(",")
    for name in arms:
        if ("next_selection" in arms[name]) != (probed and name in SELECTION_ARMS):
            problems.append(f"{name}: next choice of a block")
    return problems


def install_problems(run: Run) -> list[str]:
    """Installs that differ from their search, or whose pairs are not mirrored."""
    problems = []
    snapshot = run["branch"]["snapshot"]
    for kind, record in run["branch"]["installs"].items():
        if kind in ("own", "empty") and record["network"]["existing_columns"] != snapshot["existing_columns"]:
            problems.append(f"install {kind}: changed the default block's existing weights")
        if kind == "empty" and not record["rejected"] and record["channel_range"][0] != 0:
            problems.append("install empty: the block was not empty")
        if record["rejected"]:
            if kind != "own":
                problems.append(f"install {kind}: rejected")
            continue
        for key in ("gap_eval", "gap_train"):
            if record[key] is None or not abs(record[key]) <= GAP_TOLERANCE:
                problems.append(f"install {kind}: {key} above {GAP_TOLERANCE:g}")
        if kind in ("pair", "half"):
            state, mirrored = record["neurons_installed"], 0.0 if kind == "pair" else 1.0
            if max(state["rho_in"]) != 0 or any(abs(value - mirrored) > 1e-6 for value in state["rho_out"]):
                problems.append(f"install {kind}: the pairs are not mirrored")
    return problems


def start_problems(run: Run) -> list[str]:
    """Arms that do not start from the network they should."""
    branch, problems = run["branch"], []
    snapshot = branch["snapshot"]
    for name, arm in branch["arms"].items():
        installed, start, action = branch["installs"][arm["install"]], arm["start"], arm["action"]
        network, losses = installed["network"], arm["marks"][0]["losses"]
        expected = {
            "full": network,
            "none": snapshot,
            "dw": {"buffers": snapshot["buffers"], "existing_columns": network["existing_columns"]},
            "neurons": {"buffers": network["buffers"], "existing_columns": snapshot["existing_columns"]},
        }[action]
        wrong = [key for key, value in expected.items() if start[key] != value]
        if action in ("dw", "neurons") and start["parameters"] in (network["parameters"], snapshot["parameters"]):
            wrong.append("parameters")
        if wrong:
            problems.append(f"{name}: starts with other {', '.join(wrong)}")
        installs_channels = action in ("full", "neurons") and not installed["rejected"]
        if bool(arm["installed_channels"]) != installs_channels:
            problems.append(f"{name}: installed channels")
        recalibrated = arm["marks"][0].get("recalibrated", {})
        if any(value == losses[key] for key, value in recalibrated.items()):
            problems.append(f"{name}: recalibration changed no loss")
        known = {"full": "installed", "none": "before"}.get(action)
        if known and any(losses[f"scoring_{mode}"] != installed[f"loss_{known}_{mode}"] for mode in ("eval", "train")):
            problems.append(f"{name}: its first losses are not the growth record's")
        # The own-amplitude and the empty-block installs leave the default's block as it was.
        if branch["width"] > 0:
            share = 1.0 if action in ("full", "dw") and arm["install"] == "single" else 0.0
            if not abs(arm["marks"][0]["update"]["share"] - share) <= ROUNDING:
                problems.append(f"{name}: share of the update at the start")
        if arm["mode"] == "frozen" and arm["end"]["parameters"] != start["parameters"]:
            problems.append(f"{name}: a frozen arm changed its weights")
        if arm["mode"] != "frozen" and arm["end"]["parameters"] == start["parameters"]:
            problems.append(f"{name}: the arm did not train")
    if branch["width"] > 0:
        # Adding all of dW to the snapshot gives the network of the ``dw`` arms.
        before, after = (branch["arms"][name]["marks"][0] for name in ("none-K", "dw-K"))
        gain = before["losses"]["train_probe_train"] - after["losses"]["train_probe_train"]
        if not abs(before["residual_values"]["1"] - gain) <= GAP_TOLERANCE:
            problems.append("none-K: the value of the whole update is not the dw arms' gain")
    for name, arm in branch["arms"].items():
        for other_name, other in branch["arms"].items():
            if name < other_name and (arm["install"], arm["action"]) == (other["install"], other["action"]):
                # Frozen arms are not recalibrated, and two arms alone have residual values.
                ignored = VOLATILE | {"residual_values"}
                if "frozen" in (arm["mode"], other["mode"]):
                    ignored |= {"recalibrated"}
                problems += summary(f"{name} and {other_name} at the start",
                                    differences(arm["marks"][0], other["marks"][0], "", ignored))
    return problems


def sharing_problems(run: Run) -> list[str]:
    """Arms that saw other minibatches than the first one, or changed something that the arms share."""
    branch, problems = run["branch"], []
    trained = {name: arm for name, arm in branch["arms"].items() if arm["mode"] != "frozen"}
    labels = next(iter(trained.values()))["steps"]["labels"]
    problems += [f"{name}: other minibatches" for name, arm in trained.items() if arm["steps"]["labels"] != labels]
    for name, arm in branch["arms"].items():
        problems += summary(f"{name}: shared state", differences(arm.get("shared"), branch["shared"]))
    return problems


def damping_problems(run: Run) -> list[str]:
    """Arms with a learning rate of their own for the new columns that do not take the steps they should."""
    arms, problems = run["branch"]["arms"], []
    if CANARY_ARM in arms:
        keys = ("start", "end", "marks", "steps", "epochs")
        problems += summary(f"{CANARY_ARM} and {CANARY_TWIN}", differences(
            {key: arms[CANARY_ARM][key] for key in keys}, {key: arms[CANARY_TWIN][key] for key in keys}))
    for install in ("single", "pair", "half"):
        if f"{install}-KD32" not in arms:
            continue
        damped, full = (next(mark for mark in arms[f"{install}-{mode}"]["marks"] if mark["step"] == 1)["moved"]
                        for mode in ("KD32", "K"))
        if damped["rows"] != full["rows"]:
            problems.append(f"{install}-KD32: the rows' first step")
        if any(abs(ours - COLUMN_SCALE * theirs) > 1e-3 * COLUMN_SCALE * theirs
               for ours, theirs in zip(damped["columns"], full["columns"], strict=True)):
            problems.append(f"{install}-KD32: the columns' first step is not 1/32 of the others'")
    return problems


def internal_problems(run: Run) -> list[str]:
    """Everything that the run's own records say is wrong."""
    problems = completeness_problems(run)
    if problems:
        return problems
    return install_problems(run) + start_problems(run) + sharing_problems(run) + damping_problems(run)


def unfit_problems(run: Run) -> list[str]:
    """What the default install's record of an ``unfit`` run says is wrong.

    A rejection with finite losses is not: such an event grew nothing to study.
    """
    record = run["branch"]["installs"]["single"]
    losses = [record[f"loss_{when}_{mode}"] for when in ("before", "scored", "installed") for mode in ("eval", "train")]
    problems = ["install single: a loss that is not finite"] if any(True for _path in not_finite(losses)) else []
    if not record["rejected"]:
        problems += [f"install single: {key} above {GAP_TOLERANCE:g}" for key in ("gap_eval", "gap_train")
                     if record[key] is None or not abs(record[key]) <= GAP_TOLERANCE]
    return problems


def hardware_problems(run: Run) -> list[str]:
    """A GPU, node or library version that the stage excludes or that the record does not name."""
    environment = run["environment"]
    problems = [f"no {key} in the record" for key in ("gpu_uuid", "driver", "cudnn")
                if environment.get(key) in (None, "None")]
    if GPU not in (environment["gpu"] or ""):
        problems.append(f"GPU {environment['gpu']}")
    if environment["host"].startswith(BAD_HOST) or BAD_GPU in str(environment.get("gpu_uuid")):
        problems.append(f"ran on {environment['host']}")
    return problems


def replicate_problems(run: Run, original: Run) -> list[str]:
    """Differences between a replicate and the run it repeats, which must have run on another node."""
    problems = []
    if run["environment"]["host"] == original["environment"]["host"]:
        problems.append("the replicate ran on the original's node")
    ours, theirs = ({**run_["branch"], "arms": without(run_["branch"]["arms"], CANARY_ARM)} for run_ in (run, original))
    problems += summary("replicate", differences(without(ours, "arm_order"), without(theirs, "arm_order")))
    return problems


def run_problems(
    run: Run, log: str | None, references: Mapping[str, Run] | None, original: Run | None = None,
    later: Sequence[Run] = (),
) -> list[str]:
    """Everything wrong with a run. A record that cannot be read as planned is a problem of that run.

    ``original`` is the run that a replicate repeats. ``later`` holds the runs
    of the same seed at later events, for a seed without ``references``.
    """
    problems = ["no log"] if log is None else sorted(set(SUSPICIOUS.findall(log)))
    unfit = run.get("status") == "unfit" and references is None
    if run.get("status") != "branched" and not unfit:
        return [*problems, f"status {run.get('status')}"]
    try:
        problems += hardware_problems(run) + (unfit_problems(run) if unfit else internal_problems(run))
        if references is not None:
            problems += reference_problems(run, references)
        for other in later:
            problems += sibling_problems(run, other)
        if run["config"]["replicate_tag"] is not None:
            problems += ["its original is missing"] if original is None else replicate_problems(run, original)
    except (KeyError, TypeError, AttributeError, IndexError, ValueError, StopIteration) as error:
        problems.append(f"unreadable record ({type(error).__name__}: {error})")
    return problems


def stage_pb_references(folder: Path, seed: int) -> dict[str, Run] | None:
    """Stage PB's three runs of a seed, None if it did not run that seed."""
    paths = {install: folder / f"resnet18_adam_V3_eval_seed{seed}_zwfix_gf1_{name}_sqrt2_selcap16.json"
             for install, name in STAGE_PB_NAMES.items()}
    if not any(path.exists() for path in paths.values()):
        return None
    return {install: json.loads(path.read_text()) for install, path in paths.items()}


def key_of(run: Run) -> tuple[int, int]:
    """Event and seed of a run."""
    return run["config"]["branch_event"], run["config"]["seed"]


def load_runs(folder: Path) -> list[dict[str, Any]]:
    """The branching records of a folder, by follow-up index."""
    runs = [json.loads(path.read_text()) for path in folder.glob("*_br*.json")]
    return sorted(runs, key=lambda run: run["config"]["followup_index"])


def index_list(text: str) -> list[int]:
    """Follow-up indices from numbers and ranges, e.g. ``375,395-397``."""
    indices: list[int] = []
    for part in text.split(","):
        first, _dash, last = part.partition("-")
        indices += range(int(first), int(last or first) + 1)
    return indices


def sibling_runs(run: Run, runs: Sequence[Run]) -> list[Run]:
    """The usable runs of the same seed at other events, replicates left out."""
    event, seed = key_of(run)
    return [other for other in runs if other["config"]["replicate_tag"] is None and key_of(other)[1] == seed
            and key_of(other)[0] != event and other["status"] in ("branched", "unfit")]


def folder_problems(runs: Sequence[Run], expected: Sequence[int], canary: bool) -> list[str]:
    """Runs that are missing or unexpected, and with ``canary`` those at event 0 without the canary arm."""
    found = [run["config"]["followup_index"] for run in runs]
    problems = [f"index {index}: {found.count(index)} runs, expected {expected.count(index)}"
                for index in sorted({*found, *expected}) if found.count(index) != expected.count(index)]
    if canary:
        first = [run for run in runs if run["config"]["branch_set"] == "first"]
        problems += [f"index {run['config']['followup_index']}: no arm {CANARY_ARM}" for run in first
                     if CANARY_ARM not in run.get("branch", {}).get("arms", {})]
        problems += [] if first else ["no run at event 0 for the canary arm"]
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    """Check a folder of runs against their logs and stage PB.

    Returns
    -------
    int
        0 if every expected run is there and healthy, 1 if not, 2 if there is nothing to check
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", type=Path)
    parser.add_argument("logs", type=Path)
    parser.add_argument("stage_pb", type=Path)
    parser.add_argument("--expect", type=index_list, required=True, help="the submitted follow-up indices")
    parser.add_argument("--canary", action="store_true", help="the runs at event 0 were submitted with --branch-canary")
    arguments = parser.parse_args(argv)
    runs = load_runs(arguments.runs)
    if not runs:
        print("no runs")
        return 2
    logs = {int(path.stem.rsplit("_", 1)[-1]): path.read_text()
            for path in sorted(arguments.logs.rglob("bn-followup-*.err"))}
    originals = {key_of(run): run for run in runs if run["config"]["replicate_tag"] is None}
    failures, hours = 0, 0.0
    for run in runs:
        config = run["config"]
        references = stage_pb_references(arguments.stage_pb, config["seed"])
        if references is None and config["seed"] < 20:
            print(f"no stage PB run of seed {config['seed']}")
            return 2
        siblings = sibling_runs(run, runs) if references is None else []
        # A difference is reported for the earlier event of the two, and may come from either run.
        later = [other for other in siblings if key_of(other)[0] > config["branch_event"]]
        problems = run_problems(run, logs.get(config["followup_index"]), references, originals.get(key_of(run)), later)
        compared = "stage PB" if references else ", ".join(str(other["config"]["followup_index"]) for other in siblings)
        failures += bool(problems)
        hours += run.get("seconds", 0) / 3600
        branch = run.get("branch", {})
        memory = [part.get("peak_memory_gib") or 0
                  for parts in (branch.get("arms", {}), branch.get("installs", {})) for part in parts.values()]
        print(config["followup_index"], f"event {config['branch_event']} seed {config['seed']}",
              run["environment"]["host"], "FAIL" if problems else "UNFIT" if run["status"] == "unfit" else "PASS",
              f"| {run.get('seconds', 0) / 60:.1f} min, {max(memory, default=0):.1f} GiB",
              f"| compared with {compared or 'no other run'} |", "; ".join(problems[:6]))
    wrong = folder_problems(runs, arguments.expect, arguments.canary)
    print("\n".join(wrong) if wrong else "the expected runs are all there")
    canaries = sum(CANARY_ARM in run.get("branch", {}).get("arms", {}) for run in runs)
    print(f"{canaries} canary arms, {len(runs) - len(originals)} replicates")
    variants = {(run["environment"]["gromo_sha"], run["environment"]["torch"], run["environment"].get("driver"),
                 run["environment"].get("cudnn"), run["config"]["branch_skip"]) for run in runs}
    print(f"{len(runs)} runs, {failures} with problems, {hours:.1f} GPU-hours"
          + (f" (above {BUDGET_HOURS}: stop and report)" if hours > BUDGET_HOURS else ""))
    print(f"commit, torch, driver, cuDNN, skipped arms: {sorted(variants, key=str)}")
    return 1 if failures or wrong or len(variants) != 1 else 0


if __name__ == "__main__":
    sys.exit(main())
