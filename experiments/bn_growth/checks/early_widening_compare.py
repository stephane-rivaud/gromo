"""CPU checks of the early-widening runs (follow-up indices 599-622), on small random images. They need no cluster.

Usage::

    PYTHONPATH=src python experiments/bn_growth/checks/early_widening_compare.py --old-harness <file> [--part NAME]

``<file>`` is ``cifar_growth.py`` of commit 97a5ea6e, which made the finished runs of B and W. Without ``--part``, every
entry of ``PARTS`` runs in turn (about seven minutes); the parts do not depend on each other, and side by side they take
about two. Exit code 0 only if every check passes.

* ``arguments`` parses only: the code that trains is that of the finished runs, indices 0-598 keep their options and
  names, and the new ones are the plan's. It holds for the commit that added these runs: later ones have more runs and
  options, and ``tiny_widths_compare.py`` checks that indices 0-622 keep theirs.
* ``seed0``, ``seed6`` and ``seed9`` run the new indices of a seed at their real widths, to the end of the restarts and
  beyond, and compare every weight and buffer after every epoch, which the records of the GPU runs do not hold.
* ``faults-*`` run copies of the harness with one fault each. The health check or the comparison of the tensors must
  catch them, for the reason that the fault causes. Its openings and restarts have more such tests in
  ``early_blocks_compare.py``, whose options these runs use.
"""

from __future__ import annotations

import argparse
import ast
import sys
import tempfile
import traceback
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import early_widening_analysis as analysis  # noqa: E402
import early_widening_health as health  # noqa: E402
import opening_analysis  # noqa: E402
import sign_compare as shared  # noqa: E402
from branch_compare import report  # noqa: E402
from branch_health import differences, index_list, summary, without  # noqa: E402
from early_blocks_compare import (  # noqa: E402
    CLOSE, COPY, DATED, FROM_START, FULL, FULL_BATCHES, FULL_EPOCHS, RESTART, SIDE, UNTRAINED, Watched, opened_events,
    same_epochs, watched)
from width_compare import Fault  # noqa: E402


HARNESS = shared.HARNESS
check, module = shared.check, shared.module
#: First new index, and the number of all indices.
FIRST, INDICES = 599, 623
#: Follow-up indices of ``E`` and of the finished ``B``, for seed 0.
FIXED, KNOWN_B = 508, 581
#: The tensors that every finished run with ``--start-from-growing`` copied, as its record names them.
COPIED = ["stages.1.0.downsample.2.weight", "stages.2.0.downsample.2.weight", "stages.3.0.downsample.2.weight",
          "post_net.4.weight", "post_net.4.bias"]
#: The functions of the harness that list the runs. All others are those of the finished runs.
LISTS = {"followup_configurations", "early_widening_configurations"}
#: The array ranges that ``run_followup.sbatch`` names: the stage, its GPU trial and the other runs.
RANGES = ("599-622", "599,609,615,619", "600-608,610-614,616-618,620-622")


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------


def index_of(arm: str, seed: int) -> int:
    """The follow-up index of an arm and seed."""
    if arm == "E":
        return FIXED + seed
    return KNOWN_B + seed if arm == "B" and seed < 6 else {"ER": 599, "BW": 609, "B": 613}[arm] + seed


def code_problems(old_harness: Path) -> list[str]:
    """Statements of the harness, outside the functions that list the runs, that are not the old ones."""
    def statements(path: Path) -> list[str]:
        found = []
        for node in ast.parse(path.read_text()).body:
            if not (isinstance(node, ast.FunctionDef) and node.name in LISTS):
                found.append(ast.dump(node))
        return found

    ours, theirs = statements(HARNESS), statements(old_harness)
    return [] if ours == theirs else [f"{len(set(ours) ^ set(theirs))} statements differ"]


def index_problems(harness: Any, old: Any) -> list[str]:
    """Finished follow-up indices whose options or run name changed, with and without ``--smoke``."""
    before, after = old.followup_configurations(), harness.followup_configurations()
    problems = [] if len(before) == FIRST and before == after[:FIRST] else ["the list of the finished runs"]
    for index in range(FIRST):
        for smoke in ([], ["--smoke"]):
            options = [*smoke, "--followup-index", str(index)]
            parsed, parsed_before = harness.parse_arguments(options), old.parse_arguments(options)
            if vars(parsed) != vars(parsed_before) or harness.run_name(parsed) != old.run_name(parsed_before):
                problems.append(f"options or name of {index} {smoke}")
    return problems


def stage_problems(harness: Any, parsed: list[argparse.Namespace]) -> list[str]:
    """New indices whose options are not what the health check derives from the fixed-width run's."""
    problems = []
    for index in range(FIRST, INDICES):
        arguments, fixed = parsed[index], parsed[FIXED + parsed[index].seed]
        arm, widths = analysis.arm_of({"config": vars(arguments)}), list(harness.fixed_widths(fixed))
        if arm is None:
            problems.append(f"{index}: no arm")
            continue
        plan = health.planned(arm, widths)
        problems += [f"{index}: {problem}" for problem in health.option_problems(
            {"config": vars(arguments)}, {"config": vars(fixed)}, plan.options)]
        if opened_events(harness, arguments) != list(zip(plan.blocks, plan.amounts, plan.dates)):
            problems.append(f"{index}: the openings")
        if plan.widths() != widths:
            problems.append(f"{index}: the channels that are open at the end")
        if list(harness.restart_dates(arguments)) != list(range(1, 21)):
            problems.append(f"{index}: the restarts")
        if index != index_of(arm, arguments.seed):
            problems.append(f"{index}: the index of the arm")
    return problems


def check_arguments(old_harness: Path | None) -> None:
    """The code, the finished indices, the new ones and the submit script. Trains nothing."""
    harness = module(HARNESS, "harness_arguments")
    if old_harness is None:
        check("an old harness", False)
    else:
        report("the code that trains is that of the finished runs", code_problems(old_harness))
        report("indices 0-598 are unchanged, names included",
               index_problems(harness, module(old_harness, "harness_old")))
    number = len(harness.followup_configurations())
    check("the last index is 622", number == INDICES, f"{number} indices")
    parsed = [harness.parse_arguments(["--followup-index", str(index)]) for index in range(number)]
    report("indices 599-622 are the plan's, at the widths of 508-517", stage_problems(harness, parsed))
    arms = [(analysis.arm_of({"config": vars(arguments)}), arguments.seed) for arguments in parsed[FIRST:]]
    check("they are ER and BW of ten seeds, and B of seeds 6-9", arms == [
        (arm, seed) for arm, seeds in (("ER", range(10)), ("BW", range(10)), ("B", range(6, 10))) for seed in seeds])
    names = [harness.run_name(arguments) for arguments in parsed]
    check("the 24 new run names are new",
          len(set(names[FIRST:])) == INDICES - FIRST and not set(names[FIRST:]) & set(names[:FIRST]))
    known = vars(parsed[KNOWN_B])
    changed = {name for index in range(619, INDICES) for name, value in vars(parsed[index]).items()
               if value != known[name]}
    check("B of the new seeds has the options of the finished B but for the seed, widths and amounts",
          changed == {"followup_index", "seed", "hidden_widths", "open_amounts"}, str(sorted(changed)))
    script = (HARNESS.parent / "run_followup.sbatch").read_text()
    stage, trial, rest = (index_list(ranges) for ranges in RANGES)
    check("the submit script names the stage, the trial and the rest", all(
        f"--array={ranges}" in script for ranges in RANGES) and sorted(trial + rest) == stage == list(
            range(FIRST, INDICES)))


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


def new_run(arm: str, seed: int, path: Path = HARNESS) -> Watched:
    """A run of an arm at its real widths, on small random images."""
    restarts = () if arm == "E" else health.RESTARTS
    return watched(path, [*FULL, "--followup-index", str(index_of(arm, seed))], restarts, FULL_BATCHES, SIDE)


def without_openings(seed: int) -> Watched:
    """The fixed-width network of a seed with ER's start and restarts, and no list of openings."""
    harness = module(HARNESS, "harness_widths")
    configuration = harness.followup_configurations()[FIXED + seed]
    planned = {"optimizer": "adam", "variant": "V3", "scoring": "eval", "zero_width_bn_fix": True,
               "final_ablation": True, "seed": seed}
    if any(configuration[name] != value for name, value in planned.items()):
        raise ValueError(f"other options than E's: {configuration}")
    return watched(HARNESS, [
        *FULL, "--model", "resnet18", "--optimizer", "adam", "--variant", "V3", "--scoring", "eval",
        "--zero-width-bn-fix", "--final-ablation", "--seed", str(seed), "--hidden-widths",
        configuration["hidden_widths"], "--start-from-growing", "--restart-dates", "1,20",
    ], health.RESTARTS, FULL_BATCHES, SIDE)


def arm_problems(arm: str, result: Watched, fixed: Watched, others: Mapping[str, Watched]) -> list[str]:
    """What the health check, ``watched`` and the starting tensors of the other arms say against a run.

    These runs see a few batches of noise, so they need not learn.
    """
    if result.error:
        return [result.error, *result.problems]
    problems = health.arm_problems(result.record, arm, fixed.record, COPIED,
                                   {name: other.record for name, other in others.items()})
    problems = [problem for problem in problems if UNTRAINED not in problem] + result.problems
    return problems + [f"another starting tensor than {name}'s" for name, other in others.items()
                       if same_epochs(result, other) < 0]


def open_channels(arm: str, widths: list[int]) -> list[list[int]]:
    """The open channels of every block during each epoch and, last, at the end, from the arm's definition."""
    plan = health.planned(arm, widths)
    return [[sum(amount for block, amount, date in zip(plan.blocks, plan.amounts, plan.dates)
                 if block == number and date < epoch) for number in range(health.BLOCKS)]
            for epoch in (1, *range(1, FULL_EPOCHS + 1))]


def check_seed(seed: int, _old_harness: Path | None) -> None:
    """The arms of a seed: healthy, from one start, and the same networks for as long as planned."""
    fixed, plain = new_run("E", seed), without_openings(seed)
    results = {arm: new_run(arm, seed) for arm in health.PARTNERS}
    for name, reference in (("E", fixed), ("the fixed width with restarts", plain)):
        report(f"seed {seed}: {name} runs", [reference.error] if reference.error else reference.problems)
    for arm, result in results.items():
        others = {name: other for name, other in results.items() if name != arm}
        report(f"seed {seed}: {arm} is healthy and starts from the others' tensors",
               arm_problems(arm, result, fixed, others))
        moved = [name for name, tensor in result.states[0].items() if not torch.equal(tensor, fixed.states[0][name])]
        check(f"seed {seed}: {arm} starts from E's tensors but for the five that are copied",
              sorted(moved) == sorted(COPIED), str(moved))
        check(f"seed {seed}: {arm} has the planned channels open in every epoch",
              result.open_channels == open_channels(arm, fixed.record["hidden_widths"]))
    for one, other, epochs in (("BW", "B", 3), ("ER", "B", 0), ("ER", "BW", 0)):
        found = same_epochs(results[one], results[other])
        check(f"seed {seed}: {one} is {other}, every weight and buffer, through epoch {epochs}", found == epochs,
              f"through epoch {found}")
    whole = results["ER"]
    problems = [] if same_epochs(whole, plain) == FULL_EPOCHS else [f"through epoch {same_epochs(whole, plain)}"]
    problems += summary("epochs", differences(*([without(epoch, "channels", "seconds", "peak_memory_gib")
                                                 for epoch in run.record["epochs"]] for run in (whole, plain))))
    problems += summary("final test", differences(whole.record["final_test"], plain.record["final_test"]))
    report(f"seed {seed}: ER is the fixed-width network with its start and restarts, to the end", problems)
    runs = {arm: {seed: result.record} for arm, result in results.items()}
    events = {arm: len(opening_analysis.lost_without(found)) for arm, found in runs.items()}
    # These runs are too short for the accuracies at given epochs.
    readouts = [read for name, read in analysis.readouts().items() if not name.startswith("test accuracy at epoch")]
    check(f"seed {seed}: the analysis reads the records", events == {"ER": 20, "BW": 12, "B": 20} and all(
        isinstance(analysis.lost_without_later(found), float) for found in runs.values()) and all(
        isinstance(read(result.record), float) for read in readouts for result in results.values()), str(events))


# ---------------------------------------------------------------------------
# Faults
# ---------------------------------------------------------------------------


STEPS, WEIGHTS = "Adam's steps at the end of", "another starting tensor than"
ZEROED = "    if start == \"zero\":\n        layer.weight[:, first:last] = 0.0\n"
WHOLE = "arguments.open_epochs and set(arguments.open_epochs.split(\",\")) == {\"0\"}"


class Copy(NamedTuple):
    """A faulty copy of the harness, and the arm that it runs."""

    arm: str
    fault: Fault


FAULTS: dict[str, dict[str, Copy]] = {
    "faults-restarts": {
        "no restart when nothing opens, ER": Copy("ER", Fault(((RESTART, ""),), STEPS)),
        "no restart when nothing opens, BW": Copy("BW", Fault(((RESTART, ""),), STEPS)),
        "other images": Copy("BW", Fault(
            (("        generator.manual_seed(arguments.seed)\n",
              "        generator.manual_seed(arguments.seed + 1)\n"),), "data order: not that of index")),
    },
    "faults-starts": {
        "E's own start": Copy("ER", Fault(
            ((COPY, f"        if arguments.start_from_growing and not ({WHOLE}):\n"),), "start: unreadable")),
        "another seed's start": Copy("ER", Fault(
            (("copy_growing_start(model, arguments.model, device, arguments.seed)",
              "copy_growing_start(model, arguments.model, device, arguments.seed + 1)"),), WEIGHTS)),
        "other incoming weights of the hidden channels": Copy("ER", Fault(
            ((CLOSE, "        for block in model._growable_layers:\n"
                     "            block.first_layer.weight.data = block.first_layer.weight.data.flip(1)\n" + CLOSE),),
            WEIGHTS)),
        "other outgoing weights of the hidden channels": Copy("BW", Fault(
            ((CLOSE, "        for block in model._growable_layers:\n"
                     "            block.second_layer.weight.data = block.second_layer.weight.data.flip(1) * 1.01\n"
              + CLOSE),), "channels that open with other weights than B's")),
    },
    "faults-openings": {
        "half of the channels of every event": Copy("ER", Fault(
            (("    last = first + amount\n", "    last = first + amount // 2\n    amount = last - first\n"),),
            "dates, blocks or amounts")),
        "outgoing weights that change at a later opening": Copy("BW", Fault(
            ((ZEROED, ZEROED + "    if epoch:\n        layer.weight[:, first:last] *= 1.0001\n"),),
            "changed before they opened, events [8, 9, 10, 11]")),
        "later openings one epoch late": Copy("BW", Fault(
            ((DATED, DATED.replace("{date: event", "{date + 1: event")),), "dates, blocks or amounts")),
        "channels of the start that stay closed": Copy("BW", Fault(
            ((FROM_START, "for date, event in ()]"),), "dates, blocks or amounts")),
    },
}


def check_faults(part: str, _old_harness: Path | None) -> None:
    """Every faulty copy is caught, for the reason its fault causes. ``check_seed`` shows that the harness passes."""
    fixed, partner, source = new_run("E", 0), new_run("B", 0), HARNESS.read_text()
    for name, (arm, fault) in FAULTS[part].items():
        faulty = source
        for old, new in fault.edits:
            if faulty.count(old) != 1:
                raise ValueError(f"{name}: {faulty.count(old)} occurrences of {old!r}")
            faulty = faulty.replace(old, new)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "faulty.py"
            path.write_text(faulty)
            problems = arm_problems(arm, new_run(arm, 0, path), fixed, {"B": partner})
        caught = [problem for problem in problems if fault.caught_by in problem]
        check(f"caught: {name}", bool(caught), (caught or problems or ["nothing found"])[0])


PARTS: dict[str, Callable[[Path | None], None]] = {
    "arguments": check_arguments, **{f"seed{seed}": partial(check_seed, seed) for seed in (0, 6, 9)},
    **{part: partial(check_faults, part) for part in FAULTS},
}


def main() -> int:
    """Run one part, or all of them.

    Returns
    -------
    int
        0 if every check passed, else 1
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--part", choices=tuple(PARTS), default=None)
    parser.add_argument("--old-harness", type=Path, default=None, help="cifar_growth.py of commit 97a5ea6e")
    parsed = parser.parse_args()
    for name in PARTS if parsed.part is None else (parsed.part,):
        try:
            PARTS[name](parsed.old_harness)
        except (Exception, SystemExit) as error:  # report and continue; the harness exits if it refuses options
            check(f"{name} raised", False, f"{type(error).__name__}: {error}")
            traceback.print_exc()
    passed = sum(ok for _name, ok in shared.results)
    sys.stderr.flush()
    print(f"\n{passed}/{len(shared.results)} checks passed", flush=True)
    return 0 if passed == len(shared.results) else 1


if __name__ == "__main__":
    sys.exit(main())
