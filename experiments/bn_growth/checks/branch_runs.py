"""CPU checks of the branching runs (``--branch-event`` and its options): the runs.

R1 compares the harness without the branching options with commit c77df2d1; R2
compares branching runs with the unbranched runs they must repeat; R3 runs the
follow-up indices of the stage with ``--smoke``. The ``unit_*`` entries run a
part of ``branch_compare.py`` in-process, the faulty copies of the harness
included. Runs that are compared with each other form one task, run in parallel
in one process tree, so that they share a CPU model and a thread count (CPU
results are only bit-identical under both). ``branch_compare.py`` reads the
outputs.

``run_branch_checks.sbatch`` runs one array task per ``TASKS`` entry on
margaret. Not for a laptop: these are full growth runs.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


CHECKS = Path(__file__).resolve().parent
HARNESS = CHECKS.parent / "cifar_growth.py"
SMALL = [
    "--device", "cpu", "--epochs", "5", "--growth-every", "1", "--last-growth-epoch", "4",
    "--batch-size", "32", "--limit-train-batches", "10", "--limit-test-batches", "2",
    "--stats-batches", "2", "--scoring-batches", "2", "--scoring-batch-size", "32",
    "--max-added-neurons", "4", "--eval-batch-size", "100", "--amplitudes", "0,0.25,0.5,1,2,4",
    "--ablation-recalibration-batches", "2", "--zero-width-bn-fix",
]
ADAM = ["--optimizer", "adam", "--variant", "V3", "--identity-gain-floor", "1"]
#: Stage PB's options, and its three installs at the same number of channels.
UNCAPPED = [*SMALL, *ADAM, "--pair-records"]
STAGE_PB = [*UNCAPPED, "--selection-cap", "2"]
#: Small amplitudes too, so that no event of a branching check installs nothing.
FINE = ["--amplitudes", "0,0.015625,0.0625,0.25,0.5,1,2,4"]
INSTALLS = {
    "single": [],
    "pair": ["--max-added-neurons", "2", "--pair-install"],
    "half": ["--max-added-neurons", "2", "--pair-install", "--pair-control-half"],
}

#: Check runs: name -> (harness: "old" or "new", or "unit" for a part of ``branch_compare.py``, arguments).
RUNS: dict[str, tuple[str, list[str]]] = {}
# R1: without the branching options the harness reproduces c77df2d1.
UNBRANCHED = {
    **{name: [*STAGE_PB, *options, "--final-ablation"] for name, options in INSTALLS.items()},
    "carried": [*SMALL, *ADAM, "--line-search-all", "--held-out-search", "--select-by", "drop-train",
                "--keep-optimizer-state", "--protect-regrowth-fanout", "0.5"],
    "stopped": [*SMALL, "--optimizer", "sgd", "--variant", "baseline", "--stop-after-epoch", "3"],
}
for _name, _options in UNBRANCHED.items():
    for _harness in ("old", "new"):
        RUNS[f"r1_{_name}_{_harness}"] = (_harness, _options)
# R2: two epochs per arm, as in the stage. The unbranched runs go one event further than the branches.
#: More images per event than in R1: on few images, events reject installs that the arms need.
MORE_IMAGES = ["--stats-batches", "16", "--scoring-batches", "8", "--scoring-batch-size", "64"]
#: Seeds that an R2 task tries in turn, until every event that it needs installs something.
R2_SEEDS = range(8)
#: Events of the unbranched runs that must install something, by prefix of the run names.
R2_EVENTS = {"r2_first_": 1, "r2_regrowth_": 2}
#: How a branch run ends if an install that it needs, or the event before it, was rejected.
NO_INSTALL = ("install was rejected", "the event grew a block of width 0")
FIRST = [*STAGE_PB, *FINE, *MORE_IMAGES, "--growth-every", "2", "--epochs", "4", "--last-growth-epoch", "4"]
#: The regrowth is forced, which excludes a selection cap (``unit_capped`` has one).
REGROWTH = [*UNCAPPED, *FINE, *MORE_IMAGES, "--growth-every", "2", "--epochs", "6", "--last-growth-epoch", "6",
            "--force-layers", "0,0"]
for _name, _options in INSTALLS.items():
    RUNS[f"r2_first_{_name}"] = ("new", [*FIRST, *_options])
RUNS["r2_first_keep"] = ("new", [*FIRST, "--keep-optimizer-state"])
RUNS["r2_first_branch"] = ("new", [*FIRST, "--branch-event", "0", "--branch-set", "first", "--branch-canary"])
RUNS["r2_regrowth_single"] = ("new", REGROWTH)
for _set in ("regrowth", "placement"):
    RUNS[f"r2_regrowth_{_set}"] = ("new", [*REGROWTH, "--branch-event", "1", "--branch-set", _set])
#: R3: end to end with --smoke, one index per event and block of the stage, and the originals of two replicates.
SMOKE_INDICES = (375, 376, 395, 396, 415, 435, 455, 456, 457, 458, 478)
#: Replicates and their originals, which run together.
SMOKE_REPLICATES = {455: 376, 456: 396}
for _index in SMOKE_INDICES:
    RUNS[f"r3_index{_index}"] = ("new", ["--device", "cpu", "--smoke", "--followup-index", str(_index),
                                         "--eval-batch-size", "100", "--ablation-recalibration-batches", "2"])
#: Parts of ``branch_compare.UNIT_PARTS``.
UNIT_PARTS = ("arguments", "first", "regrowth", "capped", "faults-random", "faults-mode", "faults-copies",
              "faults-state")
for _part in UNIT_PARTS:
    RUNS[f"unit_{_part}"] = ("unit", ["--unit-part", _part])

#: Array tasks: runs compared with each other share a task.
TASKS: list[list[str]] = [
    *[[f"r1_{name}_old", f"r1_{name}_new"] for name in UNBRANCHED],
    *[[name for name in RUNS if name.startswith(prefix)] for prefix in ("r2_first_", "r2_regrowth_")],
    *[[f"r3_index{original}", f"r3_index{replicate}"] for replicate, original in SMOKE_REPLICATES.items()],
    *[[f"r3_index{index}"] for index in SMOKE_INDICES
      if index not in SMOKE_REPLICATES and index not in SMOKE_REPLICATES.values()],
    *[[f"unit_{part}"] for part in UNIT_PARTS],
]
assert sorted(name for task in TASKS for name in task) == sorted(RUNS), "every run in exactly one task"


def run_one(name: str, arguments: argparse.Namespace, threads: int, seed: int | None = None) -> int:
    """Run one check in a subprocess, with ``seed`` if given; its JSON and log go to ``<output-dir>/<name>/``.

    Returns
    -------
    int
        exit code of the harness, or of the comparisons
    """
    kind, run_arguments = RUNS[name]
    if seed is not None:
        run_arguments = [*run_arguments, "--seed", str(seed)]
    output = Path(arguments.output_dir) / name
    output.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    if kind == "unit":
        command = [sys.executable, "-u", str(CHECKS / "branch_compare.py"), *run_arguments,
                   "--old-harness", arguments.old_harness]
    else:
        script = str(HARNESS) if kind == "new" else arguments.old_harness
        command = [sys.executable, "-u", script, *run_arguments, "--data-root", arguments.data_root,
                   "--output-dir", str(output)]
    with open(output / "log.txt", "w") as log:
        log.write(" ".join(command) + "\n")
        log.flush()
        return subprocess.call(command, stdout=log, stderr=subprocess.STDOUT, env=environment)


def run_together(names: list[str], arguments: argparse.Namespace, seed: int | None = None) -> list[int]:
    """Run some checks in parallel, and return their exit codes."""
    threads = max(1, arguments.cpus // len(names))
    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        return list(pool.map(lambda name: run_one(name, arguments, threads, seed), names))


def without_install(names: list[str], codes: list[int], output_dir: Path) -> list[str]:
    """The R2 runs in which an event that the comparison needs installed nothing.

    Empty if anything else went wrong, so that another seed does not hide it: a
    run failed for another reason, or the branch runs and the unbranched runs do
    not both reject an install.
    """
    records = {name: json.loads(path.read_text()) for name in names for path in (output_dir / name).glob("*.json")}
    errors = {name: record.get("error") or "" for name, record in records.items() if "branch" in record}
    stopped = [name for name, error in errors.items() if any(text in error for text in NO_INSTALL)]
    if any(code != 0 and name not in stopped for name, code in zip(names, codes)):
        return []
    rejected = [name for name, record in records.items() if name not in errors and any(
        event["rejected"] for prefix, events in R2_EVENTS.items() if name.startswith(prefix)
        for event in record["growth"][:events])]
    if rejected:
        return [*rejected, *stopped] if len(stopped) == len(errors) else []
    # Only the empty install has no unbranched counterpart.
    return stopped if all("the empty install was rejected" in errors[name] for name in stopped) else []


def run_with_installs(names: list[str], arguments: argparse.Namespace) -> list[int]:
    """Run the R2 checks of a task with the first of ``R2_SEEDS`` for which every install they need is accepted.

    The outputs of the seeds before it are moved to ``<output-dir>/set-aside/seed<seed>/``.

    Returns
    -------
    list[int]
        exit codes of the runs that count, or 1 for each if there is no such seed
    """
    output_dir = Path(arguments.output_dir)
    for seed in R2_SEEDS:
        for name in names:
            # Left by an earlier attempt at this task, if any.
            shutil.rmtree(output_dir / name, ignore_errors=True)
        codes = run_together(names, arguments, seed)
        rejected = without_install(names, codes, output_dir)
        if not rejected:
            print(f"seed {seed}", flush=True)
            return codes
        print(f"seed {seed} set aside: an event installed nothing in {', '.join(rejected)}", flush=True)
        aside = output_dir / "set-aside" / f"seed{seed}"
        aside.mkdir(parents=True, exist_ok=True)
        for name in names:
            shutil.rmtree(aside / name, ignore_errors=True)
            (output_dir / name).rename(aside / name)
    return [1] * len(names)


def main() -> int:
    """Run the checks of one task (or named runs) in parallel.

    Returns
    -------
    int
        0 if every run exited with 0, else 1
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task-index", type=int, default=None, help="index into TASKS")
    parser.add_argument("--runs", nargs="*", default=None, help="run names instead of a task")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--old-harness", required=True, help="cifar_growth.py of commit c77df2d1")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--cpus", type=int, default=12, help="threads shared by the runs")
    arguments = parser.parse_args()
    if not arguments.runs and arguments.task_index is None:
        parser.error("give --task-index or --runs")
    if not Path(arguments.old_harness).exists():
        raise FileNotFoundError(arguments.old_harness)
    names = arguments.runs if arguments.runs else TASKS[arguments.task_index]
    grown = any(name.startswith(tuple(R2_EVENTS)) for name in names)
    if grown and sorted(names) not in [sorted(task) for task in TASKS]:
        parser.error("the R2 runs of a task share a seed and a thread count: run the whole task")
    codes = run_with_installs(names, arguments) if grown else run_together(names, arguments)
    for name, code in zip(names, codes):
        print(f"{name} exit {code}", flush=True)
    return 0 if all(code == 0 for code in codes) else 1


if __name__ == "__main__":
    sys.exit(main())
