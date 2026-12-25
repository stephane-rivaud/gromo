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
import os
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
FIRST = [*STAGE_PB, *FINE, "--growth-every", "2", "--epochs", "4", "--last-growth-epoch", "4"]
#: The regrowth is forced, which excludes a selection cap (``unit_capped`` has one).
REGROWTH = [*UNCAPPED, *FINE, "--growth-every", "2", "--epochs", "6", "--last-growth-epoch", "6",
            "--force-layers", "0,0"]
for _name, _options in INSTALLS.items():
    RUNS[f"r2_first_{_name}"] = ("new", [*FIRST, *_options])
RUNS["r2_first_keep"] = ("new", [*FIRST, "--keep-optimizer-state"])
RUNS["r2_first_branch"] = ("new", [*FIRST, "--branch-event", "0", "--branch-set", "first", "--branch-canary"])
RUNS["r2_regrowth_single"] = ("new", REGROWTH)
for _set in ("regrowth", "placement"):
    RUNS[f"r2_regrowth_{_set}"] = ("new", [*REGROWTH, "--branch-event", "1", "--branch-set", _set])
#: R3: end to end with --smoke, one index per event and block of the stage, and 376, which 455 repeats.
SMOKE_INDICES = (375, 376, 395, 415, 435, 455, 456, 457, 458, 478)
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
    ["r3_index376", "r3_index455"],
    *[[f"r3_index{index}"] for index in SMOKE_INDICES if index not in (376, 455)],
    *[[f"unit_{part}"] for part in UNIT_PARTS],
]
assert sorted(name for task in TASKS for name in task) == sorted(RUNS), "every run in exactly one task"


def run_one(name: str, arguments: argparse.Namespace, threads: int) -> int:
    """Run one check in a subprocess; its JSON and log go to ``<output-dir>/<name>/``.

    Returns
    -------
    int
        exit code of the harness, or of the comparisons
    """
    kind, run_arguments = RUNS[name]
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
    threads = max(1, arguments.cpus // len(names))
    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        codes = list(pool.map(lambda name: run_one(name, arguments, threads), names))
    for name, code in zip(names, codes):
        print(f"{name} exit {code}", flush=True)
    return 0 if all(code == 0 for code in codes) else 1


if __name__ == "__main__":
    sys.exit(main())
