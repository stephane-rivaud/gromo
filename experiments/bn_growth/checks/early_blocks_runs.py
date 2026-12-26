"""CPU checks of the early-block runs (``--open-epochs`` and ``--restart-dates``): the runs.

X1 compares the harness without the new options with commit 6577f3f8, on growing,
forced, branching, fixed-width, growth-procedure and late-channel runs. X2 runs
follow-up indices of the stage with ``--smoke``, with the late-channel run of
their seed. The ``unit_*`` entries run a part of ``early_blocks_compare.py``
in-process. Runs that are compared with each other form one task, run in
parallel in one process tree, so that they share a CPU model and a thread count
(CPU results are only bit-identical under both). ``early_blocks_compare.py``
reads the outputs.

``run_early_blocks_checks.sbatch`` runs one array task per ``TASKS`` entry on
margaret. Not for a laptop: X1 and X2 train on CIFAR-10.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from branch_runs import FINE, HARNESS, STAGE_PB, UNCAPPED
from width_runs import SMOKE


CHECKS = Path(__file__).resolve().parent

#: Check runs: name -> (harness: "old" or "new", or "unit" for a part of ``early_blocks_compare.py``, arguments).
RUNS: dict[str, tuple[str, list[str]]] = {}
#: X1: runs that the new options must leave as they were, one per kind of run.
UNCHANGED = {
    "single": [*STAGE_PB, "--final-ablation"],
    "forced": [*UNCAPPED, *FINE, "--force-layers", "0,0,1", "--final-ablation"],
    **{f"index{index}": [*SMOKE, "--followup-index", str(index)]
       for index in (375, 498, 508, 519, 537, 562, 568, 574)},
}
for _name, _options in UNCHANGED.items():
    for _harness in ("old", "new"):
        RUNS[f"x1_{_name}_{_harness}"] = (_harness, _options)
#: X2: the late-channel run of a seed, then its B, W and N. The first group holds the GPU trial's indices.
SMOKE_GROUPS = ((574, 581, 587, 593), (579, 586, 592, 598))
for _group in SMOKE_GROUPS:
    for _index in _group:
        RUNS[f"x2_index{_index}"] = ("new", [*SMOKE, "--followup-index", str(_index)])
#: Parts of ``early_blocks_compare.UNIT_PARTS``.
UNIT_PARTS = ("arguments", "unchanged", "written", "restarted", "arms-seed0", "arms-seed5", "faults-restarts",
              "faults-openings", "faults-starts")
for _part in UNIT_PARTS:
    RUNS[f"unit_{_part}"] = ("unit", ["--unit-part", _part])

#: Array tasks: runs compared with each other share a task.
TASKS: list[list[str]] = [
    *[[f"x1_{name}_old", f"x1_{name}_new"] for name in UNCHANGED],
    *[[f"x2_index{index}" for index in group] for group in SMOKE_GROUPS],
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
        command = [sys.executable, "-u", str(CHECKS / "early_blocks_compare.py"), *run_arguments,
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
    parser.add_argument("--old-harness", required=True, help="cifar_growth.py of commit 6577f3f8")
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
