"""CPU checks of the growth-procedure runs (``--growth-amounts``, ``--control-image-order``): the runs.

P1 compares the harness without the new options with commit b5621227, on growing,
forced, branching and fixed-width runs. P2 runs the follow-up indices of the
stage with ``--smoke``, with the control and the fixed-width run that share
their seed; ``--smoke`` gives every arm the same two dates, so P2 only shows
that the indices run end to end. The ``unit_*`` entries run a part of
``procedure_compare.py`` in-process, on dates like the stage's. Runs that are
compared with each other form one task, run in parallel in one process tree, so
that they share a CPU model and a thread count (CPU results are only
bit-identical under both). ``procedure_compare.py`` reads the outputs.

``run_procedure_checks.sbatch`` runs one array task per ``TASKS`` entry on
margaret. Not for a laptop: P1 and P2 are growth runs on CIFAR-10.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from branch_runs import FINE, HARNESS, STAGE_PB, UNBRANCHED, UNCAPPED
from width_runs import SMOKE


CHECKS = Path(__file__).resolve().parent

#: Check runs: name -> (harness: "old" or "new", or "unit" for a part of ``procedure_compare.py``, arguments).
RUNS: dict[str, tuple[str, list[str]]] = {}
#: P1: runs that the new options must leave as they were, one index per kind of branch and one fixed width included.
UNCHANGED = {
    "single": [*STAGE_PB, "--final-ablation"],
    "stopped": UNBRANCHED["stopped"],
    "carried": UNBRANCHED["carried"],
    "forced": [*UNCAPPED, *FINE, "--force-layers", "0,0,1", "--final-ablation"],
    **{f"index{index}": [*SMOKE, "--followup-index", str(index)] for index in (335, 375, 395, 415, 498)},
}
for _name, _options in UNCHANGED.items():
    for _harness in ("old", "new"):
        RUNS[f"p1_{_name}_{_harness}"] = (_harness, _options)
#: P2: the control's index, a fixed-width index, then new indices of the same seed. The first ones, with 561, are
#: those of the GPU trial.
SMOKE_GROUPS = ((315, 498, 519, 525, 531, 537, 543, 549, 555), (316, 499, 561, 520, 556))
for _group in SMOKE_GROUPS:
    for _index in _group:
        RUNS[f"p2_index{_index}"] = ("new", [*SMOKE, "--followup-index", str(_index)])
#: Parts of ``procedure_compare.UNIT_PARTS``.
UNIT_PARTS = ("arguments", "replay", "late", "early", "installs", "faults-replay", "faults-images", "faults-installs",
              "faults-state")
for _part in UNIT_PARTS:
    RUNS[f"unit_{_part}"] = ("unit", ["--unit-part", _part])

#: Array tasks: runs compared with each other share a task.
TASKS: list[list[str]] = [
    *[[f"p1_{name}_old", f"p1_{name}_new"] for name in UNCHANGED],
    *[[f"p2_index{index}" for index in group] for group in SMOKE_GROUPS],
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
        command = [sys.executable, "-u", str(CHECKS / "procedure_compare.py"), *run_arguments,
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
    parser.add_argument("--old-harness", required=True, help="cifar_growth.py of commit b5621227")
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
