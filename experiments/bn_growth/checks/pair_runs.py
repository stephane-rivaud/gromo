"""CPU checks of the pair install (``--pair-install`` and the other pair options): the runs.

Each check runs the harness (and, for the bit-identity checks, the harness of
commit 569fdc9) on a small CPU schedule. Runs that are compared with each other
form one task, run in parallel in one process tree, so that they share a CPU
model and a thread count (CPU results are only bit-identical under both).
``pair_compare.py`` reads the outputs.

On margaret: ``run_pair_checks.sbatch`` (one array task per ``TASKS`` entry).
Locally::

    PYTHONPATH=src python experiments/bn_growth/checks/pair_runs.py --task-index 0 \\
        --output-dir /tmp/pair-checks --old-harness /tmp/cifar_growth_569fdc9.py --data-root dataset
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


HARNESS = Path(__file__).resolve().parent.parent / "cifar_growth.py"
#: A short amplitude grid: the checks compare runs, whatever the grid.
SMALL = [
    "--device", "cpu", "--epochs", "5", "--growth-every", "1", "--last-growth-epoch", "4",
    "--batch-size", "32", "--limit-train-batches", "10", "--limit-test-batches", "2",
    "--stats-batches", "2", "--scoring-batches", "2", "--scoring-batch-size", "32",
    "--max-added-neurons", "4", "--eval-batch-size", "100", "--amplitudes", "0,0.25,0.5,1,2,4",
    "--ablation-recalibration-batches", "2",
]
#: 10 growth events over 8 layers: at least 2 regrowths unless events are rejected.
LONG = [*SMALL, "--epochs", "11", "--last-growth-epoch", "10"]
SEARCHED = ["--line-search-all", "--zero-width-bn-fix"]
HELD_OUT = [*SEARCHED, "--held-out-search"]
#: The all-candidate search, which stage PB runs without.
SEARCH_FLAGS = ("--line-search-all", "--held-out-search")
BASELINE_SGD = ["--optimizer", "sgd", "--variant", "baseline"]
GF1 = ["--variant", "V3", "--identity-gain-floor", "1"]
OPTIMIZERS = ("sgd", "adam")
#: --pair-search-all with the installed cap at the searched one, or at half of it.
PAIR_SEARCH = ["--pair-search-all", "--pair-search-cap", "4"]

#: Check runs: name -> (harness: "old" or "new", arguments).
RUNS: dict[str, tuple[str, list[str]]] = {}
# P1: without the pair options the harness reproduces 569fdc9.
OLD_OPTIONS = {
    "signs": [*BASELINE_SGD, *SEARCHED, "--sign-rule", "svd", "--sign-search-all"],
    "majority": ["--optimizer", "adam", *GF1, *SEARCHED, "--sign-rule", "majority-active"],
    "drop": ["--optimizer", "adam", *GF1, *HELD_OUT, "--select-by", "drop-train", "--keep-optimizer-state",
             "--protect-regrowth-fanout", "0.5", "--final-ablation"],
}
for _name, _options in OLD_OPTIONS.items():
    for _harness in ("old", "new"):
        RUNS[f"p1_{_name}_{_harness}"] = (_harness, [*SMALL, *_options])
# P2: the records, the pattern searches and the all-candidate search change nothing else.
INSTALLS = {"single": ["--max-added-neurons", "4"], "pairs": ["--max-added-neurons", "2", "--pair-install"]}
for _optimizer in OPTIMIZERS:
    for _install, _options in INSTALLS.items():
        _base = [*SMALL, "--optimizer", _optimizer, *GF1, *HELD_OUT, *_options]
        if _install == "single":
            RUNS[f"p2_{_optimizer}_{_install}_plain"] = ("new", _base)
        RUNS[f"p2_{_optimizer}_{_install}_records"] = ("new", [*_base, "--pair-records"])
        RUNS[f"p2_{_optimizer}_{_install}_unsearched"] = (
            "new", [*(option for option in _base if option not in SEARCH_FLAGS), "--pair-records"]
        )
        RUNS[f"p2_{_optimizer}_{_install}_search"] = ("new", [*_base, *PAIR_SEARCH])
# P3: ten events of each install at the same cap, with the final ablation.
for _optimizer in OPTIMIZERS:
    for _install, _options in (("single", []), ("pairs", ["--pair-install"]),
                               ("half", ["--pair-install", "--pair-control-half"])):
        RUNS[f"p3_{_optimizer}_{_install}"] = (
            "new", [*LONG, "--optimizer", _optimizer, *GF1, *HELD_OUT, "--pair-records", "--final-ablation", *_options]
        )
#: P5: end to end with --smoke: seed 0 of every cell of stages PA and PB (both designs).
SMOKE_INDICES = (251, 261, 271, 281, 291, 297, 303, 309, 315, 335, 355)
for _index in SMOKE_INDICES:
    RUNS[f"p5_index{_index}"] = ("new", ["--device", "cpu", "--smoke", "--followup-index", str(_index),
                                         "--eval-batch-size", "100", "--ablation-recalibration-batches", "2"])

#: Array tasks: runs compared with each other share a task.
TASKS: list[list[str]] = [
    *[[f"p1_{name}_old", f"p1_{name}_new"] for name in OLD_OPTIONS],
    *[[name for name in RUNS if name.startswith(f"p2_{optimizer}_")] for optimizer in OPTIMIZERS],
    *[[f"p3_{optimizer}_{install}" for install in ("single", "pairs", "half")] for optimizer in OPTIMIZERS],
    *[[f"p5_index{index}"] for index in SMOKE_INDICES],
]
assert sorted(name for task in TASKS for name in task) == sorted(RUNS), "every run in exactly one task"


def run_one(name: str, arguments: argparse.Namespace, threads: int) -> int:
    """Run one check in a subprocess; its JSON and log go to ``<output-dir>/<name>/``.

    Returns
    -------
    int
        exit code of the harness
    """
    harness, run_arguments = RUNS[name]
    script = str(HARNESS) if harness == "new" else arguments.old_harness
    output = Path(arguments.output_dir) / name
    output.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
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
    parser.add_argument("--old-harness", required=True, help="cifar_growth.py of commit 569fdc9")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--cpus", type=int, default=12, help="threads shared by the runs")
    arguments = parser.parse_args()
    names = arguments.runs if arguments.runs else TASKS[arguments.task_index]
    if any(RUNS[name][0] == "old" for name in names) and not Path(arguments.old_harness).exists():
        raise FileNotFoundError(arguments.old_harness)
    threads = max(1, arguments.cpus // len(names))
    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        codes = list(pool.map(lambda name: run_one(name, arguments, threads), names))
    for name, code in zip(names, codes):
        print(f"{name} exit {code}", flush=True)
    return 0 if all(code == 0 for code in codes) else 1


if __name__ == "__main__":
    sys.exit(main())
