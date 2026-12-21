"""CPU checks of the sign rule (``--sign-rule``): the runs.

Each check runs the harness (and, for the bit-identity checks, the harness of
commit d0159d3) on a small CPU schedule. Runs that are compared with each other
form one task, run in parallel in one process tree, so that they share a CPU
model and a thread count (CPU results are only bit-identical under both).
``sign_compare.py`` reads the outputs.

On margaret: ``run_sign_checks.sbatch`` (one array task per ``TASKS`` entry).
Locally::

    PYTHONPATH=src python experiments/bn_growth/checks/sign_runs.py --task-index 0 \\
        --output-dir /tmp/sign-checks --old-harness /tmp/cifar_growth_d0159d3.py --data-root dataset
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HARNESS = Path(__file__).resolve().parent.parent / "cifar_growth.py"
SMALL = [
    "--device", "cpu", "--epochs", "6", "--growth-every", "1", "--last-growth-epoch", "5",
    "--batch-size", "32", "--limit-train-batches", "6", "--limit-test-batches", "2",
    "--stats-batches", "2", "--scoring-batches", "2", "--scoring-batch-size", "32",
    "--max-added-neurons", "4", "--eval-batch-size", "100",
]
#: 12 growth events over 8 layers: at least 4 regrowths unless events are rejected.
LONG = SMALL + ["--epochs", "13", "--last-growth-epoch", "12"]
BASE_SGD = ["--optimizer", "sgd", "--variant", "baseline"]
GF1_ADAM = ["--optimizer", "adam", "--variant", "V3", "--identity-gain-floor", "1"]
#: The settings of follow-up indices 175-250 besides the install and the optimizer.
SIGNED = ["--line-search-all", "--zero-width-bn-fix"]
PAIRS = {"basesgd": BASE_SGD, "gf1adam": GF1_ADAM}
RULES = ("svd", "majority-active", "minority-active")

#: Check runs: name -> (harness: "old" or "new", arguments).
RUNS: dict[str, tuple[str, list[str]]] = {}
for _pair, _install in PAIRS.items():
    # S1: without --sign-rule the harness reproduces d0159d3; --sign-rule svd
    # adds its record and changes nothing else.
    RUNS[f"s1_{_pair}_old"] = ("old", SMALL + _install + SIGNED)
    RUNS[f"s1_{_pair}_new"] = ("new", SMALL + _install + SIGNED)
    RUNS[f"s1_{_pair}_svd"] = ("new", SMALL + _install + SIGNED + ["--sign-rule", "svd"])
    # S2: the three rules over 12 events, regrowths included. S5: the svd run
    # again with the search under the other two rules (--sign-search-all).
    for _rule in RULES:
        RUNS[f"s2_{_pair}_{_rule}"] = ("new", LONG + _install + SIGNED + ["--sign-rule", _rule])
    RUNS[f"s2_{_pair}_svd-search"] = ("new", LONG + _install + SIGNED
                                      + ["--sign-rule", "svd", "--sign-search-all"])
#: S3: end to end with --smoke: seed 0 of every (optimizer, install) of stage A
#: (indices 175-214), and of every (install, rule) of stage B (215-250).
SMOKE_INDICES = (175, 185, 195, 205, 215, 221, 227, 233, 239, 245)
for _index in SMOKE_INDICES:
    RUNS[f"s3_index{_index}"] = ("new", ["--device", "cpu", "--smoke", "--followup-index", str(_index),
                                         "--eval-batch-size", "100"])

#: Array tasks: runs compared with each other share a task.
TASKS: list[list[str]] = [
    *[[f"s1_{pair}_old", f"s1_{pair}_new", f"s1_{pair}_svd"] for pair in PAIRS],
    *[[*(f"s2_{pair}_{rule}" for rule in RULES), f"s2_{pair}_svd-search"] for pair in PAIRS],
    *[[f"s3_index{index}"] for index in SMOKE_INDICES],
]
assert sorted(name for task in TASKS for name in task) == sorted(RUNS), "every run in exactly one task"


def run_one(name: str, arguments: argparse.Namespace) -> int:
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
    environment = dict(os.environ, OMP_NUM_THREADS=str(arguments.threads),
                       MKL_NUM_THREADS=str(arguments.threads))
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
    parser.add_argument("--old-harness", required=True, help="cifar_growth.py of commit d0159d3")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--threads", type=int, default=2, help="threads per run")
    parser.add_argument("--workers", type=int, default=None, help="runs at a time (default: all)")
    arguments = parser.parse_args()
    names = arguments.runs if arguments.runs else TASKS[arguments.task_index]
    if any(RUNS[name][0] == "old" for name in names) and not Path(arguments.old_harness).exists():
        raise FileNotFoundError(arguments.old_harness)
    with ThreadPoolExecutor(max_workers=arguments.workers or len(names)) as pool:
        codes = list(pool.map(lambda name: run_one(name, arguments), names))
    for name, code in zip(names, codes):
        print(f"{name} exit {code}", flush=True)
    return 0 if all(code == 0 for code in codes) else 1


if __name__ == "__main__":
    sys.exit(main())
