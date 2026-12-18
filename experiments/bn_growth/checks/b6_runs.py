"""CPU checks of the B6 harness changes (``--select-by``, ``--held-out-search``): the runs.

Each check runs the harness (and, for the bit-identity checks, the harness of
commit dd706ff) on a small CPU schedule. Runs that are compared with each other
form one task, run in parallel in one process tree, so that they share a CPU
model and a thread count (CPU results are only bit-identical under both).
``b6_compare.py`` reads the outputs.

On margaret: ``run_b6_checks.sbatch`` (one array task per ``TASKS`` entry).
Locally::

    PYTHONPATH=src python experiments/bn_growth/checks/b6_runs.py --task-index 0 \\
        --output-dir /tmp/b6-checks --old-harness /tmp/cifar_growth_dd706ff.py --data-root dataset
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
V3_ADAM = ["--optimizer", "adam", "--variant", "V3"]
BASE_ADAM = ["--optimizer", "adam", "--variant", "baseline"]
BASE_SGD = ["--optimizer", "sgd", "--variant", "baseline"]
LSALL = ["--line-search-all"]
HELD_OUT = ["--line-search-all", "--held-out-search"]

#: Check runs: name -> (harness: "old" or "new", arguments).
RUNS: dict[str, tuple[str, list[str]]] = {
    # K1: default flags reproduce dd706ff. K2: the all-candidate search reproduces
    # dd706ff's, and the held-out search changes nothing else.
    "k1_v3adam_old": ("old", SMALL + V3_ADAM),
    "k1_v3adam_new": ("new", SMALL + V3_ADAM),
    "k2_v3adam_old_lsall": ("old", SMALL + V3_ADAM + LSALL),
    "k2_v3adam_new_lsall": ("new", SMALL + V3_ADAM + LSALL),
    "k2_v3adam_new_heldout": ("new", SMALL + V3_ADAM + HELD_OUT),
    "k1_basesgd_old": ("old", SMALL + BASE_SGD),
    "k1_basesgd_new": ("new", SMALL + BASE_SGD),
    "k2_basesgd_old_lsall": ("old", SMALL + BASE_SGD + LSALL),
    "k2_basesgd_new_lsall": ("new", SMALL + BASE_SGD + LSALL),
    "k2_basesgd_new_heldout": ("new", SMALL + BASE_SGD + HELD_OUT),
    # K3: selection by drop, against its score twin (same held-out search).
    "k3_v3_score": ("new", LONG + V3_ADAM + HELD_OUT),
    "k3_v3_train": ("new", LONG + V3_ADAM + LSALL + ["--select-by", "drop-train"]),
    "k3_v3_eval": ("new", LONG + V3_ADAM + LSALL + ["--select-by", "drop-eval"]),
    "k3_base_score": ("new", LONG + BASE_ADAM + HELD_OUT),
    "k3_base_train": ("new", LONG + BASE_ADAM + LSALL + ["--select-by", "drop-train"]),
    "k3_base_eval": ("new", LONG + BASE_ADAM + LSALL + ["--select-by", "drop-eval"]),
    # K4: no candidate with a positive amplitude: TINY's choice is kept and rejected.
    "k4_fallback": ("new", SMALL + V3_ADAM + LSALL + ["--select-by", "drop-train", "--amplitudes", "0"]),
}
#: K5: the B6 follow-up indices end to end with --smoke.
SMOKE_INDICES = (159, 162, 165, 168, 171, 172, 173, 174)
for _index in SMOKE_INDICES:
    RUNS[f"k5_index{_index}"] = ("new", ["--device", "cpu", "--smoke", "--followup-index", str(_index),
                                         "--eval-batch-size", "100"])

#: Array tasks: runs compared with each other share a task.
TASKS: list[list[str]] = [
    ["k1_v3adam_old", "k1_v3adam_new", "k2_v3adam_old_lsall", "k2_v3adam_new_lsall", "k2_v3adam_new_heldout"],
    ["k1_basesgd_old", "k1_basesgd_new", "k2_basesgd_old_lsall", "k2_basesgd_new_lsall", "k2_basesgd_new_heldout"],
    ["k3_v3_score", "k3_v3_train", "k3_v3_eval"],
    ["k3_base_score", "k3_base_train", "k3_base_eval"],
    ["k4_fallback"],
    *[[f"k5_index{index}"] for index in SMOKE_INDICES],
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
    parser.add_argument("--old-harness", required=True, help="cifar_growth.py of commit dd706ff")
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
