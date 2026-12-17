"""CPU checks of the round-4 harness changes: the runs.

Each check runs the harness (and, for the bit-identity checks, the harness of
commit 7fec4ea) on a small CPU schedule. Runs that are compared with each other
form one task, run in parallel in one process tree, so that they share a CPU
model and a thread count (CPU results are only bit-identical under both).
``round4_compare.py`` reads the outputs.

On margaret: ``run_round4_checks.sbatch`` (one array task per ``TASKS`` entry).
Locally::

    PYTHONPATH=src python experiments/bn_growth/checks/round4_runs.py --task-index 0 \\
        --output-dir /tmp/r4-checks --old-harness /tmp/cifar_growth_7fec4ea.py \\
        --data-root dataset --force-source-dir <dir with resnet18_adam_V3_eval_seed*.json>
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
#: Amplitudes up to 2 keep CPU first-install gains below 1, so floors of 1 bind
#: (with the full grid, CPU first installs choose s* = 16 and gains of 2.5-3.8).
CAPPED = ["--amplitudes", "0,0.0625,0.125,0.25,0.5,1,2"]
V3_ADAM = ["--optimizer", "adam", "--variant", "V3"]
BASE_SGD = ["--optimizer", "sgd", "--variant", "baseline"]
KEEP_RGF = V3_ADAM + ["--keep-optimizer-state", "--identity-gain-floor", "0.2",
                      "--gain-floor-scope", "regrowth", "--force-layers", "0,0,1,0"]
ABLATION = ["--final-ablation", "--ablation-recalibration-batches", "3"]

#: Check runs: name -> (harness: "old" or "new", arguments).
RUNS: dict[str, tuple[str, list[str]]] = {
    # C1: default flags reproduce 7fec4ea.
    "c1_v3adam_old": ("old", SMALL + V3_ADAM),
    "c1_v3adam_new": ("new", SMALL + V3_ADAM),
    "c1_basesgd_old": ("old", SMALL + BASE_SGD),
    "c1_basesgd_new": ("new", SMALL + BASE_SGD),
    "c1_keeprgf_old": ("old", SMALL + KEEP_RGF),
    "c1_keeprgf_new": ("new", SMALL + KEEP_RGF),
    # C2: the all-candidate line search changes nothing else.
    "c2_v3adam_lsall": ("new", SMALL + V3_ADAM + ["--line-search-all"]),
    "c2_basesgd_lsall": ("new", SMALL + BASE_SGD + ["--line-search-all"]),
    # C3: AdamW with decay 0 is Adam; decay 0.25 differs.
    "c3_adamw0": ("new", SMALL + ["--optimizer", "adamw", "--adamw-weight-decay", "0", "--variant", "V3"]),
    "c3_adamw025": ("new", SMALL + ["--optimizer", "adamw", "--adamw-weight-decay", "0.25", "--variant", "V3"]),
    # C4: a stopped run is a prefix.
    "c4_stop3": ("new", SMALL + V3_ADAM + ["--stop-after-epoch", "3"]),
    # C5: protection (tau 10 protects every regrowth channel) against its control.
    "c5_control": ("new", SMALL + V3_ADAM + ["--keep-optimizer-state", "--force-layers", "0,0,0,0,0"]),
    "c5_protect": ("new", SMALL + V3_ADAM + ["--keep-optimizer-state", "--force-layers", "0,0,0,0,0",
                                             "--protect-regrowth-fanout", "10"]),
    # C6: floor on first installs only, two blocks.
    "c6_first": ("new", SMALL + V3_ADAM + ["--identity-gain-floor", "1", "--gain-floor-scope", "first",
                                           "--force-layers", "0,0,1,1,0"] + CAPPED),
    # C7: final ablation with tiny, floored and baseline regrowths.
    "c7_ablation_v3": ("new", SMALL + V3_ADAM + ["--identity-gain-floor", "1", "--gain-floor-scope", "first",
                                                 "--force-layers", "0,0,1,0,1"] + ABLATION + CAPPED),
    "c7_ablation_rgf1": ("new", SMALL + V3_ADAM + ["--identity-gain-floor", "1", "--gain-floor-scope", "regrowth",
                                                   "--force-layers", "0,0,1,0,1"] + ABLATION + CAPPED),
    "c7_ablation_base": ("new", SMALL + BASE_SGD + ["--force-layers", "0,0,1,0,1"] + ABLATION),
}
#: C8: round-4 follow-up indices end to end with --smoke (one per kind of arm).
SMOKE_INDICES = (72, 75, 84, 90, 93, 99, 102, 108, 117, 129, 132, 135, 138, 141, 144, 147, 150)
for _index in SMOKE_INDICES:
    RUNS[f"c8_index{_index}"] = ("new", ["--device", "cpu", "--smoke", "--followup-index", str(_index),
                                         "--eval-batch-size", "100", "--ablation-recalibration-batches", "3"])

#: Array tasks: runs compared with each other share a task.
TASKS: list[list[str]] = [
    ["c1_v3adam_old", "c1_v3adam_new", "c2_v3adam_lsall", "c3_adamw0", "c3_adamw025", "c4_stop3"],
    ["c1_basesgd_old", "c1_basesgd_new", "c2_basesgd_lsall"],
    ["c1_keeprgf_old", "c1_keeprgf_new"],
    ["c5_control", "c5_protect"],
    ["c6_first"],
    ["c7_ablation_v3"],
    ["c7_ablation_rgf1"],
    ["c7_ablation_base"],
    *[[f"c8_index{index}"] for index in SMOKE_INDICES],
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
    if name.startswith("c8_"):
        command += ["--force-source-dir", arguments.force_source_dir]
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
    parser.add_argument("--old-harness", required=True, help="cifar_growth.py of commit 7fec4ea")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--force-source-dir", required=True,
                        help="directory holding finished resnet18_adam_V3_eval_seed{0,1,2}.json")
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
