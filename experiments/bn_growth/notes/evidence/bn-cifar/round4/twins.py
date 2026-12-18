"""Round 4: check that each probe reproduces the earlier run it shares a prefix with.

Same GPU model and deterministic cuDNN give bit-identical runs, so twins must agree
exactly on every epoch record and growth record up to the point where their
configurations first differ. Timings, memory peaks, the ``forced`` flag and the
keys added in round 4 are ignored.

Usage: python twins.py <round-4 results dir> [<more round-4 results dirs>...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

EVIDENCE = Path("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar")
ROUND2 = EVIDENCE / "followup/results"
ROUND3 = EVIDENCE / "round3/results"
IGNORED = {"seconds", "peak_memory_gib", "peak_memory_train_gib", "forced", "line_search_all",
           "channels_after_growth", "protection"}


def find(directories: list[Path], name: str) -> Path | None:
    """Return the first ``<name>.json`` among the directories, or None."""
    for directory in directories:
        path = directory / f"{name}.json"
        if path.exists():
            return path
    return None


NEWER_KEYS: set[str] = set()


def first_difference(a, b, path: str = "") -> str | None:
    """Return the path of the first difference between two JSON values, or None.

    ``a`` is the round-4 run and ``b`` its (possibly older) twin: a key only in ``a``
    is a field added since, recorded in NEWER_KEYS; a key only in ``b`` is a difference.
    """
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if key in IGNORED:
                continue
            if key not in a:
                return f"{path}.{key} missing in the round-4 run"
            if key not in b:
                NEWER_KEYS.add(f"{path}.{key}".split("]")[-1])
                continue
            found = first_difference(a[key], b[key], f"{path}.{key}")
            if found:
                return found
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path} length {len(a)} != {len(b)}"
        for index, (x, y) in enumerate(zip(a, b)):
            found = first_difference(x, y, f"{path}[{index}]")
            if found:
                return found
        return None
    return None if a == b else f"{path}: {a!r} != {b!r}"


def compare(probe: dict, twin: dict, last_epoch: int, last_event_epoch: int) -> str | None:
    """Compare epochs up to ``last_epoch`` and growth events up to ``last_event_epoch``.

    For pairs whose floor configurations differ (label starting with "A2"), the
    ``gain_floor`` record (its scope label, or a record with nothing raised against
    none) is not compared; every loss, gain and weight statistic still is.
    """
    for key in ("initial_parameters", "initial_test"):
        found = first_difference(probe.get(key), twin.get(key), key)
        if found:
            return found
    epochs = [[e for e in run["epochs"] if e["epoch"] <= last_epoch] for run in (probe, twin)]
    events = [[g for g in run["growth"] if g["epoch"] <= last_event_epoch] for run in (probe, twin)]
    if len(epochs[0]) != last_epoch or len(epochs[1]) != last_epoch:
        return f"epoch count {len(epochs[0])}/{len(epochs[1])} < {last_epoch}"
    return first_difference(epochs[0], epochs[1], "epochs") or first_difference(events[0], events[1], "growth")


def pairs() -> list[tuple[str, str, str, int, int]]:
    """(label, probe name, twin name, last epoch, last event epoch) for every twin pair."""
    result = []
    for seed in range(3):
        base = f"resnet18_adam_V3_eval_seed{seed}"
        result += [
            ("A0 adam baseline vs round 2", f"resnet18_adam_baseline_eval_seed{seed}_lsall_stop2",
             f"resnet18_adam_baseline_eval_seed{seed}", 2, 2),
            ("A0 sgd baseline vs round 2", f"resnet18_sgd_baseline_eval_seed{seed}_lsall_stop2",
             f"resnet18_sgd_baseline_eval_seed{seed}", 2, 2),
            ("A1 adam V3 vs round 2", f"{base}_forced_lsall_stop8", base, 8, 8),
            ("A1 adam gf1 vs round 3", f"{base}_gf1_forced_lsall_stop8", f"{base}_gf1_replay-V3", 8, 8),
            ("A1 sgd V3 vs round 3", f"resnet18_sgd_V3_eval_seed{seed}_forced_lsall_stop8",
             f"resnet18_sgd_V3_eval_seed{seed}_replay-adam-V3", 8, 8),
            ("A3 adam keep vs round 3", f"{base}_keepopt_forced_lsall_stop8", f"{base}_keepopt_replay-V3", 8, 8),
            ("A3 adam keep protected vs control", f"{base}_keepopt_prot0.05_forced_lsall_stop8",
             f"{base}_keepopt_forced_lsall_stop8", 6, 4),
            ("A3 sgd protected vs A1 sgd V3", f"resnet18_sgd_V3_eval_seed{seed}_prot0.05_forced_lsall_stop8",
             f"resnet18_sgd_V3_eval_seed{seed}_forced_lsall_stop8", 6, 4),
            ("A2 fgf1 vs A1 gf1 (event 0)", f"{base}_fgf1_forced_lsall_stop8", f"{base}_gf1_forced_lsall_stop8", 4, 2),
            ("A2 rgf1 vs A1 V3 (event 0)", f"{base}_rgf1_forced_lsall_stop8", f"{base}_forced_lsall_stop8", 4, 2),
            ("B2 fgf1 vs A2 fgf1", f"{base}_fgf1_replay-V3_lsall", f"{base}_fgf1_forced_lsall_stop8", 8, 8),
            ("B2 rgf1 vs A2 rgf1", f"{base}_rgf1_replay-V3_lsall", f"{base}_rgf1_forced_lsall_stop8", 8, 8),
            ("B3 sgd gf1 vs A1 sgd gf1", f"resnet18_sgd_V3_eval_seed{seed}_gf1_replay-adam-V3_lsall",
             f"resnet18_sgd_V3_eval_seed{seed}_gf1_forced_lsall_stop8", 8, 8),
        ]
    return result


def main() -> int:
    """Print one line per twin pair; exit 1 if any available pair differs."""
    round4 = [Path(argument) for argument in sys.argv[1:]]
    directories = round4 + [ROUND2, ROUND3]
    failures = missing = 0
    for label, probe_name, twin_name, last_epoch, last_event_epoch in pairs():
        probe_path, twin_path = find(round4, probe_name), find(directories, twin_name)
        if probe_path is None or twin_path is None:
            missing += 1
            print(f"MISSING {label}: {probe_name if probe_path is None else twin_name}")
            continue
        probe, twin = json.loads(probe_path.read_text()), json.loads(twin_path.read_text())
        unfinished = [run["status"] for run in (probe, twin) if run.get("status") not in ("stopped", "done")]
        if unfinished:
            missing += 1
            print(f"PENDING {label}: {probe_name} ({', '.join(unfinished)})")
            continue
        extra = {"gain_floor"} if label.startswith("A2") else set()
        IGNORED.update(extra)
        try:
            difference = compare(probe, twin, last_epoch, last_event_epoch)
        finally:
            IGNORED.difference_update(extra)
        failures += difference is not None
        status = "SAME" if difference is None else "DIFF"
        print(f"{status} {label} | {probe_name} vs {twin_name} through epoch {last_epoch}"
              + (f" | {difference}" if difference else ""))
    print(f"\n{failures} differ, {missing} missing or pending")
    if NEWER_KEYS:
        print("keys only in the newer run (not compared):", ", ".join(sorted(NEWER_KEYS)))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
