"""B6 GPU precheck: the by-drop runs stopped after epoch 2 (indices 171-174)
against the round-4 probes that share their first two epochs and event 0's
search (index 93: Adam V3 forced, and index 72: the Adam baseline, seed 0).

Usage::

    python experiments/bn_growth/checks/b6_precheck_compare.py <precheck results dir> <probe results dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

VOLATILE = {"seconds", "peak_memory_gib", "peak_memory_train_gib", "environment", "config", "run"}
PAIRS = {
    "resnet18_adam_V3_eval_seed0_lsall_seldrop-train_stop2": "resnet18_adam_V3_eval_seed0_forced_lsall_stop8",
    "resnet18_adam_baseline_eval_seed0_lsall_seldrop-train_stop2": "resnet18_adam_baseline_eval_seed0_lsall_stop2",
    "resnet18_adam_V3_eval_seed0_lsall_seldrop-eval_stop2": "resnet18_adam_V3_eval_seed0_forced_lsall_stop8",
    "resnet18_adam_baseline_eval_seed0_lsall_seldrop-eval_stop2": "resnet18_adam_baseline_eval_seed0_lsall_stop2",
}
#: Written into the search record after the install, for the layer actually grown.
POST_INSTALL = frozenset({"chosen_installed_minus_search_eval", "chosen_installed_minus_search_train"})
NAMES = ["S0B0", "S1B0", "S2B0", "S3B0", "S0B1", "S1B1", "S2B1", "S3B1"]


def diffs(old, new, path="", ignore=frozenset()):
    """Paths where ``new`` does not reproduce ``old`` (keys of old only)."""
    out = []
    if isinstance(old, dict):
        for key, value in old.items():
            if key in VOLATILE or key in ignore:
                continue
            if not isinstance(new, dict) or key not in new:
                out.append(f"{path}/{key} missing")
                continue
            out += diffs(value, new[key], f"{path}/{key}", ignore)
        return out
    if isinstance(old, list):
        if not isinstance(new, list) or len(old) != len(new):
            return [f"{path} length"]
        for i, (a, b) in enumerate(zip(old, new)):
            out += diffs(a, b, f"{path}[{i}]", ignore)
        return out
    return [] if old == new else [f"{path}: {old!r} != {new!r}"]


def main() -> int:
    """Compare each precheck run with its probe; print the event-0 choices.

    Returns
    -------
    int
        0 if every comparison passed, else 1
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("precheck_dir")
    parser.add_argument("probe_dir")
    arguments = parser.parse_args()
    failures = 0
    for name, probe_name in PAIRS.items():
        path = Path(arguments.precheck_dir) / f"{name}.json"
        run = json.loads(path.read_text())
        probe = json.loads((Path(arguments.probe_dir) / f"{probe_name}.json").read_text())
        g, p = run["growth"][0], probe["growth"][0]
        d = diffs(probe["epochs"][0], run["epochs"][0], "/epochs[0]")
        d += diffs(probe["epochs"][1], run["epochs"][1], "/epochs[1]", frozenset({"parameters_after_growth"}))
        keys = ("line_search_all", "first_order_improvements", "free_choice_index",
                "parameter_update_decreases", "new_neuron_improvements")
        ignore = frozenset() if g["layer_index"] == p["layer_index"] else POST_INSTALL
        d += diffs({k: p[k] for k in keys}, {k: g[k] for k in keys}, "/growth[0]", ignore)
        s = g["line_search_all"]
        gaps = (s["chosen_installed_minus_search_eval"], s["chosen_installed_minus_search_train"])
        ok = run["status"] == "stopped" and not d and max(abs(x) for x in gaps) < 1e-5
        failures += not ok
        sel = g["selection"]
        drops = ", ".join(f"{NAMES[i]} {x:.4f}" for i, x in enumerate(sel["drops"]))
        print(f"{'PASS' if ok else 'FAIL'} {name} vs {probe_name}: status {run['status']}, "
              f"{len(d)} differences {d[:3]}, installed-search {gaps[0]:.1e}/{gaps[1]:.1e}, "
              f"gpu {run['environment'].get('gpu')}")
        print(f"     event 0: TINY {NAMES[g['free_choice_index']]}, grew {NAMES[g['layer_index']]} "
              f"({sel['selected_by']}); drops: {drops}")
    print(f"\n{len(PAIRS) - failures}/{len(PAIRS)} prechecks passed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
