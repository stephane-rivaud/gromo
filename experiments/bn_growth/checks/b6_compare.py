"""CPU checks of the B6 harness changes: the comparisons.

Reads the outputs of ``b6_runs.py`` (one folder per check run) and prints PASS
or FAIL per check, then the count. Exit code 0 only if every check passes.

Usage::

    PYTHONPATH=src python experiments/bn_growth/checks/b6_compare.py <runs dir> <old harness>

``<old harness>`` is ``cifar_growth.py`` of commit dd706ff (for the
configuration check).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

HARNESS = Path(__file__).resolve().parent.parent / "cifar_growth.py"
VOLATILE = {"seconds", "peak_memory_gib", "peak_memory_train_gib", "environment", "config", "run"}
#: Written into the search record after the install, for the layer actually grown.
POST_INSTALL = frozenset({"chosen_installed_minus_search_eval", "chosen_installed_minus_search_train"})
HELD_OUT_KEYS = ("held_out_loss_before_eval", "held_out_loss_before_train", "held_out_loss_best_eval",
                 "held_out_loss_best_train_installed", "held_out_images")
OUT = Path(".")
OLD = Path(".")
results: list[tuple[str, bool]] = []


def load(name: str) -> dict:
    """The JSON of one check run."""
    files = list((OUT / name).glob("*.json"))
    assert len(files) == 1, (name, files)
    return json.loads(files[0].read_text())


def diffs(old, new, path="", ignore=frozenset()):
    """Paths where ``new`` does not reproduce ``old`` (keys of old only)."""
    out = []
    if isinstance(old, dict):
        if not isinstance(new, dict):
            return [path]
        for key, value in old.items():
            if key in VOLATILE or key in ignore:
                continue
            if key not in new:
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


def check(name: str, ok: bool, detail: str = "") -> None:
    """Record and print one check."""
    results.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""))


def module(path: Path, name: str):
    """Import a harness file as a module."""
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def expected_choice(search: dict, mode: str) -> tuple[int | None, list]:
    """Recompute the by-drop choice from the search record (independent of the harness)."""
    before = search[f"loss_before_{mode}"]
    after = search["loss_best_train_installed"] if mode == "train" else search["loss_best_eval"]
    drops = [None if a is None or not math.isfinite(a) else before - a for a in after]
    best, best_drop = None, None
    for index, (amplitude, drop) in enumerate(zip(search["best_amplitude"], drops)):
        if amplitude > 0 and drop is not None and (best_drop is None or drop > best_drop):
            best, best_drop = index, drop
    return best, drops


def k1_k2() -> None:
    """Default flags and the search reproduce dd706ff; the held-out search changes nothing else."""
    for pair in ("v3adam", "basesgd"):
        old, new = load(f"k1_{pair}_old"), load(f"k1_{pair}_new")
        d = diffs(old, new)
        check(f"K1 default flags reproduce dd706ff ({pair})", not d, "; ".join(d[:5]))
        check(f"K1 no new top-level keys ({pair})", set(new) <= set(old), str(set(new) - set(old)))
        old_ls, new_ls = load(f"k2_{pair}_old_lsall"), load(f"k2_{pair}_new_lsall")
        d = diffs(old_ls, new_ls) + diffs(new_ls, old_ls)
        check(f"K2 --line-search-all reproduces dd706ff, search record included ({pair})", not d, "; ".join(d[:5]))
        held = load(f"k2_{pair}_new_heldout")
        d = diffs(old_ls, held)
        check(f"K2 the held-out search changes nothing else over the whole run ({pair})", not d, "; ".join(d[:5]))
        problems = []
        for event, g in enumerate(held["growth"]):
            s = g["line_search_all"]
            n = len(s["curves"])
            if any(k not in s for k in HELD_OUT_KEYS):
                problems.append(f"e{event} keys missing")
                continue
            if s["held_out_images"] != 2 * 32:
                problems.append(f"e{event} images {s['held_out_images']}")
            if len(s["held_out_loss_best_eval"]) != n or len(s["held_out_loss_best_train_installed"]) != n:
                problems.append(f"e{event} lengths")
            values = [s["held_out_loss_before_eval"], s["held_out_loss_before_train"],
                      *s["held_out_loss_best_eval"], *s["held_out_loss_best_train_installed"]]
            if not all(isinstance(v, float) and math.isfinite(v) for v in values):
                problems.append(f"e{event} non-finite")
            if s["held_out_loss_before_eval"] == s["loss_before_eval"]:
                problems.append(f"e{event} held-out loss equals the scoring loss")
            moved = [i for i in range(n) if s["best_amplitude"][i] > 0
                     and s["held_out_loss_best_eval"][i] == s["held_out_loss_before_eval"]]
            if moved:
                problems.append(f"e{event} held-out loss at s* > 0 equals the loss before growth for {moved}")
        check(f"K2 held-out values present, finite, on other images ({pair})", not problems,
              "; ".join(problems[:5]) or f"{len(held['growth'])} events")


def k3() -> None:
    """Selection by drop follows its rule and equals its score twin until the choices differ."""
    for variant in ("v3", "base"):
        twin = load(f"k3_{variant}_score")
        for mode in ("train", "eval"):
            name = f"k3_{variant}_{mode}"
            run = load(name)
            check(f"K3 run finished ({name})", run["status"] == "done", run["status"])
            wrong, gaps, moved = [], [], 0
            for event, g in enumerate(run["growth"]):
                sel = g.get("selection")
                expected, drops = expected_choice(g["line_search_all"], mode)
                if sel is None or sel["selected_by"] != f"drop-{mode}" or sel["drops"] != drops:
                    wrong.append(f"e{event} selection record {sel and sel['selected_by']}")
                if g["layer_index"] != expected or g["forced"]:
                    wrong.append(f"e{event} grew {g['layer_index']} expected {expected} forced {g['forced']}")
                improvements = g["first_order_improvements"]
                if g["free_choice_index"] != max(range(len(improvements)), key=improvements.__getitem__):
                    wrong.append(f"e{event} free choice")
                moved += g["layer_index"] != g["free_choice_index"]
                if not g["rejected"]:
                    s = g["line_search_all"]
                    gaps += [abs(s["chosen_installed_minus_search_eval"]), abs(s["chosen_installed_minus_search_train"])]
            check(f"K3 the grown layer is the largest drop with s* > 0, lowest index on ties ({name})", not wrong,
                  "; ".join(wrong[:5]) or f"{len(run['growth'])} events, {moved} differ from TINY's choice")
            check(f"K3 installed losses match the search within 1e-5 ({name})", gaps and max(gaps) < 1e-5,
                  f"max {max(gaps):.2e}" if gaps else "no events")
            regrowths = sum(1 for g in run["growth"] if g.get("channel_range") and g["channel_range"][0] > 0)
            check(f"K3 at least one regrowth ({name})", regrowths >= 1, f"{regrowths} regrowths")
            first = next((e for e, (a, b) in enumerate(zip(twin["growth"], run["growth"]))
                          if a["layer_index"] != b["layer_index"]), None)
            if first is None:
                d = diffs(twin, run)
                detail = "choices never differ; whole run compared"
            else:
                epoch_ignore = frozenset({"parameters_after_growth"})
                d = diffs({"epochs": twin["epochs"][:first], "growth": twin["growth"][:first]},
                          {"epochs": run["epochs"][:first], "growth": run["growth"][:first]})
                d += diffs(twin["epochs"][first], run["epochs"][first], f"/epochs[{first}]", epoch_ignore)
                keys = ("line_search_all", "first_order_improvements", "free_choice_index",
                        "parameter_update_decreases", "new_neuron_improvements")
                d += diffs({k: twin["growth"][first][k] for k in keys},
                           {k: run["growth"][first][k] for k in keys}, f"/growth[{first}]", POST_INSTALL)
                detail = f"first different choice at event {first}"
            check(f"K3 equal to the score twin until the choices differ ({name})", not d,
                  "; ".join(d[:5]) or detail)


def k4() -> None:
    """With no eligible candidate, TINY's choice is kept and rejected."""
    run = load("k4_fallback")
    bad = [e for e, g in enumerate(run["growth"])
           if not (g["rejected"] and not g["forced"] and g["layer_index"] == g["free_choice_index"]
                   and g.get("selection", {}).get("selected_by") == "score-fallback"
                   and g["selection"]["eligible"] == [])]
    check("K4 fallback: every event keeps TINY's choice, is rejected, records the fallback",
          run["status"] == "done" and run["growth"] and not bad,
          f"status {run['status']}, {len(run['growth'])} events, bad {bad}")


def k5() -> None:
    """The B6 indices run end to end."""
    for index in (159, 162, 165, 168, 171, 172, 173, 174):
        directory = OUT / f"k5_index{index}"
        files = list(directory.glob("*.json")) if directory.exists() else []
        run = json.loads(files[0].read_text()) if files else {}
        expected = "stopped" if index >= 171 else "done"
        selected = {g.get("selection", {}).get("selected_by") for g in run.get("growth", [])}
        held = all("held_out_loss_best_eval" in g["line_search_all"] for g in run.get("growth", []))
        ok = run.get("status") == expected and run.get("growth") and len(selected) == 1 and None not in selected and held
        log_path = directory / "log.txt"
        log = log_path.read_text().strip().splitlines() if log_path.exists() else ["missing"]
        check(f"K5 index {index} end to end ({files[0].stem if files else '-'})", ok,
              f"status {run.get('status')}, selected_by {selected}, held-out {held}"
              + ("" if ok else " | " + (log[-1] if log else "")))


def k6() -> None:
    """Arguments, configurations, names and the choice rule, without running."""
    new, old = module(HARNESS, "new_harness"), module(OLD, "old_harness")
    old_cfgs, new_cfgs = old.followup_configurations(), new.followup_configurations()
    unchanged = all({k: v for k, v in n.items() if k not in ("select_by", "held_out_search")} == o
                    and n["select_by"] == "score" and n["held_out_search"] is False
                    for o, n in zip(old_cfgs, new_cfgs))
    check("K6 indices 0-158 unchanged, new keys at their defaults",
          len(old_cfgs) == 159 and len(new_cfgs) == 175 and unchanged, f"{len(old_cfgs)} -> {len(new_cfgs)}")
    names = [new.run_name(new.parse_arguments(["--followup-index", str(i)])) for i in range(len(new_cfgs))]
    dups = sorted({n for n in names if names.count(n) > 1})
    check("K6 run names unique (only index 41 repeats 25)", dups == ["resnet18_sgd_baseline_eval_seed0"], str(dups))
    b6 = [new.parse_arguments(["--followup-index", str(i)]) for i in range(159, 175)]
    modes = [a.select_by for a in b6]
    ok = (modes == ["drop-train"] * 6 + ["drop-eval"] * 6 + ["drop-train"] * 2 + ["drop-eval"] * 2
          and all(a.held_out_search and a.line_search_all and a.optimizer == "adam" and a.scoring == "eval"
                  and a.force_layers is None and a.force_from_run is None for a in b6)
          and [a.stop_after_epoch for a in b6] == [None] * 12 + [2] * 4)
    check("K6 indices 159-174 configured as designed", ok, str(modes))
    refused = []
    for argv in (["--select-by", "drop-train"], ["--select-by", "drop-eval", "--line-search-all", "--force-layers", "0"],
                 ["--select-by", "drop-eval", "--line-search-all", "--force-from-run", "resnet18_adam_V3_eval_seed0"],
                 ["--select-by", "drop-train", "--line-search-all", "--variant", "V2"], ["--held-out-search"]):
        try:
            new.parse_arguments(argv)
        except SystemExit:
            refused.append(True)
        else:
            refused.append(False)
    turned_on = new.parse_arguments(["--select-by", "drop-eval", "--line-search-all"]).held_out_search
    check("K6 invalid combinations refused; drop-* turns on the held-out search", all(refused) and turned_on,
          str(refused))
    search = {"loss_before_eval": 1.0, "loss_before_train": 2.0, "best_amplitude": [1, 1, 1, 0, 1],
              "loss_best_eval": [0.9, 0.8, 0.8, 0.5, float("nan")],
              "loss_best_train_installed": [2.1, 2.05, None, 1.5, 2.2]}
    cases = [(new.choose_by_drop(search, "drop-eval")[0], 1),   # tie 1/2: lowest; s*=0 and NaN excluded
             (new.choose_by_drop(search, "drop-train")[0], 1),  # negative drops allowed; None excluded
             (new.choose_by_drop({**search, "best_amplitude": [0] * 5}, "drop-train")[0], None)]
    check("K6 choice rule: ties to the lowest index, negative drops allowed, s* = 0 / None / NaN excluded, fallback",
          all(a == b for a, b in cases), str(cases))


def main() -> int:
    """Run every comparison on the given runs directory.

    Returns
    -------
    int
        0 if every check passed, else 1
    """
    global OUT, OLD
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs_dir")
    parser.add_argument("old_harness")
    parsed = parser.parse_args()
    OUT, OLD = Path(parsed.runs_dir), Path(parsed.old_harness)
    for function in (k1_k2, k3, k4, k5, k6):
        try:
            function()
        except Exception as error:  # report and continue
            check(function.__name__ + " raised", False, f"{type(error).__name__}: {error}")
    passed = sum(ok for _name, ok in results)
    print(f"\n{passed}/{len(results)} checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
