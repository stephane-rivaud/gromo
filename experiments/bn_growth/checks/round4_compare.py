"""CPU checks of the round-4 harness changes: the comparisons.

Reads the outputs of ``round4_runs.py`` (one folder per check run) and prints
PASS or FAIL per check, then the count. Exit code 0 only if every check passes.

Usage::

    python experiments/bn_growth/checks/round4_compare.py <runs dir>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

HARNESS = Path(__file__).resolve().parent.parent / "cifar_growth.py"
VOLATILE = {"seconds", "peak_memory_gib", "peak_memory_train_gib", "environment", "config", "run"}
NEW_KEYS = {"line_search_all", "channels_after_growth", "final_ablation", "stopped_after_epoch", "protection"}
OUT = Path(".")
results = []

def load(name):
    files = [f for f in (OUT / name).glob("*.json")]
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

def check(name, ok, detail=""):
    results.append((name, ok))
    print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""))

def c1():
    for pair in ("v3adam", "basesgd", "keeprgf"):
        old, new = load(f"c1_{pair}_old"), load(f"c1_{pair}_new")
        d = diffs(old, new)
        check(f"C1 old == new, default flags ({pair})", not d, "; ".join(d[:5]))
        extra = set(new) - set(old)
        check(f"C1 only expected new top-level keys ({pair})", extra <= NEW_KEYS, str(extra))

def c2():
    for base, lsall in (("c1_v3adam_new", "c2_v3adam_lsall"), ("c1_basesgd_new", "c2_basesgd_lsall")):
        a, b = load(base), load(lsall)
        d = diffs(a, b, ignore=frozenset({"line_search_all"}))
        check(f"C2 line-search-all changes nothing ({lsall})", not d, "; ".join(d[:5]))
        worst, bitwise, best_ok, before_ok = 0.0, 0, 0, 0
        for g in b["growth"]:
            ls = g["line_search_all"]
            curve = ls["curves"][g["layer_index"]]
            worst = max(worst, max(abs(x - y) for x, y in zip(curve, g["line_search"])))
            bitwise += curve == g["line_search"]
            best_ok += ls["best_amplitude"][g["layer_index"]] == g["amplitude"]
            before_ok += ls["loss_before_eval"] == g["loss_before_eval"] and ls["loss_before_train"] == g["loss_before_train"]
        n = len(b["growth"])
        check(f"C2 chosen layer's curve matches its line search ({lsall})", worst < 1e-5,
              f"bitwise {bitwise}/{n}, max |diff| {worst:.2e}, same s* {best_ok}/{n}, same loss_before {before_ok}/{n}")
        installed = [g["line_search_all"].get("chosen_installed_minus_search_train") for g in b["growth"] if not g["rejected"]]
        installed_eval = [g["line_search_all"].get("chosen_installed_minus_search_eval") for g in b["growth"] if not g["rejected"]]
        check(f"C2 search predicts the chosen layer's installed losses ({lsall})",
              all(x is not None and abs(x) < 1e-5 for x in installed + installed_eval),
              f"train {[f'{x:.1e}' for x in installed]}, eval {[f'{x:.1e}' for x in installed_eval]}")
        if "basesgd" in lsall:
            gaps = [abs(t - i) for g in b["growth"] for t, i in zip(g["line_search_all"]["loss_best_train"], g["line_search_all"]["loss_best_train_installed"])]
            check("C2 baseline: installed train loss differs from the pass-around one", max(gaps) > 1e-4, f"max |pass-around - installed| {max(gaps):.3g}")

def c3():
    a, b = load("c1_v3adam_new"), load("c3_adamw0")
    d = diffs(a, b)
    check("C3 AdamW decay 0 == Adam", not d, "; ".join(d[:5]))
    c = load("c3_adamw025")
    check("C3 AdamW decay 0.25 differs from Adam", c["epochs"][0]["train_loss"] != a["epochs"][0]["train_loss"]
          or c["epochs"][1]["train_loss"] != a["epochs"][1]["train_loss"])

def c4():
    full, stop = load("c1_v3adam_new"), load("c4_stop3")
    d = diffs({"epochs": full["epochs"][:3], "growth": full["growth"][:3]},
              {"epochs": stop["epochs"], "growth": stop["growth"]})
    check("C4 stopped run is a prefix of the full run", not d and len(stop["epochs"]) == 3, "; ".join(d[:5]))
    check("C4 status stopped", stop["status"] == "stopped" and stop.get("stopped_after_epoch") == 3, stop["status"])
    spec = importlib.util.spec_from_file_location("new", HARNESS)
    new = importlib.util.module_from_spec(spec); spec.loader.exec_module(new)
    arguments = argparse.Namespace(force_layers=None, force_from_run=stop["run"], force_source_dir=str(OUT / "c4_stop3"))
    try:
        new.resolve_forced_layers(arguments); refused = False
    except ValueError as error:
        refused = "stopped" in str(error)
    check("C4 a stopped run is refused as a replay source", refused)

def c5():
    control, protect = load("c5_control"), load("c5_protect")
    d = diffs({"growth": control["growth"][:2], "epochs": control["epochs"][:3]},
              {"growth": protect["growth"][:2], "epochs": protect["epochs"][:3]}, ignore=frozenset({"protection"}))
    check("C5 protected run equals control before its first protection", not d, "; ".join(d[:5]))
    g1, g2 = protect["growth"][1], protect["growth"][2]
    check("C5 nothing protected at the first regrowth", g1["protection"]["protected_channels"] == 0, str(g1["protection"]))
    c2_ = control["growth"][2]
    same = all(c2_[k] == g2[k] for k in ("first_order_improvements", "line_search", "amplitude", "loss_scored_eval", "loss_scored_train"))
    check("C5 event 2 scored identically in both arms", same)
    added1 = g1["added_neurons"]
    p = g2["protection"]
    check("C5 event 2 protects all of event 1's channels", p["protected_channels"] == added1 and p["protected_events"] == [1], str({k: p[k] for k in ("protected_channels", "protected_events")}))
    before = protect["epochs"][2]["channels"]  # record of epoch 3, before growth at epoch 3
    fan_before = {c["event"]: c["fan_out_new"] for c in before}
    fan_after = {c["event"]: c["fan_out_new"] for c in g2["channels_after_growth"]}
    fan_after_control = {c["event"]: c["fan_out_new"] for c in c2_["channels_after_growth"]}
    check("C5 event 1's fan-out after protection equals its fan-out before growth", fan_after[1] == fan_before[1],
          f"before {fan_before[1]:.6g}, protected {fan_after[1]:.6g}, control {fan_after_control[1]:.6g}")
    check("C5 control's growth changes event 1's fan-out", fan_after_control[1] != fan_before[1])
    check("C5 event 0 (first install) is not protected: its fan-out still changes", fan_after[0] != fan_before[0],
          f"{fan_before[0]:.6g} -> {fan_after[0]:.6g}")
    check("C5 unprotected loss recorded and differs from installed",
          p.get("loss_unprotected_eval") is not None and p["loss_unprotected_eval"] != g2["loss_installed_eval"],
          f"unprotected {p.get('loss_unprotected_eval')}, installed {g2['loss_installed_eval']}, scored {g2['loss_scored_eval']}")

def c6():
    run = load("c6_first")
    rows = []
    for g in run["growth"]:
        if g["rejected"]:
            continue
        start = g["channel_range"][0]
        after = next(c for c in g["channels_after_growth"] if c["event"] == run["growth"].index(g))
        rows.append((g["layer_index"], start, g["gain_floor"]["raised"], round(after["gain_new"], 4)))
    regrowths_untouched = all(raised == 0 for _l, start, raised, _g in rows if start > 0)
    firsts_at_floor = all(gain >= 1 - 1e-6 for _l, start, _r, gain in rows if start == 0)
    some_raised = any(raised > 0 for _l, start, raised, _g in rows if start == 0)
    check("C6 first-install floor: first installs at gain >= 1, regrowths untouched, some raised",
          regrowths_untouched and firsts_at_floor and some_raised, str(rows))

def c7():
    kinds = {name: set(load(name).get("final_ablation", {}).get("groups", {})) for name in ("c7_ablation_v3", "c7_ablation_rgf1")}
    check("C7 first-install floor: regrowths are tiny, none floored", "regrowths_tiny" in kinds["c7_ablation_v3"] and "regrowths_floored" not in kinds["c7_ablation_v3"], str(kinds["c7_ablation_v3"]))
    check("C7 regrowth floor: regrowths are floored, none tiny", "regrowths_floored" in kinds["c7_ablation_rgf1"] and "regrowths_tiny" not in kinds["c7_ablation_rgf1"], str(kinds["c7_ablation_rgf1"]))
    for name in ("c7_ablation_v3", "c7_ablation_rgf1", "c7_ablation_base"):
        run = load(name)
        ab = run.get("final_ablation")
        ok = ab is not None and ab["check"]["accuracy"] == run["final_test"]["accuracy"] and ab["check"]["loss"] == run["final_test"]["loss"]
        groups = {k: (v.get("same_as") or (round(v["accuracy"], 4), round(v["recalibrated_accuracy"], 4), v["channels"])) for k, v in (ab or {}).get("groups", {}).items()}
        events = [(e["events"][0], round(e["accuracy"], 4)) for e in (ab or {}).get("events", [])]
        check(f"C7 final ablation runs and restores the network ({name})", ok and run["status"] == "done",
              f"ref {ab and round(ab['reference']['accuracy'], 4)}/{ab and round(ab['reference']['recalibrated_accuracy'], 4)}; groups {groups}; events {events}")

def c8():
    for directory in sorted(OUT.glob("c8_index*")):
        log = (directory / "log.txt").read_text()
        files = list(directory.glob("*.json"))
        status = json.loads(files[0].read_text())["status"] if files else "no json"
        index = int(directory.name.removeprefix("c8_index"))
        expected = "done" if index >= 144 else "stopped"
        run = json.loads(files[0].read_text()) if files else {}
        extra = ""
        if index >= 144:
            extra = f"ablation {'final_ablation' in run}"
        check(f"C8 index {index} end to end ({files[0].stem if files else '-'})", status == expected,
              f"status {status} {extra}" + ("" if status == expected else " | " + log.strip().splitlines()[-1]))

def main() -> int:
    """Run every comparison on the given runs directory.

    Returns
    -------
    int
        0 if every check passed, else 1
    """
    global OUT
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs_dir")
    OUT = Path(parser.parse_args().runs_dir)
    for function in (c1, c2, c3, c4, c5, c6, c7, c8):
        try:
            function()
        except Exception as error:  # report and continue
            check(function.__name__ + " raised", False, f"{type(error).__name__}: {error}")
    passed = sum(ok for _name, ok in results)
    print(f"\n{passed}/{len(results)} checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
