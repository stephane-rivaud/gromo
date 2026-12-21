"""CPU checks of the sign rule (``--sign-rule``, ``--sign-search-all``): the comparisons.

Reads the outputs of ``sign_runs.py`` (one folder per check run) and prints PASS
or FAIL per check, then the count. Exit code 0 only if every check passes.

Usage::

    PYTHONPATH=src python experiments/bn_growth/checks/sign_compare.py <runs dir> <old harness>
    PYTHONPATH=src python experiments/bn_growth/checks/sign_compare.py --unit-only

``<old harness>`` is ``cifar_growth.py`` of commit d0159d3 (for the configuration
check). ``--unit-only`` runs S0 alone: the sign functions in-process on a fresh
ResNet-18 and random images, about a minute on a laptop.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

HARNESS = Path(__file__).resolve().parent.parent / "cifar_growth.py"
VOLATILE = {"seconds", "peak_memory_gib", "peak_memory_train_gib", "environment", "config", "run"}
PAIRS = ("basesgd", "gf1adam")
RULES = ("svd", "majority-active", "minority-active")
SMOKE_INDICES = (175, 185, 195, 205, 215, 221, 227, 233, 239, 245)
#: Search keys that must agree when two searches see the same network and signs.
SEARCH_KEYS = ("curves", "best_amplitude", "added_neurons", "loss_before_eval", "loss_before_train",
               "loss_best_eval", "loss_best_train", "loss_best_train_installed")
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


def expected_flips(fractions: list[float], rule: str) -> list[int]:
    """The neurons ``rule`` flips, recomputed from the active fractions (independent of the harness)."""
    if rule == "majority-active":
        return [i for i, f in enumerate(fractions) if f < 0.5]
    if rule == "minority-active":
        return [i for i, f in enumerate(fractions) if f > 0.5]
    return []


def rule_problems(run: dict, rule: str) -> tuple[list[str], int, int, int]:
    """Problems of every event's sign record against ``rule``.

    Returns
    -------
    tuple[list[str], int, int, int]
        problems, flipped neurons, installs of a flipped chosen layer, and those
        that are regrowths (into a block that already has channels)
    """
    problems, flipped, installs, regrowths = [], 0, 0, 0
    for event, g in enumerate(run["growth"]):
        record = g.get("sign_rule")
        if record is None or record["rule"] != rule or record["mode"] != "eval":
            problems.append(f"e{event} record {record and (record['rule'], record['mode'])}")
            continue
        layers = record["layers"]
        if len(layers) != len(g["first_order_improvements"]):
            problems.append(f"e{event} {len(layers)} layers")
            continue
        for index, layer in enumerate(layers):
            if layer is None:
                continue
            fractions, centred = layer["active_fraction_svd"], layer["centred_fraction_svd"]
            if len(fractions) != layer["added"] or len(centred) != layer["added"] or layer["positions"] <= 0:
                problems.append(f"e{event} l{index} sizes")
            if not all(0.0 <= f <= 1.0 for f in fractions + centred):
                problems.append(f"e{event} l{index} fraction outside [0, 1]")
            if layer["flipped"] != expected_flips(fractions, rule):
                problems.append(f"e{event} l{index} flipped {layer['flipped']}")
            values = layer["singular_values"]
            if values is None or len(values) != layer["added"] or values != sorted(values, reverse=True):
                problems.append(f"e{event} l{index} singular values {values}")
            flipped += len(layer["flipped"])
        chosen = layers[g["layer_index"]]
        if chosen and chosen["flipped"] and not g["rejected"]:
            installs += 1
            regrowths += bool(g.get("channel_range") and g["channel_range"][0] > 0)
    return problems, flipped, installs, regrowths


def install_gaps(run: dict) -> tuple[list[str], float]:
    """Every installed event's losses against the search of the chosen layer (B6's K3 check)."""
    problems, largest = [], 0.0
    for event, g in enumerate(run["growth"]):
        if g["rejected"]:
            continue
        search = g["line_search_all"]
        for key in ("chosen_installed_minus_search_eval", "chosen_installed_minus_search_train"):
            value = search.get(key)
            if value is None and key.endswith("eval"):
                problems.append(f"e{event} {key} missing")
            elif value is not None:
                largest = max(largest, abs(value))
                if abs(value) >= 1e-5:
                    problems.append(f"e{event} {key} {value:.2e}")
        if g["line_search"] != search["curves"][g["layer_index"]]:
            problems.append(f"e{event} line search differs from the search of the chosen layer")
    return problems, largest


def first_flipped_choice(run: dict) -> int | None:
    """The first event whose chosen layer has a flipped neuron (installed or rejected).

    Its line search differs from the SVD's, so training may differ from there on
    (the event may be rejected in one run and installed in the other).
    """
    for event, g in enumerate(run["growth"]):
        chosen = g["sign_rule"]["layers"][g["layer_index"]]
        if chosen and chosen["flipped"]:
            return event
    return None


def s0() -> None:
    """The sign functions in-process: rules, exact negation, invariants, re-measurement, searches."""
    import torch
    import torch.nn.functional as F

    harness = module(HARNESS, "harness_s0")

    def prepared():
        """A fresh ResNet-18 (all blocks at width 0) with TINY candidates on two random batches."""
        torch.manual_seed(0)
        model = harness.build_model("resnet18", torch.device("cpu"))
        generator = torch.Generator().manual_seed(1)
        batches = [(torch.randn(16, 3, 32, 32, generator=generator),
                    torch.randint(0, 10, (16,), generator=generator)) for _ in range(2)]
        model.set_growing_layers(scheduling_method="all")
        with harness.growth_mode(model, "eval"):
            model.init_computation()
            for inputs, labels in batches:
                model.zero_grad(set_to_none=True)
                F.cross_entropy(model(inputs), labels, reduction="sum").backward()
                model.update_computation()
            model.compute_optimal_updates(maximum_added_neurons=4, statistical_threshold=1e-3,
                                          dtype=torch.float32)
            model.reset_computation()
        model.zero_grad(set_to_none=True)
        return model, batches

    def tensors(model):
        """Per layer: alpha weight, alpha bias (or None), omega weight (clones)."""
        out = []
        for layer in model._growing_layers:
            previous_module, second_layer = harness.growth_target(layer)
            extension = previous_module.extended_output_layer
            omega = second_layer.extended_input_layer
            out.append((extension.weight.detach().clone(),
                        None if extension.bias is None else extension.bias.detach().clone(),
                        omega.weight.detach().clone()))
        return out

    def same(first, second) -> bool:
        return all((x is None and y is None) or (x is not None and y is not None and torch.equal(x, y))
                   for a, b in zip(first, second) for x, y in zip(a, b))

    def improvements(model):
        return [float(layer.first_order_improvement) for layer in model._growing_layers]

    measured = {}
    for rule in RULES:
        model, batches = prepared()
        before, scores = tensors(model), improvements(model)
        record = harness.orient_new_neurons(model, batches, "eval", rule)
        after = tensors(model)
        again = harness.orient_new_neurons(model, batches, "eval", "svd")
        measured[rule] = (record, again, scores, improvements(model))
        problems = []
        for index, (layer, (a0, b0, w0), (a1, b1, w1), layer_again) in enumerate(
                zip(record["layers"], before, after, again["layers"])):
            flipped = layer["flipped"]
            if flipped != expected_flips(layer["active_fraction_svd"], rule):
                problems.append(f"l{index} flipped {flipped}")
            sign = torch.ones(a0.shape[0])
            sign[flipped] = -1
            shape = (-1,) + (1,) * (a0.dim() - 1)
            if not torch.equal(a1, a0 * sign.view(shape)):
                problems.append(f"l{index} alpha")
            if b0 is not None and not torch.equal(b1, b0 * sign):
                problems.append(f"l{index} bias")
            omega_shape = (1, -1) + (1,) * (w0.dim() - 2)
            if not torch.equal(w1, w0 * sign.view(omega_shape)):
                problems.append(f"l{index} omega")
            towards = (lambda f0, f1: f1 > f0) if rule == "majority-active" else (lambda f0, f1: f1 < f0)
            for key in ("active_fraction_svd", "centred_fraction_svd"):
                for i, (f0, f1) in enumerate(zip(layer[key], layer_again[key])):
                    # A flip turns "z > c" into "z < c" (c = 0 or the batch mean, which
                    # flips with z): the fractions sum to 1 minus the share of ties.
                    if i in flipped and not (0.999 <= f0 + f1 <= 1 + 1e-12
                                             and (key != "active_fraction_svd" or towards(f0, f1))):
                        problems.append(f"l{index} n{i} {key} re-measured {f0:.3f} -> {f1:.3f}")
                    if i not in flipped and f1 != f0:
                        problems.append(f"l{index} n{i} unflipped {key} moved {f0} -> {f1}")
            if rule == "majority-active" and min(layer_again["active_fraction_svd"]) < 0.5 - 1e-9:
                problems.append(f"l{index} majority leaves a fraction {min(layer_again['active_fraction_svd']):.3f}")
        if measured[rule][3] != scores:
            problems.append("first-order improvements changed")
        total = sum(len(layer["flipped"]) for layer in record["layers"])
        check(f"S0 {rule}: flips follow the rule and negate alpha (and bias) rows and omega columns exactly; "
              "re-measured active and centred fractions move as a flip implies",
              not problems and (total > 0) == (rule != "svd"),
              "; ".join(problems[:5]) or f"{total} of {sum(l['added'] for l in record['layers'])} neurons flipped")
    fractions = [[l["active_fraction_svd"] for l in measured[rule][0]["layers"]] for rule in RULES]
    check("S0 the three fresh models measure the same fractions and scores (determinism)",
          fractions[0] == fractions[1] == fractions[2]
          and measured["svd"][2] == measured["majority-active"][2] == measured["minority-active"][2])
    try:
        model, batches = prepared()
        harness.orient_new_neurons(model, batches, "eval", "best")
    except ValueError:
        refused = True
    else:
        refused = False
    check("S0 an unknown rule is refused", refused)

    # The search under the other rules restores every tensor, and equals, bit for bit,
    # the search of a model oriented by that rule.
    amplitudes = (0.0, 0.25, 1.0)
    variable = "GROMO_BN_GROWTH"
    saved_variable = os.environ.get(variable)
    try:
        # The run's own rule is svd in the planned runs; majority-active checks the
        # toggle when the run's signs are already flipped.
        for variant, run_rule in (("baseline", "svd"), ("V3", "svd"), ("baseline", "majority-active")):
            os.environ[variable] = variant
            arguments = harness.parse_arguments(["--variant", variant, "--line-search-all",
                                                 "--sign-rule", run_rule, "--sign-search-all"])
            model, batches = prepared()
            record = harness.orient_new_neurons(model, batches, "eval", run_rule)
            before = tensors(model)
            own = harness.line_search_all_candidates(model, arguments, batches, amplitudes)
            searches = harness.sign_pattern_searches(model, arguments, batches, amplitudes, record)
            others = [rule for rule in RULES if rule != run_rule]
            problems = [] if same(before, tensors(model)) else ["tensors not restored"]
            if sorted(searches) != sorted(others):
                problems.append(f"rules {sorted(searches)}")
            if run_rule != "svd" and not any(layer and layer["flipped"] for layer in record["layers"]):
                problems.append("the run's rule flipped nothing, so the toggle is not tested")
            for rule in others:
                other, other_batches = prepared()
                harness.orient_new_neurons(other, other_batches, "eval", rule)
                direct = harness.line_search_all_candidates(other, arguments, other_batches, amplitudes)
                problems += [f"{rule} {key}" for key in SEARCH_KEYS if direct[key] != searches[rule][key]]
                problems += [f"{rule} l{i} curve at s=0" for i, (a, b) in
                             enumerate(zip(own["curves"], searches[rule]["curves"])) if a[0] != b[0]]
            check(f"S0 the search under the other rules restores the tensors and equals the search of a "
                  f"model oriented by that rule, bit for bit ({variant}, run rule {run_rule})",
                  not problems, "; ".join(problems[:5]))
    finally:
        if saved_variable is None:
            os.environ.pop(variable, None)
        else:
            os.environ[variable] = saved_variable


def s1() -> None:
    """Without --sign-rule the harness reproduces d0159d3; svd adds its record only."""
    for pair in PAIRS:
        old, new, svd = (load(f"s1_{pair}_{kind}") for kind in ("old", "new", "svd"))
        d = diffs(old, new) + diffs(new, old)
        check(f"S1 no --sign-rule reproduces d0159d3, search record included ({pair})", not d,
              "; ".join(d[:5]) or f"{len(new['growth'])} events")
        d = diffs(new, svd) + diffs(svd, new, ignore=frozenset({"sign_rule"}))
        check(f"S1 --sign-rule svd changes nothing else ({pair})", not d, "; ".join(d[:5]))
        problems, flipped, _installs, _regrowths = rule_problems(svd, "svd")
        missing = [e for e, g in enumerate(new["growth"]) if "sign_rule" in g]
        check(f"S1 svd records every event and flips nothing; no record without the flag ({pair})",
              not problems and flipped == 0 and not missing and svd["growth"],
              "; ".join(problems[:5]) or f"{len(svd['growth'])} events")


def s2() -> None:
    """The rules over 12 events: records, installs, equality until the first flipped choice, curves."""
    coverage = []
    for pair in PAIRS:
        runs = {rule: load(f"s2_{pair}_{rule}") for rule in RULES}
        reference = runs["svd"]
        for rule, run in runs.items():
            check(f"S2 run finished ({pair}, {rule})", run["status"] == "done", run["status"])
            problems, flipped, installs, regrowths = rule_problems(run, rule)
            check(f"S2 every event's flips follow the rule; records complete ({pair}, {rule})",
                  not problems and (flipped > 0) == (rule != "svd"),
                  "; ".join(problems[:5]) or f"{len(run['growth'])} events, {flipped} flips")
            gaps, largest = install_gaps(run)
            check(f"S2 every install reproduces the search of the chosen layer within 1e-5 ({pair}, {rule})",
                  not gaps and run["growth"], "; ".join(gaps[:5]) or f"max {largest:.2e}")
            if rule == "svd":
                continue
            coverage.append((f"{pair} {rule}", installs, regrowths))
            first = first_flipped_choice(run)
            last = len(run["growth"]) - 1 if first is None else first
            wrong = []
            for event in range(last + 1):
                g, r = run["growth"][event], reference["growth"][event]
                if g["first_order_improvements"] != r["first_order_improvements"]:
                    wrong.append(f"e{event} scores")
                if g["layer_index"] != r["layer_index"]:
                    wrong.append(f"e{event} layer {g['layer_index']} vs {r['layer_index']}")
                for key in ("active_fraction_svd", "centred_fraction_svd"):
                    ours = [None if l is None else l[key] for l in g["sign_rule"]["layers"]]
                    theirs = [None if l is None else l[key] for l in r["sign_rule"]["layers"]]
                    if ours != theirs:
                        wrong.append(f"e{event} {key}")
                search, base = g["line_search_all"], r["line_search_all"]
                for index, layer in enumerate(g["sign_rule"]["layers"]):
                    curve, base_curve = search["curves"][index], base["curves"][index]
                    if not layer or not layer["flipped"]:
                        if curve != base_curve:
                            wrong.append(f"e{event} l{index} unflipped curve differs")
                    elif curve[0] != base_curve[0] or curve == base_curve:
                        wrong.append(f"e{event} l{index} flipped curve: same at s>0 or differs at s=0")
            check(f"S2 events up to the first flipped choice: same scores, choice and fractions; "
                  f"search curves differ exactly for flipped candidates, not at s=0 ({pair}, {rule})",
                  not wrong, "; ".join(wrong[:5]) or f"events 0-{last}")
            if first is None:
                d = diffs(reference, run, ignore=frozenset({"sign_rule", "line_search_all"}))
                check(f"S2 no flipped choice: training bit-identical over the whole run ({pair}, {rule})",
                      not d, "; ".join(d[:5]))
                continue
            d = diffs({"epochs": reference["epochs"][:first], "growth": reference["growth"][:first]},
                      {"epochs": run["epochs"][:first], "growth": run["growth"][:first]},
                      ignore=frozenset({"sign_rule", "line_search_all"}))
            d += diffs(reference["epochs"][first], run["epochs"][first], f"/epochs[{first}]",
                       frozenset({"parameters_after_growth"}))
            if run["growth"][first]["line_search"] == reference["growth"][first]["line_search"]:
                d.append(f"e{first} chosen layer's line search did not change")
            check(f"S2 training is bit-identical until the first flipped choice, whose line search "
                  f"changes ({pair}, {rule})", not d, "; ".join(d[:5]) or f"first at event {first}")
    # Whether a run installs a flipped neuron at a regrowth is chance, so the
    # requirement is pooled over the four rule runs.
    check("S2 flipped neurons are installed, at a regrowth too (over the four rule runs)",
          sum(c[1] for c in coverage) > 0 and sum(c[2] for c in coverage) > 0,
          "; ".join(f"{name}: {installs} installs, {regrowths} regrowths" for name, installs, regrowths in coverage))


def s5() -> None:
    """--sign-search-all: training unchanged; its searches match the rule runs while the networks agree."""
    for pair in PAIRS:
        svd, searched = load(f"s2_{pair}_svd"), load(f"s2_{pair}_svd-search")
        d = diffs(svd, searched) + diffs(searched, svd, ignore=frozenset({"sign_search_all"}))
        check(f"S5 --sign-search-all changes nothing else ({pair})", not d and svd["growth"],
              "; ".join(d[:5]) or f"{len(svd['growth'])} events")
        wrong = []
        for event, g in enumerate(searched["growth"]):
            searches = g.get("sign_search_all") or {}
            if sorted(searches) != ["majority-active", "minority-active"]:
                wrong.append(f"e{event} rules {sorted(searches)}")
                continue
            own = g["line_search_all"]
            for rule, search in searches.items():
                for index, layer in enumerate(g["sign_rule"]["layers"]):
                    curve, own_curve = search["curves"][index], own["curves"][index]
                    flips = [] if layer is None else expected_flips(layer["active_fraction_svd"], rule)
                    if curve[0] != own_curve[0]:
                        wrong.append(f"e{event} {rule} l{index} differs at s=0")
                    elif not flips and curve != own_curve:
                        wrong.append(f"e{event} {rule} l{index} unflipped curve differs")
                    elif flips and curve == own_curve:
                        wrong.append(f"e{event} {rule} l{index} flipped curve unchanged")
        check(f"S5 every event searches both other rules; curves differ exactly for the candidates they flip, "
              f"not at s=0 ({pair})", not wrong and searched["growth"], "; ".join(wrong[:5]))
        for rule in ("majority-active", "minority-active"):
            run = load(f"s2_{pair}_{rule}")
            first = first_flipped_choice(run)
            last = len(run["growth"]) - 1 if first is None else first
            d = []
            for event in range(last + 1):
                theirs = run["growth"][event]["line_search_all"]
                ours = searched["growth"][event]["sign_search_all"][rule]
                d += diffs({k: theirs[k] for k in SEARCH_KEYS}, {k: ours[k] for k in SEARCH_KEYS}, f"/e{event}")
            check(f"S5 the {rule} search equals that rule's own run, bit for bit, while the networks agree "
                  f"({pair})", not d, "; ".join(d[:5]) or f"events 0-{last}")


def s3() -> None:
    """The sign-rule indices run end to end."""
    harness = module(HARNESS, "harness_s3")
    for index in SMOKE_INDICES:
        directory = OUT / f"s3_index{index}"
        files = list(directory.glob("*.json")) if directory.exists() else []
        run = json.loads(files[0].read_text()) if files else {}
        arguments = harness.parse_arguments(["--device", "cpu", "--smoke", "--followup-index", str(index),
                                             "--eval-batch-size", "100"])
        expected_status = "done" if arguments.stop_after_epoch is None else "stopped"
        name = files[0].stem if files else "-"
        if run.get("growth"):
            problems, _flipped, _installs, _regrowths = rule_problems(run, arguments.sign_rule)
            problems += install_gaps(run)[0]
            if arguments.sign_search_all:
                problems += [f"e{e} sign_search_all missing" for e, g in enumerate(run["growth"])
                             if sorted(g.get("sign_search_all") or {}) != ["majority-active", "minority-active"]]
        else:
            problems = ["no events"]
        ok = run.get("status") == expected_status and not problems and name == harness.run_name(arguments)
        log_path = directory / "log.txt"
        log = log_path.read_text().strip().splitlines() if log_path.exists() else ["missing"]
        check(f"S3 index {index} end to end ({name})", ok,
              f"status {run.get('status')}, {'; '.join(problems[:3]) or 'records ok'}"
              + ("" if ok else " | " + (log[-1] if log else "")))


def s4() -> None:
    """Arguments, configurations and names, without running."""
    new, old = module(HARNESS, "new_harness"), module(OLD, "old_harness")
    old_cfgs, new_cfgs = old.followup_configurations(), new.followup_configurations()
    unchanged = all({k: v for k, v in n.items() if k not in ("sign_rule", "sign_search_all")} == o
                    and n["sign_rule"] is None and n["sign_search_all"] is False
                    for o, n in zip(old_cfgs, new_cfgs))
    check("S4 indices 0-174 unchanged, the new keys at their defaults",
          len(old_cfgs) == 175 and len(new_cfgs) == 251 and unchanged, f"{len(old_cfgs)} -> {len(new_cfgs)}")
    parsed = {i: new.parse_arguments(["--followup-index", str(i)]) for i in range(175, 251)}
    installs = (("baseline", None), ("V3", 1.0))
    expected = {}
    index = 175
    for optimizer in ("sgd", "adam"):
        for variant, floor in installs:
            for seed in range(10):
                expected[index] = (optimizer, variant, floor, "svd", True, 8, seed)
                index += 1
    for variant, floor in installs:
        for rule in RULES:
            for seed in range(6):
                expected[index] = ("adam", variant, floor, rule, False, None, seed)
                index += 1
    actual = {i: (a.optimizer, a.variant, a.identity_gain_floor, a.sign_rule, a.sign_search_all,
                  a.stop_after_epoch, a.seed) for i, a in parsed.items()}
    common = all(a.scoring == "eval" and a.line_search_all and a.zero_width_bn_fix and a.select_by == "score"
                 and not a.held_out_search and a.force_layers is None and a.force_from_run is None
                 and a.gain_floor_scope == "all" and a.epochs == 50 and a.model == "resnet18"
                 and not a.keep_optimizer_state and a.growth_every == 2 for a in parsed.values())
    wrong = [i for i in parsed if actual[i] != expected[i]]
    check("S4 indices 175-250 configured as designed", not wrong and common and index == 251,
          f"wrong {wrong[:5]}" if wrong else "")
    names = [new.run_name(new.parse_arguments(["--followup-index", str(i)])) for i in range(len(new_cfgs))]
    dups = sorted({n for n in names if names.count(n) > 1})
    check("S4 run names unique (only index 41 repeats 25)", dups == ["resnet18_sgd_baseline_eval_seed0"], str(dups))
    refused = []
    for argv in (["--sign-rule", "best"], ["--sign-search-all", "--sign-rule", "svd"],
                 ["--sign-search-all", "--line-search-all"]):
        try:
            new.parse_arguments(argv)
        except SystemExit:
            refused.append(True)
        else:
            refused.append(False)
    check("S4 an unknown rule, and --sign-search-all without --line-search-all or a rule, are refused",
          all(refused), str(refused))


def main() -> int:
    """Run every comparison on the given runs directory (or S0 alone).

    Returns
    -------
    int
        0 if every check passed, else 1
    """
    global OUT, OLD
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs_dir", nargs="?")
    parser.add_argument("old_harness", nargs="?")
    parser.add_argument("--unit-only", action="store_true", help="run S0 only (no runs needed)")
    parsed = parser.parse_args()
    if parsed.unit_only:
        functions = (s0,)
    else:
        if parsed.runs_dir is None or parsed.old_harness is None:
            parser.error("give <runs dir> and <old harness>, or --unit-only")
        OUT, OLD = Path(parsed.runs_dir), Path(parsed.old_harness)
        functions = (s0, s1, s2, s5, s3, s4)
    for function in functions:
        try:
            function()
        except Exception as error:  # report and continue
            check(function.__name__ + " raised", False, f"{type(error).__name__}: {error}")
    passed = sum(ok for _name, ok in results)
    print(f"\n{passed}/{len(results)} checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
