"""B6 overview: data checks, placement, accuracy and capacity of the 12 B6 runs, partners and gf1.

Run: python3 m0_overview.py > m0_overview.txt
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np

from common import (ARMS, CHECKS, LAYER, PARTNER, SEEDS, STAGE0, drops, is_first, load, seq,
                    stage, stage_channels, table)

TIMING = {"seconds"}


def strip(obj: Any) -> Any:
    """Remove timing keys recursively."""
    if isinstance(obj, dict):
        return {k: strip(v) for k, v in obj.items() if k not in TIMING}
    if isinstance(obj, list):
        return [strip(v) for v in obj]
    return obj


def diff_paths(a: Any, b: Any, path: str = "") -> list[str]:
    """Paths where two JSON values differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k} (missing on one side)")
            else:
                out += diff_paths(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path} (len {len(a)} vs {len(b)})"]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff_paths(x, y, f"{path}[{i}]")
        return out
    return [] if a == b else [path]


print("=" * 90)
print("0. Data checks")
print("=" * 90)
print("\n0a. GPU precheck (stop2) against the seed-0 full runs, epochs 1-2 and growth[0], timing keys"
      " ('seconds') removed")
for arm in ("V3-train", "V3-eval", "base-train", "base-eval"):
    variant, mode = arm.split("-")
    vname = {"V3": "V3", "base": "baseline"}[variant]
    stop = json.load((CHECKS / f"resnet18_adam_{vname}_eval_seed0_lsall_seldrop-{mode}_stop2.json").open())
    full = load(arm, 0)
    n_ep = len(stop["epochs"])
    n_gr = len(stop["growth"])
    d_ep = diff_paths(strip(stop["epochs"]), strip(full["epochs"][:n_ep]), "epochs")
    d_gr = diff_paths(strip(stop["growth"]), strip(full["growth"][:n_gr]), "growth")
    cfg = diff_paths(stop["config"], full["config"], "config")
    print(f"  {arm}: stop2 has {n_ep} epochs, {n_gr} growth records; differences epochs {len(d_ep)}, growth"
          f" {len(d_gr)} {d_gr[:5]}; config differs at {cfg}")

print("\n0b. Status, rejected events, selection mode, selection rule recomputed")
rows = []
for arm in ("V3-train", "V3-eval", "base-train", "base-eval"):
    for s in SEEDS:
        run = load(arm, s)
        mode = arm.split("-")[1]
        sel_by = {}
        rule_ok = 0
        agree_free = 0
        recorded_ok = 0
        for g in run["growth"]:
            sel = g["selection"]
            sel_by[sel["selected_by"]] = sel_by.get(sel["selected_by"], 0) + 1
            d = drops(g, mode)
            recorded_ok += all(abs(x - y) == 0 for x, y in zip(d, sel["drops"]))
            elig = [i for i, a in enumerate(g["line_search_all"]["best_amplitude"]) if a > 0]
            best = max(d[i] for i in elig)
            pick = min(i for i in elig if d[i] == best)
            rule_ok += pick == g["layer_index"] and elig == sel["eligible"]
            agree_free += g["layer_index"] == g["free_choice_index"]
        rows.append([arm, s, run["status"], run["rejected_events"], sel_by, f"{rule_ok}/20",
                     f"{recorded_ok}/20", f"{agree_free}/20"])
print(table(["arm", "seed", "status", "rejected", "selected_by", "grown = argmax drop (eligible, lowest idx)",
             "recorded drops = recomputed", "grown = TINY's choice"], rows))

print("\n" + "=" * 90)
print("1. Placement, accuracy, capacity per run")
print("=" * 90)
rows = []
summary: dict[tuple[str, int], dict[str, Any]] = {}
for arm in ARMS:
    for s in SEEDS:
        run = load(arm, s)
        layers = seq(run)
        s0 = [i for i, l in enumerate(layers) if l in STAGE0]
        firsts = sum(is_first(g) for g in run["growth"])
        ch = stage_channels(run)
        summary[(arm, s)] = dict(acc=100 * run["final_test"]["accuracy"], params=run["final_parameters"],
                                 s0_all=len(s0), s0_late=sum(1 for i in s0 if i >= 4), ch=ch,
                                 firsts=firsts, layers=layers)
        rows.append([arm, s, f"{100 * run['final_test']['accuracy']:.2f}", run["final_parameters"],
                     len(s0), sum(1 for i in s0 if i >= 4), ch[0], f"{ch[1]}/{ch[2]}/{ch[3]}",
                     sum(ch.values()), f"{firsts}/{20 - firsts}", LAYER[layers[0]]])
print(table(["arm", "seed", "final test %", "final params", "stage-0 events 0-19", "stage-0 events 4-19",
             "stage-0 channels", "S1/S2/S3 channels", "total grown ch", "first installs/regrowths",
             "event-0 layer"], rows))

print("\n1b. Layer sequences (events 0-19); '*' marks a first install")
for arm in ARMS:
    for s in SEEDS:
        run = load(arm, s)
        text = " ".join(LAYER[g["layer_index"]] + ("*" if is_first(g) else "") for g in run["growth"])
        print(f"  {arm:10s} s{s}: {text}")

print("\n1c. Per-layer event counts")
rows = []
for arm in ARMS:
    for s in SEEDS:
        layers = summary[(arm, s)]["layers"]
        rows.append([arm, s] + [layers.count(i) for i in range(8)])
print(table(["arm", "seed"] + LAYER, rows))

print("\n1d. Contrasts against partners (drop - partner), per seed and mean +- SD (ddof 1)")
rows = []
for arm, partner in list(PARTNER.items()) + [("V3-train", "gf1"), ("V3-eval", "gf1"), ("V3-train", "base"),
                                             ("V3-eval", "base"), ("V3-train", "base-train"),
                                             ("V3-eval", "base-eval"), ("gf1", "base"), ("V3", "base")]:
    acc = [summary[(arm, s)]["acc"] - summary[(partner, s)]["acc"] for s in SEEDS]
    par = [100 * (summary[(arm, s)]["params"] / summary[(partner, s)]["params"] - 1) for s in SEEDS]
    rows.append([f"{arm} - {partner}", " / ".join(f"{a:+.2f}" for a in acc),
                 f"{np.mean(acc):+.2f} +- {np.std(acc, ddof=1):.2f}",
                 " / ".join(f"{p:+.1f}%" for p in par)])
print(table(["contrast", "acc pt s0/s1/s2", "mean +- SD", "params rel. diff s0/s1/s2"], rows))

print("\n1e. Mean +- SD final accuracy per arm")
for arm in ARMS:
    acc = [summary[(arm, s)]["acc"] for s in SEEDS]
    par = [summary[(arm, s)]["params"] for s in SEEDS]
    print(f"  {arm:10s}: {' / '.join(f'{a:.2f}' for a in acc)}  mean {np.mean(acc):.2f} +- {np.std(acc, ddof=1):.2f};"
          f" params {' / '.join(str(p) for p in par)}")
