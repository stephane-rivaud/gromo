#!/usr/bin/env python3
"""Q2: V3's install gains and how they grow, SGD lr 0.005 (B4) against SGD lr 0.05 (round 3, idx 38-40).

Per event: layer, kind (first install / regrowth), s*, median |gamma| at install
(channels_installed), at +1, +2, +4, +10 epochs and at epoch 50, the ratio
epoch-50 / install, the fan-out at install and at epoch 50, and dead (round-4
definition). Then medians by kind per run, and pooled over seeds.
"""
from __future__ import annotations

import numpy as np

from common import SEEDS, is_dead, is_first, layer_name, load, state_at

ARMS = ("B4 V3 lr0.005", "r3 V3 lr0.05")
OFFSETS = ("install", 1, 2, 4, 10, "end")


def fmt(value, digits=3):
    """Compact float."""
    if value is None:
        return "-"
    if value != 0 and (abs(value) < 1e-2 or abs(value) >= 1e3):
        return f"{value:.2e}"
    return f"{value:.{digits}f}"


def rows_for(arm: str, seed: int) -> list[dict]:
    """One row per event."""
    run = load(arm, seed)
    rows = []
    for k, growth in enumerate(run["growth"]):
        states = {o: state_at(run, k, o) for o in OFFSETS}
        gains = {o: (None if states[o] is None else states[o]["gain_new"]) for o in OFFSETS}
        rows.append({
            "event": k, "epoch": growth["epoch"], "layer": layer_name(growth),
            "kind": "first" if is_first(growth) else "regrowth", "s": growth["amplitude"],
            "gains": gains,
            "eval_gain_install": states["install"]["eval_gain_new"],
            "fan_install": states["install"]["fan_out_new"],
            "fan_end": states["end"]["fan_out_new"],
            "dead2": is_dead(states[2])[0], "dead_end": is_dead(states["end"])[0],
            "dead_frac_end": states["end"].get("dead_fraction_new"),
            "gain_other_end": states["end"].get("gain_other"),
        })
    return rows


def main() -> None:
    all_rows = {(arm, seed): rows_for(arm, seed) for arm in ARMS for seed in SEEDS}
    for arm in ARMS:
        for seed in SEEDS:
            print(f"\n== {arm} seed {seed}: final test {100 * load(arm, seed)['final_test']['accuracy']:.2f}%")
            print(f"{'ev':>2} {'ep':>2} {'layer':5} {'kind':8} {'s*':>6} {'g@inst':>9} {'g+1':>9} {'g+2':>9} "
                  f"{'g+4':>9} {'g+10':>9} {'g ep50':>9} {'50/inst':>8} {'fo@inst':>8} {'fo ep50':>8} "
                  f"{'dead+2':>6} {'deadfr50':>8} {'g_other50':>9}")
            for r in all_rows[(arm, seed)]:
                g = r["gains"]
                ratio = g["end"] / g["install"] if g["end"] is not None and g["install"] else None
                print(f"{r['event']:>2} {r['epoch']:>2} {r['layer']:5} {r['kind']:8} {r['s']:>6g} "
                      + " ".join(f"{fmt(g[o]):>9}" for o in OFFSETS)
                      + f" {fmt(ratio, 2):>8} {fmt(r['fan_install']):>8} {fmt(r['fan_end']):>8} "
                      f"{str(r['dead2']):>6} {fmt(r['dead_frac_end'], 2):>8} {fmt(r['gain_other_end']):>9}")

    print("\n\nSummary per run: median over events of the event's median |gamma|")
    print(f"{'arm':16s} {'seed':>4} {'kind':8} {'n':>3} {'g@inst':>9} {'g+1':>9} {'g+2':>9} {'g+4':>9} "
          f"{'g+10':>9} {'g ep50':>9} {'med 50/inst':>11} {'max g ep50':>10}")
    for arm in ARMS:
        for kind in ("first", "regrowth"):
            for seed in SEEDS:
                rows = [r for r in all_rows[(arm, seed)] if r["kind"] == kind]
                if not rows:
                    continue
                med = {o: float(np.median([r["gains"][o] for r in rows if r["gains"][o] is not None]))
                       for o in OFFSETS}
                ratios = [r["gains"]["end"] / r["gains"]["install"] for r in rows]
                print(f"{arm:16s} {seed:>4} {kind:8} {len(rows):>3} "
                      + " ".join(f"{fmt(med[o]):>9}" for o in OFFSETS)
                      + f" {fmt(float(np.median(ratios)), 2):>11} {fmt(max(r['gains']['end'] for r in rows)):>10}")

    print("\nFirst installs, per event (all seeds): layer, s*, gain at install -> +2 -> +4 -> +10 -> epoch 50")
    for arm in ARMS:
        for seed in SEEDS:
            for r in all_rows[(arm, seed)]:
                if r["kind"] == "first":
                    g = r["gains"]
                    print(f"   {arm:16s} s{seed} ev{r['event']:>2} {r['layer']} s*={r['s']:g}: "
                          f"{fmt(g['install'])} -> {fmt(g[2])} -> {fmt(g[4])} -> {fmt(g[10])} -> {fmt(g['end'])}")

    print("\nRegrowths pooled over seeds, by layer: n, median install gain, median gain at +2, at epoch 50,")
    print("median ratio epoch-50/install, fraction with gain at epoch 50 >= 0.1, and >= install gain")
    for arm in ARMS:
        by_layer: dict[str, list[dict]] = {}
        for seed in SEEDS:
            for r in all_rows[(arm, seed)]:
                if r["kind"] == "regrowth":
                    by_layer.setdefault(r["layer"], []).append(r)
        for layer, rows in sorted(by_layer.items()):
            inst = [r["gains"]["install"] for r in rows]
            plus2 = [r["gains"][2] for r in rows if r["gains"][2] is not None]
            end = [r["gains"]["end"] for r in rows]
            ratio = [e / i for e, i in zip(end, inst)]
            print(f"   {arm:16s} {layer}: n={len(rows):>2} inst {fmt(float(np.median(inst)))} "
                  f"[{fmt(min(inst))}, {fmt(max(inst))}]  +2 {fmt(float(np.median(plus2)))}  "
                  f"ep50 {fmt(float(np.median(end)))} [{fmt(min(end))}, {fmt(max(end))}]  "
                  f"ratio {fmt(float(np.median(ratio)), 2)}  ep50>=0.1: {sum(e >= 0.1 for e in end)}/{len(end)}  "
                  f"ep50>=inst: {sum(e >= i for e, i in zip(end, inst))}/{len(end)}")

    print("\nRegrowths in the first block that gets regrown after the stage-0 phase (S2B0 at lr 0.005),")
    print("by order within that block (1 = first regrowth of the block), pooled over seeds: install gain and epoch-50 gain")
    for arm in ARMS:
        for seed in SEEDS:
            seen: dict[str, int] = {}
            pieces = []
            for r in all_rows[(arm, seed)]:
                seen[r["layer"]] = seen.get(r["layer"], 0) + 1
                if r["kind"] == "regrowth" and r["layer"] in ("S2B0", "S3B0"):
                    pieces.append(f"{r['layer']}#{seen[r['layer']] - 1}:{fmt(r['gains']['install'])}->{fmt(r['gains']['end'])}")
            print(f"   {arm:16s} s{seed}: " + "  ".join(pieces))


if __name__ == "__main__":
    main()
