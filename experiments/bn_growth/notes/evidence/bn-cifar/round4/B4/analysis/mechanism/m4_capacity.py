#!/usr/bin/env python3
"""Q4: are V3's S2B0 regrowths at SGD lr 0.005 the same 'dead capacity' as first1's tiny regrowths?

B4 has no final ablation (config final_ablation = false), so function cannot be
measured directly. This compares the channel state at epoch 50 (median |gamma|,
median fan-out, dead fraction, and the product median|gamma| x median fan-out as a
rough proxy for the event's output scale into conv2; it is NOT an ablation) of:
- B4 V3 lr 0.005 S2B0 regrowths (and its other events),
- B4 baseline lr 0.005 events (gain-1 installs),
- round-4 first1 tiny regrowths and rgf1 / SGD gf1 gain-1 regrowths (stage B, which
  do have final ablations: their group costs are printed for reference),
- round-3 V3 SGD lr 0.05 and round-2 SGD baseline lr 0.05.
Also the gain trajectory of the baseline's own installs at lr 0.005 (install, +2, +10, ep50).
"""
from __future__ import annotations

import json

import numpy as np

from common import EV, SEEDS, is_first, layer_name, load, state_at

STAGEB = {
    "rgf1 (adam)": str(EV / "round4/stageB/resnet18_adam_V3_eval_seed{s}_rgf1_replay-V3_lsall.json"),
    "SGD gf1 (lr0.05)": str(EV / "round4/stageB/resnet18_sgd_V3_eval_seed{s}_gf1_replay-adam-V3_lsall.json"),
}
ARMS = ("B4 V3 lr0.005", "B4 base lr0.005", "first1 (adam)", "rgf1 (adam)", "SGD gf1 (lr0.05)",
        "r3 V3 lr0.05", "r2 base lr0.05")


def get(arm, seed):
    """Load from common or the stage-B list."""
    if arm in STAGEB:
        with open(STAGEB[arm].format(s=seed)) as handle:
            return json.load(handle)
    return load(arm, seed)


def fmt(value):
    """Compact float."""
    if value is None:
        return "-"
    if value != 0 and (abs(value) < 1e-2 or abs(value) >= 1e3):
        return f"{value:.2e}"
    return f"{value:.3f}"


def event_states(run):
    """Per event: layer, kind, order in block, gain/fan-out/dead at epoch 50."""
    rows = []
    seen = {}
    for k, g in enumerate(run["growth"]):
        if g.get("channel_range") is None:
            continue
        seen[layer_name(g)] = seen.get(layer_name(g), 0) + 1
        end = state_at(run, k, "end")
        rows.append({
            "event": k, "layer": layer_name(g), "kind": "first" if is_first(g) else "regrowth",
            "order": seen[layer_name(g)] - 1, "channels": g["channel_range"][1] - g["channel_range"][0],
            "gain": end["gain_new"], "fan": end["fan_out_new"], "dead": end.get("dead_fraction_new"),
            "gain_install": g["channels_installed"]["gain_new"],
            "gain_p2": (state_at(run, k, 2) or {}).get("gain_new"),
            "gain_p10": (state_at(run, k, 10) or {}).get("gain_new"),
        })
    return rows


def main() -> None:
    print("Epoch-50 state per arm, layer and kind, pooled over seeds 0-2 (per-event medians, then median over events)")
    print(f"{'arm':18s} {'layer':5s} {'kind':8s} {'n':>3} {'gain':>9} {'fan-out':>9} {'gain*fan':>9} "
          f"{'dead frac':>9} {'n dead':>6} {'sum 32*g*f':>10}")
    budgets = {}
    for arm in ARMS:
        pooled = {}
        for seed in SEEDS:
            run = get(arm, seed)
            for r in event_states(run):
                pooled.setdefault((r["layer"], r["kind"]), []).append(r)
                key = (arm, seed, r["layer"])
                budgets.setdefault(key, {"first": 0.0, "regrowth": 0.0})
                budgets[key][r["kind"]] += r["channels"] * r["gain"] * r["fan"]
        for (layer, kind), rows in sorted(pooled.items()):
            gains = [r["gain"] for r in rows]
            fans = [r["fan"] for r in rows]
            prods = [r["gain"] * r["fan"] for r in rows]
            deads = [r["dead"] for r in rows if r["dead"] is not None]
            n_dead = sum(d >= 0.5 for d in deads) if deads else None
            print(f"{arm:18s} {layer:5s} {kind:8s} {len(rows):>3} {fmt(float(np.median(gains))):>9} "
                  f"{fmt(float(np.median(fans))):>9} {fmt(float(np.median(prods))):>9} "
                  f"{fmt(float(np.median(deads)) if deads else None):>9} {str(n_dead):>6} "
                  f"{fmt(sum(32 * p for p in prods) / 3):>10}")
    print("\n(sum 32*g*f is per seed on average: sum over events of channels x median gain x median fan-out / 3)")

    print("\nPer run, S2B0 (or S3B0) block: 'output-scale budget' sum(channels x median|gamma| x median fan-out)")
    print("at epoch 50 for the first install and for the regrowths (proxy, not an ablation)")
    for arm in ARMS:
        for seed in SEEDS:
            for layer in ("S2B0", "S3B0", "S0B0"):
                b = budgets.get((arm, seed, layer))
                if b is None:
                    continue
                total = b["first"] + b["regrowth"]
                print(f"   {arm:18s} s{seed} {layer}: first {fmt(b['first'])}  regrowths {fmt(b['regrowth'])}  "
                      f"regrowth share {b['regrowth'] / total:.3f}")

    print("\nStage-B group ablation costs for reference (pt, raw / recalibrated; from final_ablation):")
    for arm in ("first1 (adam)", "rgf1 (adam)", "SGD gf1 (lr0.05)"):
        for seed in SEEDS:
            run = get(arm, seed)
            fa = run["final_ablation"]
            ref = fa["reference"]
            pieces = []
            for name in ("first_installs", "regrowths"):
                group = fa["groups"].get(name)
                if group is None:
                    continue
                if group.get("same_as"):
                    group = fa["groups"][group["same_as"]]
                pieces.append(f"{name}: {100 * (ref['accuracy'] - group['accuracy']):+.2f} / "
                              f"{100 * (ref['recalibrated_accuracy'] - group['recalibrated_accuracy']):+.2f}")
            print(f"   {arm:18s} s{seed}: " + "; ".join(pieces))

    print("\nB4 baseline lr0.005: gain of its installs over time (median over events of the event's median |gamma|)")
    for seed in SEEDS:
        rows = event_states(load("B4 base lr0.005", seed))
        for kind in ("first", "regrowth"):
            sel = [r for r in rows if r["kind"] == kind]
            print(f"   s{seed} {kind:8s} n={len(sel):>2} install {fmt(float(np.median([r['gain_install'] for r in sel])))} "
                  f"+2 {fmt(float(np.median([r['gain_p2'] for r in sel])))} "
                  f"+10 {fmt(float(np.median([r['gain_p10'] for r in sel if r['gain_p10'] is not None])))} "
                  f"ep50 {fmt(float(np.median([r['gain'] for r in sel])))} "
                  f"min ep50 {fmt(min(r['gain'] for r in sel))}")
        e0 = next(r for r in rows if r["event"] == 0)
        print(f"   s{seed} event 0 (S0B0 first install): install {fmt(e0['gain_install'])} +2 {fmt(e0['gain_p2'])} "
              f"+10 {fmt(e0['gain_p10'])} ep50 {fmt(e0['gain'])}")

    print("\nV3 lr0.005 S2B0 regrowths vs first1 tiny regrowths, epoch-50 medians and ranges (pooled over seeds)")
    for arm, layer_filter in (("B4 V3 lr0.005", "S2B0"), ("first1 (adam)", None)):
        sel = []
        for seed in SEEDS:
            sel += [r for r in event_states(get(arm, seed))
                    if r["kind"] == "regrowth" and (layer_filter is None or r["layer"] == layer_filter)]
        gains = [r["gain"] for r in sel]
        deads = [r["dead"] for r in sel]
        fans = [r["fan"] for r in sel]
        print(f"   {arm:18s} {layer_filter or 'all'}: n={len(sel)} gain median {fmt(float(np.median(gains)))} "
              f"[{fmt(min(gains))}, {fmt(max(gains))}]; fan-out median {fmt(float(np.median(fans)))} "
              f"[{fmt(min(fans))}, {fmt(max(fans))}]; dead (>=0.5) {sum(d >= 0.5 for d in deads)}/{len(deads)}; "
              f"dead fraction median {fmt(float(np.median(deads)))}; events with dead fraction 0: "
              f"{sum(d == 0 for d in deads)}")


if __name__ == "__main__":
    main()
