"""Q1/Q3 mechanism: install gains, their evolution, and dead regrowths, per run and per event.

For every event: layer, kind (first install / regrowth), s*, added neurons, median |gamma| at install
(growth.channels_installed), at +2 epochs (record of epoch 2(k+1)+2, just before the next growth)
and at epoch 50; fan-out the same; dead flags (per-channel where logged, proxy everywhere).

Run: python3 m1_gains.py > m1_gains.txt
"""
from __future__ import annotations

from typing import Any

import numpy as np

from common import (ARMS, LAYER, SEEDS, channel_record, dead_pc, dead_proxy, fmt, is_first, load,
                    med, stage, table)


def event_rows(arm: str, seed: int) -> list[dict[str, Any]]:
    """One dict per event of a run."""
    run = load(arm, seed)
    out = []
    for k, g in enumerate(run["growth"]):
        e = 2 * (k + 1)
        inst = g["channels_installed"]
        p2 = channel_record(run, e + 2, k)
        end = channel_record(run, 50, k)
        out.append(dict(
            event=k, layer=g["layer_index"], stage=stage(g["layer_index"]), first=is_first(g),
            s=g["amplitude"], added=g["added_neurons"],
            g_inst=inst["gain_new"], g_p2=p2["gain_new"] if p2 else None,
            g_50=end["gain_new"] if end else None,
            f_inst=inst["fan_out_new"], f_p2=p2["fan_out_new"] if p2 else None,
            f_50=end["fan_out_new"] if end else None,
            eg_inst=inst.get("eval_gain_new"),
            dead_p2_pc=dead_pc(p2), dead_50_pc=dead_pc(end),
            dead_p2_px=dead_proxy(p2), dead_50_px=dead_proxy(end),
            df_p2=p2.get("dead_fraction_new") if p2 else None,
            df_50=end.get("dead_fraction_new") if end else None,
        ))
    return out


ROWS = {(arm, s): event_rows(arm, s) for arm in ARMS for s in SEEDS}


def count(flags: list[bool | None]) -> str:
    """'k/n' over non-None flags, '-' if none logged."""
    vals = [f for f in flags if f is not None]
    return f"{sum(vals)}/{len(vals)}" if vals else "-"


print("=" * 100)
print("A. Per run: first installs and regrowths, median over events of the event's median |gamma|")
print("   at install, +2 epochs and epoch 50; dead at +2 and epoch 50 (pc = per-channel >= half;")
print("   px = proxy median beta/median |gamma| < -3); n regrowths with install gain < 0.05")
print("=" * 100)
rows = []
for arm in ARMS:
    for s in SEEDS:
        rr = ROWS[(arm, s)]
        fi = [r for r in rr if r["first"]]
        rg = [r for r in rr if not r["first"]]
        rows.append([
            arm, s, len(fi), fmt(med([r["g_inst"] for r in fi])), fmt(med([r["g_p2"] for r in fi])),
            fmt(med([r["g_50"] for r in fi])), len(rg), fmt(med([r["s"] for r in rg])),
            fmt(med([r["g_inst"] for r in rg])), fmt(med([r["g_p2"] for r in rg])),
            fmt(med([r["g_50"] for r in rg])), sum(r["g_inst"] < 0.05 for r in rg),
            count([r["dead_p2_pc"] for r in rg]), count([r["dead_50_pc"] for r in rg]),
            count([r["dead_p2_px"] for r in rg]), count([r["dead_50_px"] for r in rg]),
        ])
print(table(["arm", "seed", "n first", "first g@inst", "first g+2", "first g50", "n regrow", "regrow s*",
             "regrow g@inst", "regrow g+2", "regrow g50", "regrow g@inst<0.05", "dead+2 pc", "dead50 pc",
             "dead+2 px", "dead50 px"], rows))

print("\nA2. Pooled over seeds")
rows = []
for arm in ARMS:
    rr = [r for s in SEEDS for r in ROWS[(arm, s)]]
    fi = [r for r in rr if r["first"]]
    rg = [r for r in rr if not r["first"]]
    rows.append([arm, len(fi), fmt(med([r["g_inst"] for r in fi])), fmt(med([r["g_50"] for r in fi])),
                 len(rg), fmt(med([r["g_inst"] for r in rg])), fmt(med([r["g_p2"] for r in rg])),
                 fmt(med([r["g_50"] for r in rg])),
                 f"{sum(r['g_inst'] < 0.05 for r in rg)}/{len(rg)}",
                 count([r["dead_p2_pc"] for r in rg]), count([r["dead_50_pc"] for r in rg]),
                 count([r["dead_p2_px"] for r in rg]), count([r["dead_50_px"] for r in rg])])
print(table(["arm", "n first", "first g@inst", "first g50", "n regrow", "regrow g@inst", "regrow g+2",
             "regrow g50", "g@inst<0.05", "dead+2 pc", "dead50 pc", "dead+2 px", "dead50 px"], rows))

print("\nB. By stage of the grown layer (pooled over seeds): regrowths n, median g@inst, g+2, g50,")
print("   s*, dead+2/dead50 (pc where logged, else px)")
rows = []
for arm in ARMS:
    rr = [r for s in SEEDS for r in ROWS[(arm, s)]]
    for st in range(4):
        rg = [r for r in rr if not r["first"] and r["stage"] == st]
        fi = [r for r in rr if r["first"] and r["stage"] == st]
        if not rg and not fi:
            continue
        pc = rg and rg[0]["dead_50_pc"] is not None
        key2, key50 = ("dead_p2_pc", "dead_50_pc") if pc else ("dead_p2_px", "dead_50_px")
        rows.append([arm, st, len(fi), fmt(med([r["g_inst"] for r in fi])), fmt(med([r["g_50"] for r in fi])),
                     len(rg), fmt(med([r["s"] for r in rg])), fmt(med([r["g_inst"] for r in rg])),
                     fmt(med([r["g_p2"] for r in rg])), fmt(med([r["g_50"] for r in rg])),
                     count([r[key2] for r in rg]), count([r[key50] for r in rg]), "pc" if pc else "px"])
print(table(["arm", "stage", "n first", "first g@inst", "first g50", "n regrow", "s*", "g@inst", "g+2",
             "g50", "dead+2", "dead50", "method"], rows))

print("\nC. Per event, B6 V3 runs and V3 partners: layer, kind, s*, added, g@inst, g+2, g50, fan-out@inst,")
print("   fan-out 50, dead fraction +2 / 50 (pc) or proxy flags")
for arm in ("V3-train", "V3-eval", "V3"):
    for s in SEEDS:
        print(f"\n  {arm} seed {s}")
        rows = []
        for r in ROWS[(arm, s)]:
            dead = (f"{fmt(r['df_p2'], 2)} / {fmt(r['df_50'], 2)}" if r["df_50"] is not None
                    else f"px {r['dead_p2_px']} / {r['dead_50_px']}")
            rows.append([r["event"], LAYER[r["layer"]], "first" if r["first"] else "re", r["s"], r["added"],
                         fmt(r["g_inst"]), fmt(r["g_p2"]), fmt(r["g_50"]), fmt(r["f_inst"]), fmt(r["f_50"]),
                         dead])
        print(table(["ev", "layer", "kind", "s*", "added", "g@inst", "g+2", "g50", "fan@inst", "fan50",
                     "dead +2 / 50"], rows))

print("\nD. Regrowth install gain vs stage and s*: pooled B6 V3 runs (both modes) and V3 partners,")
print("   median of g@inst / s* (= the new channels' pre-norm std sigma under identity init)")
rows = []
for arm in ("V3-train", "V3-eval", "V3"):
    rr = [r for s in SEEDS for r in ROWS[(arm, s)]]
    for st in range(4):
        sub = [r for r in rr if r["stage"] == st and r["s"] > 0]
        if not sub:
            continue
        fi = [r["g_inst"] / r["s"] for r in sub if r["first"]]
        rg = [r["g_inst"] / r["s"] for r in sub if not r["first"]]
        rows.append([arm, st, len(fi), fmt(med(fi)), len(rg), fmt(med(rg))])
print(table(["arm", "stage", "n first", "first g/s*", "n regrow", "regrow g/s*"], rows))

print("\nE. Regrowth install gain thresholds (pooled per arm): share with g@inst >= 0.05, >= 0.2, >= 0.5;")
print("   among regrowths installed at g@inst < 0.05: dead+2 and dead50 (pc or px)")
rows = []
for arm in ARMS:
    rr = [r for s in SEEDS for r in ROWS[(arm, s)] if not r["first"]]
    small = [r for r in rr if r["g_inst"] < 0.05]
    big = [r for r in rr if r["g_inst"] >= 0.05]
    pc = rr and rr[0]["dead_50_pc"] is not None
    key2, key50 = ("dead_p2_pc", "dead_50_pc") if pc else ("dead_p2_px", "dead_50_px")
    rows.append([arm, len(rr), sum(r["g_inst"] >= 0.05 for r in rr), sum(r["g_inst"] >= 0.2 for r in rr),
                 sum(r["g_inst"] >= 0.5 for r in rr), count([r[key2] for r in small]),
                 count([r[key50] for r in small]), count([r[key2] for r in big]), count([r[key50] for r in big]),
                 "pc" if pc else "px"])
print(table(["arm", "n regrow", ">=0.05", ">=0.2", ">=0.5", "small: dead+2", "small: dead50", "big: dead+2",
             "big: dead50", "method"], rows))

print("\nF. Grown channels by install gain class (pooled per arm, added neurons): first installs, regrowths")
print("   at g@inst >= 0.05, regrowths at g@inst < 0.05; and channels of regrowths dead at epoch 50")
rows = []
for arm in ARMS:
    for s in SEEDS:
        rr = ROWS[(arm, s)]
        fi = sum(r["added"] for r in rr if r["first"])
        big = sum(r["added"] for r in rr if not r["first"] and r["g_inst"] >= 0.05)
        small = sum(r["added"] for r in rr if not r["first"] and r["g_inst"] < 0.05)
        pc = rr[0]["dead_50_pc"] is not None
        key = "dead_50_pc" if pc else "dead_50_px"
        dead_ch = sum(r["added"] for r in rr if not r["first"] and r[key])
        rows.append([arm, s, fi, big, small, dead_ch, "pc" if pc else "px"])
print(table(["arm", "seed", "first-install ch", "regrow ch g>=0.05", "regrow ch g<0.05", "regrow ch dead50",
             "method"], rows))
