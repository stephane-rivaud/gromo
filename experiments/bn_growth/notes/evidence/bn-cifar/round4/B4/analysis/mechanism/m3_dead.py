#!/usr/bin/env python3
"""Q3: dead regrowths (round-4 definition) at +1, +2 epochs after install and at epoch 50.

V3 at SGD lr 0.005 (B4) against V3 at SGD lr 0.05 (round 3, idx 38-40), with the
baselines for context (B4 baseline per-channel; round-2 SGD baseline lr 0.05 only
has the proxy). Also: the dead fraction per dead event, its layer, its order in
the block, and the s* of the block's next growth (round-4 kill mechanism: the
block's next growth rewrites the regrowth's conv2 columns by -s*^2 dW).
"""
from __future__ import annotations

from common import SEEDS, is_dead, is_first, layer_name, load, state_at

ARMS = ("B4 V3 lr0.005", "r3 V3 lr0.05", "B4 base lr0.005", "r2 base lr0.05")


def proxy(entry):
    """Round-2 proxy: median beta / median |gamma| < -3."""
    if entry is None or not entry.get("gain_new") or entry.get("bias_new") is None:
        return None
    return entry["bias_new"] / entry["gain_new"] < -3


def main() -> None:
    print("dead = dead_fraction_new >= 0.5 (per-channel beta/|gamma| < -3); 'proxy' where the run lacks it.")
    print("+1/+2 = epoch records 1 and 2 epochs after install (+2 = just before the next growth).\n")
    totals = {}
    for arm in ARMS:
        for seed in SEEDS:
            run = load(arm, seed)
            regrowths = [k for k, g in enumerate(run["growth"]) if not is_first(g)]
            firsts = [k for k, g in enumerate(run["growth"]) if is_first(g)]
            counts = {}
            method = None
            for label, offset in (("+1", 1), ("+2", 2), ("ep50", "end")):
                flags = []
                for k in regrowths:
                    dead, method = is_dead(state_at(run, k, offset))
                    flags.append(bool(dead))
                counts[label] = sum(flags)
            within2 = sum(
                1 for k in regrowths
                if is_dead(state_at(run, k, 1))[0] or is_dead(state_at(run, k, 2))[0]
            )
            proxy_end = sum(bool(proxy(state_at(run, k, "end"))) for k in regrowths)
            first_dead = sum(bool(is_dead(state_at(run, k, "end"))[0]) for k in firsts)
            totals.setdefault(arm, [0, 0, 0, 0, 0])
            t = totals[arm]
            t[0] += len(regrowths); t[1] += counts["+2"]; t[2] += counts["ep50"]; t[3] += within2; t[4] += proxy_end
            print(f"{arm:16s} s{seed}: regrowths {len(regrowths):>2}  dead +1 {counts['+1']:>2}  +2 {counts['+2']:>2}  "
                  f"within 2 ep {within2:>2}  ep50 {counts['ep50']:>2}  (method {method}; proxy ep50 {proxy_end:>2})  "
                  f"first installs dead ep50 {first_dead}/{len(firsts)}")
            seen: dict[str, int] = {}
            for k, g in enumerate(run["growth"]):
                seen[layer_name(g)] = seen.get(layer_name(g), 0) + 1
                if is_first(g):
                    continue
                end = state_at(run, k, "end")
                dead, _ = is_dead(end)
                if dead:
                    nxt = next((j for j in range(k + 1, len(run["growth"]))
                                if run["growth"][j]["layer_index"] == g["layer_index"]), None)
                    nxt_s = run["growth"][nxt]["amplitude"] if nxt is not None else None
                    print(f"      dead at ep50: ev{k} {layer_name(g)} regrowth #{seen[layer_name(g)] - 1} of block, "
                          f"s*={g['amplitude']:g}, dead_frac={end.get('dead_fraction_new')}, "
                          f"next same-block growth ev{nxt} s*={nxt_s}")
    print("\nPooled over seeds: regrowths, dead +2, dead ep50, dead within 2 epochs (+1 or +2), proxy dead ep50")
    for arm, t in totals.items():
        print(f"   {arm:16s}: n={t[0]}  dead +2 {t[1]}  dead ep50 {t[2]}  within 2 ep {t[3]}  proxy ep50 {t[4]}")


if __name__ == "__main__":
    main()
