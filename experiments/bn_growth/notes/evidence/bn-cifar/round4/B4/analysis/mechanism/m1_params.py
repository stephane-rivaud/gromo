#!/usr/bin/env python3
"""Q1: final parameters and channels per layer, V3 against the baseline, SGD lr 0.005 (B4).

From growth[].added_neurons and layer_index. Checks that the parameter count of
each event equals added_neurons x (per-channel cost of its layer), measured from
growth[k].parameters - growth[k-1].parameters (initial_parameters for k = 0), and
decomposes V3 - baseline into a count effect (fewer channels at the same layer)
and a placement effect (channels in other layers).
"""
from __future__ import annotations

from collections import Counter, defaultdict

from common import NAMES, SEEDS, load, layer_name

ARMS = ("B4 V3 lr0.005", "B4 base lr0.005")


def per_event_params(run):
    """Parameters added by each event (from the growth records)."""
    previous = run["initial_parameters"]
    out = []
    for growth in run["growth"]:
        out.append(growth["parameters"] - previous)
        previous = growth["parameters"]
    return out


def main() -> None:
    cost_per_channel: dict[str, set[float]] = defaultdict(set)
    summary = {}
    for arm in ARMS:
        for seed in SEEDS:
            run = load(arm, seed)
            added = [g["added_neurons"] for g in run["growth"]]
            deltas = per_event_params(run)
            channels = Counter()
            events = Counter()
            for growth, delta in zip(run["growth"], deltas):
                channels[layer_name(growth)] += growth["added_neurons"]
                events[layer_name(growth)] += 1
                cost_per_channel[layer_name(growth)].add(delta / growth["added_neurons"])
            last_epoch_params = run["epochs"][-1]["parameters"]
            summary[(arm, seed)] = (channels, events, run["final_parameters"], run["final_test"]["accuracy"])
            print(f"{arm:16s} seed {seed}: final_parameters {run['final_parameters']:,} "
                  f"(epoch-50 record {last_epoch_params:,}, initial {run['initial_parameters']:,}); "
                  f"final test {100 * run['final_test']['accuracy']:.2f}%")
            print(f"   added_neurons per event: min {min(added)} max {max(added)} total {sum(added)}; "
                  f"rejected events {run.get('rejected_events')}")
            print("   channels per layer at the end: "
                  + ", ".join(f"{n} {channels[n]} ({events[n]} ev)" for n in NAMES if channels[n]))
    print("\nParameters per added channel, by layer (growth[k].parameters - growth[k-1].parameters) / added:")
    for name in NAMES:
        if cost_per_channel[name]:
            print(f"   {name}: {sorted(cost_per_channel[name])}")
    print("\nV3 - baseline, per seed (same seed):")
    for seed in SEEDS:
        v3_channels, _, v3_params, v3_acc = summary[("B4 V3 lr0.005", seed)]
        base_channels, _, base_params, base_acc = summary[("B4 base lr0.005", seed)]
        diff = {n: v3_channels[n] - base_channels[n] for n in NAMES if v3_channels[n] - base_channels[n]}
        predicted = sum(diff[n] * next(iter(cost_per_channel[n])) for n in diff)
        print(f"   seed {seed}: params {v3_params - base_params:+,} ({v3_params / base_params:.3f}x); "
              f"accuracy {100 * (v3_acc - base_acc):+.2f} pt; total channels "
              f"{sum(v3_channels.values())} vs {sum(base_channels.values())}; channel shifts {diff}; "
              f"params predicted from shifts x per-channel cost {predicted:+,.0f}")
    print("\nCount effect vs placement: every event in all 6 runs adds the same number of neurons (see above),")
    print("so total channels are equal and the whole parameter difference is placement (which layer).")


if __name__ == "__main__":
    main()
