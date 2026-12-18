#!/usr/bin/env python3
"""The 6 dead regrowths of V3 at SGD lr 0.005 (B4): fan-out and dead fraction before the
block's next growth (+2 record), right after it (growth[k+1].channels_after_growth),
one epoch later, and at epoch 50; same for the regrowths of those blocks that stay alive,
to compare with round 4's kill mechanism (the next same-block growth multiplies the
previous tiny regrowth's fan-out)."""
from __future__ import annotations

from common import SEEDS, channel_entry, epoch_record, is_first, layer_name, load, state_at


def main() -> None:
    for seed in SEEDS:
        run = load("B4 V3 lr0.005", seed)
        growth = run["growth"]
        for k, g in enumerate(growth):
            if is_first(g) or k + 1 >= len(growth):
                continue
            nxt = growth[k + 1]
            if nxt["layer_index"] != g["layer_index"]:
                continue
            before = state_at(run, k, 2)
            after = channel_entry(nxt.get("channels_after_growth"), k)
            later = channel_entry((epoch_record(run, nxt["epoch"] + 1) or {}).get("channels"), k)
            end = state_at(run, k, "end")
            factor = after["fan_out_new"] / before["fan_out_new"]
            print(f"s{seed} ev{k:>2} {layer_name(g)} s*={g['amplitude']:<6g} gain@+2 {before['gain_new']:.2e} "
                  f"fan-out +2 {before['fan_out_new']:.3f} -> after ev{k + 1} (s*={nxt['amplitude']:g}) "
                  f"{after['fan_out_new']:.3f} (x{factor:.1f}); dead frac +2 {before['dead_fraction_new']:.2f}, "
                  f"+1 ep after next {later['dead_fraction_new']:.2f}, ep50 {end['dead_fraction_new']:.2f}")


if __name__ == "__main__":
    main()
