"""Context for heldout.py: which layers TINY and the drop selection pick, and how many
candidates have a positive own-mode in-sample drop per event (B6 runs, events 0-19).

    python3 context.py > context.txt
"""

from __future__ import annotations

import statistics
from collections import Counter

from heldout import LAYER_SHORT, MODES, SEEDS, VARIANTS, event_rows, run_path


def main() -> None:
    """Print per-run choice counts and positive-drop counts."""
    for mode in MODES:
        for variant in VARIANTS:
            for seed in SEEDS:
                rows = event_rows(run_path(variant, seed, mode), mode)
                chosen = Counter(LAYER_SHORT[r["chosen"]] for r in rows)
                tiny = Counter(LAYER_SHORT[r["tiny"]] for r in rows)
                npos = [sum(d > 0 for d in r["din"][mode]) for r in rows]
                npos_train = [sum(d > 0 for d in r["din"]["train"]) for r in rows]
                tiny_pos_train = sum(r["din"]["train"][r["tiny"]] > 0 for r in rows)
                print(f"drop-{mode:5s} {variant:8s} s{seed}: chosen {dict(chosen.most_common())}")
                print(f"{'':27s}TINY   {dict(tiny.most_common())}")
                print(f"{'':27s}candidates with positive own-mode drop per event: min {min(npos)} median {statistics.median(npos)}; "
                      f"positive train drop: min {min(npos_train)} median {statistics.median(npos_train)}; TINY train drop > 0 at {tiny_pos_train}/20")
                print(f"{'':27s}event-0 chosen {LAYER_SHORT[rows[0]['chosen']]}, TINY {LAYER_SHORT[rows[0]['tiny']]}; "
                      f"held-out advantage at event 0 {rows[0]['hout'][mode][rows[0]['chosen']] - rows[0]['hout'][mode][rows[0]['tiny']]:+.5f}")

    print("\nbest-score set (exact max of first_order_improvements) contains a stage-0 layer:")
    for mode in MODES:
        n = s0 = 0
        for variant in VARIANTS:
            for seed in SEEDS:
                rows = event_rows(run_path(variant, seed, mode), mode)
                c = sum(bool(set(r["score_set"]) & {0, 4}) for r in rows)
                print(f"  drop-{mode:5s} {variant:8s} s{seed}: {c}/20")
                n += len(rows)
                s0 += c
        print(f"  drop-{mode} pooled: {s0}/{n}")
    print("\nrelative give-up on disagreement events: (drop(chosen) - drop(TINY)) / drop(chosen), own mode")
    for mode in MODES:
        for variant in VARIANTS:
            rel = []
            for seed in SEEDS:
                for r in event_rows(run_path(variant, seed, mode), mode):
                    if r["chosen"] != r["tiny"]:
                        dc = r["din"][mode][r["chosen"]]
                        rel.append((dc - r["din"][mode][r["tiny"]]) / dc)
            print(f"  drop-{mode:5s} {variant:8s}: n={len(rel)} median {statistics.median(rel):.3f} "
                  f"quartiles {statistics.quantiles(rel, n=4)[0]:.3f}-{statistics.quantiles(rel, n=4)[2]:.3f}")


if __name__ == "__main__":
    main()
