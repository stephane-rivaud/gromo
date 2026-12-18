"""B6 held-out reliability of the drop choice, per run (12 runs x 20 events).

Run as: python3 b6_heldout.py > b6_heldout.txt

Per event, in the run's own selection mode m (train: installed train-mode loss; eval: eval-mode loss),
at each candidate's best amplitude from TINY's eval-mode search on the scoring images:
- in-sample drop d[i]  = loss_before_m - loss_best_m[i]               (scoring images; = selection.drops)
- held-out drop  h[i]  = held_out_loss_before_m - held_out_loss_best_m[i]   (2048 disjoint training images)
- advantage on held-out = h[chosen] - h[TINY free choice]  (0 when they agree)
Rule (fixed): the drop selection is reliable if the mean advantage over a run's 20 events is > 0 in every run.
Also: top-1 held-out agreement (chosen layer in the held-out argmax set over the eligible candidates; exact
ties kept), the shrinkage of the chosen drop d[c] - h[c] and its ratio h[c]/d[c], and the in-sample
advantage d[c] - d[f] against the held-out advantage.
"""

from __future__ import annotations

import math
import statistics

from b6_common import MODES, SEEDS, VARIANTS, b6_path, load


def drops(search: dict, mode: str, held_out: bool) -> list[float]:
    """Per-candidate drop in one mode, on the scoring or the held-out images."""
    prefix = "held_out_" if held_out else ""
    after_key = "loss_best_train_installed" if mode == "train" else "loss_best_eval"
    before = search[f"{prefix}loss_before_{mode}"]
    return [before - x for x in search[f"{prefix}{after_key}"]]


def main() -> None:
    """Print the per-run held-out table and the verdict per mode."""
    print("B6 held-out reliability (own selection mode first; other mode as a cross-check)")
    print("=" * 110)
    images = set()
    nonfinite = 0
    verdict_runs = {m: [] for m in MODES}
    pooled = {m: {"ratio": [], "shrink": [], "adv_in": [], "adv_out": []} for m in MODES}
    for m in MODES:
        other = "eval" if m == "train" else "train"
        print(f"\nselect-by drop-{m}")
        print(f"{'run':22s} {'agree':>5s} {'mean adv h(c)-h(f)':>18s} {'+/0/-':>8s} {'mean adv d(c)-d(f)':>18s} {'med adv h':>9s} "
              f"{'kept':>6s} {'top1 c':>6s} {'top1 f':>6s} {'mean rank c':>11s} {'med d(c)':>9s} {'med h(c)':>9s} "
              f"{'med shrink':>10s} {'med h/d':>7s} {'adv other mode':>14s}")
        for v in VARIANTS:
            for s in SEEDS:
                run = load(b6_path(v, s, m))
                adv_out, adv_in, adv_other = [], [], []
                top1_c = top1_f = agree = 0
                ranks, d_c, h_c, shrink, ratio = [], [], [], [], []
                for record in run["growth"]:
                    search = record["line_search_all"]
                    images.add(search["held_out_images"])
                    c, f = record["layer_index"], record["free_choice_index"]
                    d = drops(search, m, False)
                    h = drops(search, m, True)
                    h_other = drops(search, other, True)
                    if not all(math.isfinite(x) for x in d + h + h_other):
                        nonfinite += 1
                    assert all(a == b for a, b in zip(d, record["selection"]["drops"]))
                    eligible = record["selection"]["eligible"]
                    agree += c == f
                    adv_out.append(h[c] - h[f])
                    adv_in.append(d[c] - d[f])
                    adv_other.append(h_other[c] - h_other[f])
                    best_h = max(h[i] for i in eligible)
                    top1_c += h[c] == best_h
                    top1_f += h[f] == best_h
                    ranks.append(1 + sum(h[i] > h[c] for i in eligible))
                    d_c.append(d[c])
                    h_c.append(h[c])
                    shrink.append(d[c] - h[c])
                    ratio.append(h[c] / d[c])
                mean_out = statistics.mean(adv_out)
                mean_in = statistics.mean(adv_in)
                verdict_runs[m].append((v, s, mean_out))
                pooled[m]["ratio"] += ratio
                pooled[m]["shrink"] += shrink
                pooled[m]["adv_in"] += adv_in
                pooled[m]["adv_out"] += adv_out
                signs = (sum(x > 0 for x in adv_out), sum(x == 0 for x in adv_out), sum(x < 0 for x in adv_out))
                kept = mean_out / mean_in if mean_in else float("nan")
                print(f"{v + ' seed ' + str(s):22s} {agree:>5d} {mean_out:>+18.5f} {'/'.join(map(str, signs)):>8s} "
                      f"{mean_in:>+18.5f} {statistics.median(adv_out):>+9.5f} {kept:>6.2f} {top1_c:>3d}/20 {top1_f:>3d}/20 {statistics.mean(ranks):>11.2f} "
                      f"{statistics.median(d_c):>9.5f} {statistics.median(h_c):>9.5f} {statistics.median(shrink):>+10.5f} "
                      f"{statistics.median(ratio):>7.2f} {statistics.mean(adv_other):>+14.5f}")
        positives = [x for _, _, x in verdict_runs[m]]
        n_pos = sum(x > 0 for x in positives)
        print(f"  -> mean held-out advantage > 0 in {n_pos} of 6 runs: "
              f"{'RELIABLE' if n_pos == 6 else 'NOT RELIABLE by the rule'}")
        for v in VARIANTS:
            sub = [x for vv, _, x in verdict_runs[m] if vv == v]
            print(f"     {v}: {sum(x > 0 for x in sub)} of 3")
        p = pooled[m]
        print(f"  pooled over 120 events: median h(c)/d(c) {statistics.median(p['ratio']):.2f} "
              f"(IQR {statistics.quantiles(p['ratio'], n=4)[0]:.2f}-{statistics.quantiles(p['ratio'], n=4)[2]:.2f}), "
              f"median shrink d(c)-h(c) {statistics.median(p['shrink']):+.5f}, "
              f"mean in-sample advantage {statistics.mean(p['adv_in']):+.5f} vs held-out {statistics.mean(p['adv_out']):+.5f} "
              f"({statistics.mean(p['adv_out']) / statistics.mean(p['adv_in']):.2f} kept); "
              f"held-out advantage > 0 at {sum(x > 0 for x in p['adv_out'])}, = 0 at {sum(x == 0 for x in p['adv_out'])}, "
              f"< 0 at {sum(x < 0 for x in p['adv_out'])} of 120 events")
    print(f"\nheld_out_images values: {sorted(images)}; events with a non-finite drop: {nonfinite}")
    print("Columns: agree = events where chosen == TINY's choice; +/0/- = events with held-out advantage >0, =0, <0;")
    print("med adv h = median over the 20 events of h(c)-h(f);")
    print("kept = mean held-out advantage / mean in-sample advantage; top1 c / f = chosen / TINY's layer is the held-out best;")
    print("mean rank c = mean held-out rank of the chosen layer among the eligible (1 = best, ties share the better rank);")
    print("adv other mode = mean held-out advantage measured in the other mode's loss.")


if __name__ == "__main__":
    main()
