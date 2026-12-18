"""B6 held-out reliability and quality of the drop selection (round 4, indices 159-170).

Reads the 12 B6 runs (Adam, eval scoring, free, 50 epochs, events 0-19) and writes stdout only:

    python3 heldout.py > heldout.txt

Layer order 0 S0B0, 1 S1B0, 2 S2B0, 3 S3B0, 4 S0B1, 5 S1B1, 6 S2B1, 7 S3B1.

Definitions (per event k, ls = growth[k].line_search_all, all at each candidate's own best
amplitude s*_i, which TINY's eval-mode line search picks on the scoring images):
- in-sample drop, eval:  ls.loss_before_eval  - ls.loss_best_eval[i]
- in-sample drop, train: ls.loss_before_train - ls.loss_best_train_installed[i]
  (this is exactly selection.drops in the run's own mode; checked bit-equal below)
- held-out drop, eval:   ls.held_out_loss_before_eval  - ls.held_out_loss_best_eval[i]
- held-out drop, train:  ls.held_out_loss_before_train - ls.held_out_loss_best_train_installed[i]
- "own mode" = the run's selection mode (selection.mode; drop-train runs -> train, drop-eval -> eval).
- chosen c = growth[k].layer_index (the drop selection); TINY t = growth[k].free_choice_index.
- (1) held-out advantage = held-out drop(c) - held-out drop(t) in own mode; exactly 0 when c == t.
  Rule (design doc): reliable in a run if its mean over events 0-19 is > 0; overall if every run.
- (2) held-out best = lowest index among the layers with the maximal held-out own-mode drop
  (over all 8 layers; the same over eligible layers only is checked). Top-1 agreement: c == it.
- (3) shrinkage of a layer = in-sample drop - held-out drop (own mode).
- (4) in-sample advantage = in-sample drop(c) - in-sample drop(t) (own mode).
- (5) round-4 convention (q1b.py): best-score set = layers whose first_order_improvements equal
  the max exactly; best-drop set likewise per mode, over all 8 layers; agreement = the two sets
  intersect; uniform-random expectation = sum over events of |best-drop set| / 8.
- (6) other mode o (eval for drop-train runs, train for drop-eval runs): rank of c by in-sample
  drop in mode o among all 8 layers, competition ranking 1 + #(layers with a strictly larger
  drop), so the bit-equal 0/4 tie of two empty stage-0 blocks shares a rank.
"""

from __future__ import annotations

import json
import math
import os
import statistics
from collections import Counter

RUN_DIR = (
    "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/"
    "evidence/bn-cifar/round4/B6/runs"
)
LAYER_SHORT = ["S0B0", "S1B0", "S2B0", "S3B0", "S0B1", "S1B1", "S2B1", "S3B1"]
MODES = ("train", "eval")
VARIANTS = ("V3", "baseline")
SEEDS = (0, 1, 2)


def run_path(variant: str, seed: int, mode: str) -> str:
    """Path of one B6 run JSON."""
    return os.path.join(
        RUN_DIR, f"resnet18_adam_{variant}_eval_seed{seed}_lsall_seldrop-{mode}.json"
    )


def in_sample_drops(ls: dict, mode: str) -> list[float]:
    """In-sample drop of every candidate in one mode."""
    after = ls["loss_best_train_installed"] if mode == "train" else ls["loss_best_eval"]
    return [ls[f"loss_before_{mode}"] - loss for loss in after]


def held_out_drops(ls: dict, mode: str) -> list[float]:
    """Held-out drop of every candidate in one mode."""
    after = (
        ls["held_out_loss_best_train_installed"] if mode == "train" else ls["held_out_loss_best_eval"]
    )
    return [ls[f"held_out_loss_before_{mode}"] - loss for loss in after]


def argmax_set(values: list[float], indices: list[int] | None = None) -> list[int]:
    """Indices whose value equals the maximum exactly (restricted to ``indices`` if given)."""
    pool = list(range(len(values))) if indices is None else indices
    best = max(values[i] for i in pool)
    return [i for i in pool if values[i] == best]


def rank_of(values: list[float], index: int) -> int:
    """Competition rank (1 = best) of ``index`` by ``values``, larger is better."""
    return 1 + sum(1 for v in values if v > values[index])


def describe(values: list[float], digits: int = 5) -> str:
    """Mean, SE, median, sign counts of a list."""
    n = len(values)
    if n == 0:
        return "n=0"
    mean = statistics.fmean(values)
    se = statistics.stdev(values) / math.sqrt(n) if n > 1 else float("nan")
    median = statistics.median(values)
    pos = sum(v > 0 for v in values)
    neg = sum(v < 0 for v in values)
    zero = n - pos - neg
    return (
        f"mean {mean:+.{digits}f} (SE {se:.{digits}f}) median {median:+.{digits}f} "
        f"| >0 {pos}/{n} <0 {neg}/{n} =0 {zero}/{n}"
    )


def event_rows(path: str, mode: str) -> list[dict]:
    """Per-event quantities of one run, with integrity checks."""
    data = json.load(open(path))
    assert data["status"] == "done", path
    assert data["config"]["select_by"] == f"drop-{mode}", path
    assert data["config"]["held_out_search"] is True, path
    growth = data["growth"]
    assert len(growth) == 20, path
    other = "eval" if mode == "train" else "train"
    rows = []
    for k, g in enumerate(growth):
        ls = g["line_search_all"]
        sel = g["selection"]
        assert sel["mode"] == mode and sel["selected_by"] == f"drop-{mode}", (path, k)
        assert g["forced"] is False and g["rejected"] is False, (path, k)
        assert ls["held_out_images"] == 2048, (path, k)
        din = {m: in_sample_drops(ls, m) for m in MODES}
        hout = {m: held_out_drops(ls, m) for m in MODES}
        # selection.drops equals the recomputed own-mode in-sample drop, bit for bit
        assert sel["drops"] == din[mode], (path, k)
        eligible = [i for i, a in enumerate(ls["best_amplitude"]) if a > 0]
        assert sel["eligible"] == eligible, (path, k)
        chosen = g["layer_index"]
        expected = max(eligible, key=lambda i: (din[mode][i], -i))
        assert chosen == expected, (path, k, chosen, expected)
        tiny = g["free_choice_index"]
        score = g["first_order_improvements"]
        score_set = argmax_set(score)
        assert tiny == min(score_set), (path, k, tiny, score_set)
        held_best_all = min(argmax_set(hout[mode]))
        held_best_elig = min(argmax_set(hout[mode], eligible))
        rows.append(
            dict(
                k=k, chosen=chosen, tiny=tiny, eligible=eligible,
                tiny_eligible=tiny in eligible, din=din, hout=hout, mode=mode, other=other,
                score_set=score_set, held_best_all=held_best_all, held_best_elig=held_best_elig,
                n_eligible=len(eligible),
                rho={m: spearman(score, din[m]) for m in MODES},
            )
        )
    return rows


def main() -> None:
    """Print the six analyses per run, per group and pooled."""
    runs = {}
    for mode in MODES:
        for variant in VARIANTS:
            for seed in SEEDS:
                runs[(mode, variant, seed)] = event_rows(run_path(variant, seed, mode), mode)
    print("Integrity: 12 runs x 20 events; selection.drops == recomputed own-mode drop (bit-equal),")
    print("eligible == {s* > 0}, chosen == argmax eligible drop (lowest index on ties), TINY ==")
    print("lowest argmax of first_order_improvements, forced/rejected false, 2048 held-out images: all passed.")
    n_not_all_elig = sum(r["n_eligible"] < 8 for rows in runs.values() for r in rows)
    n_tiny_inelig = sum(not r["tiny_eligible"] for rows in runs.values() for r in rows)
    n_hb_diff = sum(r["held_best_all"] != r["held_best_elig"] for rows in runs.values() for r in rows)
    print(f"Events with fewer than 8 eligible: {n_not_all_elig}/240; TINY's choice ineligible (s*=0): {n_tiny_inelig}/240;")
    print(f"held-out best over all 8 != over eligible: {n_hb_diff}/240")

    # ---------------- (1) held-out advantage of chosen over TINY ----------------
    print("\n=== (1) held-out drop(chosen) - held-out drop(TINY), own mode, events 0-19 ===")
    verdicts = {}
    pooled = {m: [] for m in MODES}
    pooled_dis = {m: [] for m in MODES}
    for (mode, variant, seed), rows in runs.items():
        diffs = []
        dis = []
        for r in rows:
            if r["chosen"] == r["tiny"]:
                diffs.append(0.0)
            else:
                d = r["hout"][mode][r["chosen"]] - r["hout"][mode][r["tiny"]]
                diffs.append(d)
                dis.append(d)
        mean = statistics.fmean(diffs)
        verdicts[(mode, variant, seed)] = mean > 0
        pooled[mode] += diffs
        pooled_dis[mode] += dis
        print(f"drop-{mode:5s} {variant:8s} s{seed}: all 20 {describe(diffs)} -> {'positive' if mean > 0 else 'NOT positive'}")
        print(f"{'':27s}disagreement events only ({len(dis)}): {describe(dis)}")
    for mode in MODES:
        print(f"pooled drop-{mode}: all {describe(pooled[mode])}")
        print(f"pooled drop-{mode}: disagreement only {describe(pooled_dis[mode])}")
    for mode in MODES:
        for variant in VARIANTS:
            vals = [statistics.fmean(
                [0.0 if r['chosen'] == r['tiny'] else r['hout'][mode][r['chosen']] - r['hout'][mode][r['tiny']]
                 for r in runs[(mode, variant, s)]]) for s in SEEDS]
            print(f"  run means drop-{mode} {variant}: " + ", ".join(f"{v:+.5f}" for v in vals))
    n_pos = sum(verdicts.values())
    print(f"Rule: positive mean in {n_pos}/12 runs "
          f"(drop-train {sum(v for k, v in verdicts.items() if k[0]=='train')}/6, "
          f"drop-eval {sum(v for k, v in verdicts.items() if k[0]=='eval')}/6) -> overall "
          f"{'reliable' if n_pos == 12 else 'NOT reliable by the rule'}")

    # relative size: held-out advantage over held-out drop of TINY's choice
    print("\n  context: held-out own-mode drop of chosen and TINY (means over events 0-19)")
    for (mode, variant, seed), rows in runs.items():
        hc = [r["hout"][mode][r["chosen"]] for r in rows]
        ht = [r["hout"][mode][r["tiny"]] for r in rows]
        hb = [r["hout"][mode][r["held_best_all"]] for r in rows]
        print(f"  drop-{mode:5s} {variant:8s} s{seed}: held-out drop chosen mean {statistics.fmean(hc):.5f} "
              f"median {statistics.median(hc):.5f} | TINY mean {statistics.fmean(ht):.5f} median {statistics.median(ht):.5f} "
              f"| held-out best mean {statistics.fmean(hb):.5f}")
    for mode in MODES:
        rows = [r for (m, _v, _s), rr in runs.items() if m == mode for r in rr]
        hc = [r["hout"][mode][r["chosen"]] for r in rows]
        ht = [r["hout"][mode][r["tiny"]] for r in rows]
        hb = [r["hout"][mode][r["held_best_all"]] for r in rows]
        regret_c = [b - c for b, c in zip(hb, hc)]
        regret_t = [b - t for b, t in zip(hb, ht)]
        print(f"  pooled drop-{mode}: held-out drop chosen mean {statistics.fmean(hc):.5f}, TINY {statistics.fmean(ht):.5f}, "
              f"held-out best {statistics.fmean(hb):.5f}; held-out regret (best - layer) chosen mean "
              f"{statistics.fmean(regret_c):.5f} median {statistics.median(regret_c):.5f}, TINY mean "
              f"{statistics.fmean(regret_t):.5f} median {statistics.median(regret_t):.5f}")

    # ---------------- (2) top-1 held-out agreement ----------------
    print("\n=== (2) chosen layer == held-out best (own mode, all 8 layers, ties to lowest index) ===")
    for mode in MODES:
        tot_c = tot_t = tot_n = 0
        ranks_c = []
        ranks_t = []
        for variant in VARIANTS:
            for seed in SEEDS:
                rows = runs[(mode, variant, seed)]
                ac = sum(r["chosen"] == r["held_best_all"] for r in rows)
                at = sum(r["tiny"] == r["held_best_all"] for r in rows)
                rc = [rank_of(r["hout"][mode], r["chosen"]) for r in rows]
                rt = [rank_of(r["hout"][mode], r["tiny"]) for r in rows]
                ranks_c += rc
                ranks_t += rt
                tot_c += ac
                tot_t += at
                tot_n += len(rows)
                print(f"drop-{mode:5s} {variant:8s} s{seed}: chosen {ac}/20, TINY {at}/20; held-out rank of chosen "
                      f"mean {statistics.fmean(rc):.2f} {dict(sorted(Counter(rc).items()))}")
        print(f"pooled drop-{mode}: chosen {tot_c}/{tot_n} = {100*tot_c/tot_n:.1f}% (1/8 = 12.5%, expected {tot_n/8:.1f}); "
              f"TINY {tot_t}/{tot_n} = {100*tot_t/tot_n:.1f}%")
        print(f"   held-out rank of chosen: mean {statistics.fmean(ranks_c):.2f} median {statistics.median(ranks_c)} "
              f"{dict(sorted(Counter(ranks_c).items()))}; TINY: mean {statistics.fmean(ranks_t):.2f} "
              f"{dict(sorted(Counter(ranks_t).items()))}; uniform random mean 4.5")
    # chance with ties: expected agreement of a uniform pick with the held-out best set
    for mode in MODES:
        rows = [r for (m, _v, _s), rr in runs.items() if m == mode for r in rr]
        exp = sum(len(argmax_set(r["hout"][mode])) / 8 for r in rows)
        elig_exp = sum(1 / r["n_eligible"] for r in rows)
        print(f"   drop-{mode}: uniform-random expectation with ties {exp:.2f}/{len(rows)}; uniform over eligible {elig_exp:.2f}/{len(rows)}")

    # ---------------- (3) shrinkage ----------------
    print("\n=== (3) shrinkage = in-sample drop - held-out drop (own mode) ===")
    for mode in MODES:
        all_c, all_t, all_c_dis, all_t_dis, all_other = [], [], [], [], []
        for variant in VARIANTS:
            for seed in SEEDS:
                rows = runs[(mode, variant, seed)]
                sc = [r["din"][mode][r["chosen"]] - r["hout"][mode][r["chosen"]] for r in rows]
                st = [r["din"][mode][r["tiny"]] - r["hout"][mode][r["tiny"]] for r in rows]
                sc_d = [r["din"][mode][r["chosen"]] - r["hout"][mode][r["chosen"]] for r in rows if r["chosen"] != r["tiny"]]
                st_d = [r["din"][mode][r["tiny"]] - r["hout"][mode][r["tiny"]] for r in rows if r["chosen"] != r["tiny"]]
                # every eligible non-chosen candidate (no selection on the scoring-image drop)
                so = [r["din"][mode][i] - r["hout"][mode][i] for r in rows for i in r["eligible"] if i != r["chosen"]]
                all_c += sc
                all_t += st
                all_c_dis += sc_d
                all_t_dis += st_d
                all_other += so
                print(f"drop-{mode:5s} {variant:8s} s{seed}: chosen mean {statistics.fmean(sc):+.5f} median {statistics.median(sc):+.5f} "
                      f"| TINY mean {statistics.fmean(st):+.5f} median {statistics.median(st):+.5f} "
                      f"| non-chosen eligible mean {statistics.fmean(so):+.5f} median {statistics.median(so):+.5f}")
        print(f"pooled drop-{mode}, events 0-19 (n={len(all_c)}): chosen {describe(all_c)}")
        print(f"   TINY {describe(all_t)}")
        print(f"   disagreement events (n={len(all_c_dis)}): chosen {describe(all_c_dis)}")
        print(f"   disagreement events: TINY {describe(all_t_dis)}")
        print(f"   all eligible non-chosen candidates (n={len(all_other)}): {describe(all_other)}; SD {statistics.stdev(all_other):.5f}")
        dc = [r["din"][mode][r["chosen"]] for (m, _v, _s), rr in runs.items() if m == mode for r in rr]
        print(f"   in-sample drop of chosen: mean {statistics.fmean(dc):.5f} median {statistics.median(dc):.5f}; "
              f"pooled shrinkage of chosen / in-sample drop of chosen (ratio of means) {statistics.fmean(all_c)/statistics.fmean(dc):.3f}")
        # in-sample gap best - second best among eligible
        gaps = []
        for (m, _v, _s), rr in runs.items():
            if m != mode:
                continue
            for r in rr:
                vals = sorted((r["din"][mode][i] for i in r["eligible"]), reverse=True)
                if len(vals) >= 2:
                    gaps.append(vals[0] - vals[1])
        print(f"   in-sample gap best - second best eligible: median {statistics.median(gaps):.5f} mean {statistics.fmean(gaps):.5f} "
              f"(gaps of exactly 0: {sum(g == 0 for g in gaps)})")
        # winner's curse excess: shrinkage(chosen) - shrinkage(TINY) on disagreement events
        excess = [a - b for a, b in zip(all_c_dis, all_t_dis)]
        print(f"   excess shrinkage chosen - TINY (disagreement events): {describe(excess)}")

    # ---------------- (4) in-sample advantage and coincidence ----------------
    print("\n=== (4) in-sample drop(chosen) - drop(TINY), own mode, and TINY == chosen ===")
    for mode in MODES:
        pooled_adv, pooled_rel, co_tot, co_eq_tot, n_tot = [], [], 0, 0, 0
        for variant in VARIANTS:
            for seed in SEEDS:
                rows = runs[(mode, variant, seed)]
                adv = [r["din"][mode][r["chosen"]] - r["din"][mode][r["tiny"]] for r in rows]
                rel = [(r["din"][mode][r["chosen"]] - r["din"][mode][r["tiny"]]) / r["din"][mode][r["chosen"]] for r in rows]
                co = sum(r["chosen"] == r["tiny"] for r in rows)
                co_eq = sum(r["din"][mode][r["chosen"]] == r["din"][mode][r["tiny"]] for r in rows)
                pooled_adv += adv
                pooled_rel += rel
                co_tot += co
                co_eq_tot += co_eq
                n_tot += len(rows)
                coin_events = [r["k"] for r in rows if r["chosen"] == r["tiny"]]
                print(f"drop-{mode:5s} {variant:8s} s{seed}: adv mean {statistics.fmean(adv):.5f} median {statistics.median(adv):.5f} "
                      f"| rel (adv / chosen drop) median {statistics.median(rel):.3f} | TINY == chosen {co}/20 at events {coin_events} "
                      f"(equal drop {co_eq}/20)")
        print(f"pooled drop-{mode}: adv {describe(pooled_adv)}; rel median {statistics.median(pooled_rel):.3f} "
              f"mean {statistics.fmean(pooled_rel):.3f}; TINY == chosen {co_tot}/{n_tot} = {100*co_tot/n_tot:.1f}% "
              f"(equal drop {co_eq_tot}/{n_tot})")

    # ---------------- (5) best-scored layer = best drop layer, both modes ----------------
    print("\n=== (5) best-score set intersects best-drop set (round-4 convention), all 8 layers ===")
    for drop_mode in MODES:
        for run_mode in MODES + ("all",):
            obs = exp = n = 0
            for (m, _v, _s), rows in runs.items():
                if run_mode != "all" and m != run_mode:
                    continue
                for r in rows:
                    dset = argmax_set(r["din"][drop_mode])
                    obs += bool(set(dset) & set(r["score_set"]))
                    exp += len(dset) / 8
                    n += 1
            print(f"{drop_mode}-mode drop, runs {run_mode:5s}: {obs}/{n} = {100*obs/n:.1f}% (uniform random {exp:.1f}/{n} = {100*exp/n:.1f}%)")
        for (m, v, s), rows in runs.items():
            obs = sum(bool(set(argmax_set(r["din"][drop_mode])) & set(r["score_set"])) for r in rows)
            print(f"    {drop_mode}-mode drop, drop-{m:5s} {v:8s} s{s}: {obs}/20")
    # same agreement, events 1-19 only (event 0 has the 0/4 tie in every run)
    for drop_mode in MODES:
        obs = exp = n = 0
        for (m, _v, _s), rows in runs.items():
            for r in rows:
                if r["k"] == 0:
                    continue
                dset = argmax_set(r["din"][drop_mode])
                obs += bool(set(dset) & set(r["score_set"]))
                exp += len(dset) / 8
                n += 1
        print(f"events 1-19, {drop_mode}-mode drop, all runs: {obs}/{n} = {100*obs/n:.1f}% (random {exp:.1f})")
    # eval-best and train-best coincide
    obs = n = 0
    for (m, _v, _s), rows in runs.items():
        for r in rows:
            obs += bool(set(argmax_set(r["din"]["eval"])) & set(argmax_set(r["din"]["train"])))
            n += 1
    print(f"eval-best and train-best drop sets intersect: {obs}/{n} = {100*obs/n:.1f}%")

    # ---------------- (6) other mode ----------------
    print("\n=== (6) rank of the chosen layer by the other mode's in-sample drop (1 = best of 8) ===")
    for mode in MODES:
        other = "eval" if mode == "train" else "train"
        ranks_all, ranks_t_all, frac_all, oadv_all, ho_adv_all = [], [], [], [], []
        for variant in VARIANTS:
            for seed in SEEDS:
                rows = runs[(mode, variant, seed)]
                rk = [rank_of(r["din"][other], r["chosen"]) for r in rows]
                rt = [rank_of(r["din"][other], r["tiny"]) for r in rows]
                frac = [r["din"][other][r["chosen"]] / max(r["din"][other]) for r in rows]
                oadv = [r["din"][other][r["chosen"]] - r["din"][other][r["tiny"]] for r in rows]
                hoadv = [0.0 if r["chosen"] == r["tiny"] else r["hout"][other][r["chosen"]] - r["hout"][other][r["tiny"]] for r in rows]
                ranks_all += rk
                ranks_t_all += rt
                frac_all += frac
                oadv_all += oadv
                ho_adv_all += hoadv
                print(f"drop-{mode:5s} {variant:8s} s{seed}: {other}-rank of chosen mean {statistics.fmean(rk):.2f} "
                      f"rank1 {sum(x == 1 for x in rk)}/20 {dict(sorted(Counter(rk).items()))} | TINY's {other}-rank mean {statistics.fmean(rt):.2f}")
        print(f"pooled drop-{mode}: {other}-rank of chosen mean {statistics.fmean(ranks_all):.2f} median {statistics.median(ranks_all)} "
              f"rank 1 at {sum(x == 1 for x in ranks_all)}/{len(ranks_all)} {dict(sorted(Counter(ranks_all).items()))}; "
              f"TINY's {other}-rank mean {statistics.fmean(ranks_t_all):.2f} rank1 {sum(x == 1 for x in ranks_t_all)}/{len(ranks_t_all)}; random mean 4.5")
        print(f"   chosen's {other}-mode drop / best {other}-mode drop: median {statistics.median(frac_all):.3f} mean {statistics.fmean(frac_all):.3f}")
        print(f"   in-sample {other}-mode drop, chosen - TINY: {describe(oadv_all)}")
        print(f"   held-out {other}-mode drop, chosen - TINY (0 when equal): {describe(ho_adv_all)}")



def average_ranks(values: list[float]) -> list[float]:
    """Ranks 1..n (ascending) with ties given their average rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for position in range(i, j + 1):
            ranks[order[position]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(a: list[float], b: list[float]) -> float:
    """Spearman correlation (Pearson on average ranks)."""
    ra, rb = average_ranks(a), average_ranks(b)
    ma, mb = statistics.fmean(ra), statistics.fmean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den > 0 else float("nan")


def extra() -> None:
    """Supplementary splits: paired winner's curse, noise scale, negative drops, Spearman."""
    runs = {}
    for mode in MODES:
        for variant in VARIANTS:
            for seed in SEEDS:
                runs[(mode, variant, seed)] = event_rows(run_path(variant, seed, mode), mode)

    print("\n=== (3b) winner's curse paired within event: shrinkage(chosen) - mean shrinkage(other eligible) ===")
    for mode in MODES:
        for variant in VARIANTS + ("both",):
            vals, abs_other, gaps, sd_other = [], [], [], []
            for (m, v, _s), rows in runs.items():
                if m != mode or (variant != "both" and v != variant):
                    continue
                for r in rows:
                    shrink = [r["din"][mode][i] - r["hout"][mode][i] for i in range(8)]
                    others = [shrink[i] for i in r["eligible"] if i != r["chosen"]]
                    vals.append(shrink[r["chosen"]] - statistics.fmean(others))
                    abs_other += [abs(x) for x in others]
                    sd_other.append(statistics.stdev(others))
                    srt = sorted((r["din"][mode][i] for i in r["eligible"]), reverse=True)
                    gaps.append(srt[0] - srt[1])
            print(f"drop-{mode:5s} {variant:8s}: paired excess {describe(vals)}")
            print(f"{'':24s}non-chosen |shrinkage| median {statistics.median(abs_other):.5f}; within-event SD of non-chosen "
                  f"shrinkage median {statistics.median(sd_other):.5f}; in-sample top-2 gap median {statistics.median(gaps):.5f}")

    print("\n=== (4b) own-mode in-sample drops of chosen and TINY: sign ===")
    for mode in MODES:
        for variant in VARIANTS:
            rows = [r for (m, v, _s), rr in runs.items() if m == mode and v == variant for r in rr]
            dc = [r["din"][mode][r["chosen"]] for r in rows]
            dt = [r["din"][mode][r["tiny"]] for r in rows]
            hc = [r["hout"][mode][r["chosen"]] for r in rows]
            ht = [r["hout"][mode][r["tiny"]] for r in rows]
            print(f"drop-{mode:5s} {variant:8s} (60 events): chosen in-sample min {min(dc):+.5f} neg {sum(x < 0 for x in dc)}, "
                  f"held-out neg {sum(x < 0 for x in hc)} | TINY in-sample mean {statistics.fmean(dt):+.5f} median "
                  f"{statistics.median(dt):+.5f} neg {sum(x < 0 for x in dt)}, held-out neg {sum(x < 0 for x in ht)}")
            # held-out advantage restricted to events where TINY's held-out own-mode drop is positive
            sub = [0.0 if r["chosen"] == r["tiny"] else r["hout"][mode][r["chosen"]] - r["hout"][mode][r["tiny"]]
                   for r in rows if r["hout"][mode][r["tiny"]] > 0]
            if sub:
                print(f"{'':24s}held-out advantage at events where TINY's held-out drop > 0 (n={len(sub)}): {describe(sub)}")
            else:
                print(f"{'':24s}TINY's held-out drop > 0 at no event")

    print("\n=== (6b) other-mode drops of the chosen layer and of TINY: sign ===")
    for mode in MODES:
        other = "eval" if mode == "train" else "train"
        for variant in VARIANTS:
            rows = [r for (m, v, _s), rr in runs.items() if m == mode and v == variant for r in rr]
            dc = [r["din"][other][r["chosen"]] for r in rows]
            dt = [r["din"][other][r["tiny"]] for r in rows]
            hc = [r["hout"][other][r["chosen"]] for r in rows]
            frac = [r["din"][other][r["chosen"]] / max(r["din"][other]) for r in rows]
            print(f"drop-{mode:5s} {variant:8s} (60 events): chosen's {other} drop in-sample neg {sum(x < 0 for x in dc)}, "
                  f"held-out neg {sum(x < 0 for x in hc)}, mean {statistics.fmean(dc):+.5f} median {statistics.median(dc):+.5f}; "
                  f"TINY's neg {sum(x < 0 for x in dt)} mean {statistics.fmean(dt):+.5f}; chosen/best {other} drop median {statistics.median(frac):.3f}")

    print("\n=== (5b) Spearman(score, in-sample drop) over the 8 layers, median over events ===")
    for drop_mode in MODES:
        for run_mode in MODES:
            for variant in VARIANTS:
                rho = []
                for (m, v, s), rows in runs.items():
                    if m != run_mode or v != variant:
                        continue
                    for r in rows:
                        rho.append(r["rho"][drop_mode])
                print(f"{drop_mode}-mode drop, drop-{run_mode:5s} {variant:8s}: median {statistics.median(rho):+.3f} "
                      f"mean {statistics.fmean(rho):+.3f} (n={len(rho)})")
        allrho = [r["rho"][drop_mode] for rows in runs.values() for r in rows]
        print(f"{drop_mode}-mode drop, all 240 events: median {statistics.median(allrho):+.3f}")


if __name__ == "__main__":
    main()
    extra()
