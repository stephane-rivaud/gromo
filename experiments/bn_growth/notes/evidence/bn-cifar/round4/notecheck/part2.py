"""Recompute every number in sections 2-4 of the Round 4 note from the raw JSON.

Run with the gromo venv python. Prints one block per section.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

EV = Path("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar")
A = EV / "round4/stageA"
B = EV / "round4/stageB"
R2 = EV / "followup/results"
R3 = EV / "round3/results"
SEEDS = (0, 1, 2)
STAGE0 = (0, 4)
OUTSIDE = (1, 2, 3, 5, 6, 7)


def load(path: Path) -> dict:
    with open(path) as handle:
        return json.load(handle)


def score_lead(growth: dict) -> float:
    foi = growth["first_order_improvements"]
    return max(foi[i] for i in STAGE0) / max(foi[i] for i in OUTSIDE)


def realised_lead(growth: dict, mode: str = "eval") -> float:
    lsa = growth["line_search_all"]
    if mode == "eval":
        before = lsa["loss_before_eval"]
        best = lsa["loss_best_eval"]
    else:
        before = lsa["loss_before_train"]
        best = lsa["loss_best_train_installed"]
    drops = [before - b for b in best]
    return max(drops[i] for i in STAGE0) / max(drops[i] for i in OUTSIDE)


def epoch(run: dict, number: int) -> dict:
    for record in run["epochs"]:
        if record["epoch"] == number:
            return record
    raise KeyError(number)


def channel(entries: list, event: int) -> dict:
    for entry in entries:
        if entry.get("event") == event:
            return entry
    raise KeyError(event)


def fmt(values, digits=3) -> str:
    return " / ".join(f"{v:.{digits}f}" for v in values)


def sd(values) -> float:
    return float(np.std(values, ddof=1))


def t_p_two_sided_df2(t_value: float) -> float:
    # Student t with 2 degrees of freedom: P(|T| > t) = 1 - t / sqrt(t^2 + 2)
    t_abs = abs(t_value)
    return 1.0 - t_abs / math.sqrt(t_abs * t_abs + 2.0)


def spearman(x, y) -> float:
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def section2() -> None:
    print("=" * 30, "SECTION 2: kill mechanism")
    arms = {
        "adam_ctrl": "resnet18_adam_V3_eval_seed{s}_keepopt_forced_lsall_stop8.json",
        "adam_prot": "resnet18_adam_V3_eval_seed{s}_keepopt_prot0.05_forced_lsall_stop8.json",
        "sgd_ctrl": "resnet18_sgd_V3_eval_seed{s}_forced_lsall_stop8.json",
        "sgd_prot": "resnet18_sgd_V3_eval_seed{s}_prot0.05_forced_lsall_stop8.json",
    }
    runs = {arm: {s: load(A / pattern.format(s=s)) for s in SEEDS} for arm, pattern in arms.items()}
    for opt in ("adam", "sgd"):
        ctrl = runs[f"{opt}_ctrl"]
        prot = runs[f"{opt}_prot"]
        jumps, s_star, scale, ratio, colchg, dead7, dead8 = [], [], [], [], [], [], []
        for s in SEEDS:
            before = channel(epoch(ctrl[s], 6)["channels"], 1)
            after = channel(ctrl[s]["growth"][2]["channels_after_growth"], 1)
            jumps.append(after["fan_out_new"] / before["fan_out_new"])
            s_star.append(ctrl[s]["growth"][2]["amplitude"])
            scale.append(s_star[-1] ** 2 / before["gain_new"])
            ratio.append(jumps[-1] / scale[-1])
            colchg.append(prot[s]["growth"][2]["protection"]["column_change_ratio_median"])
            dead7.append(channel(epoch(ctrl[s], 7)["channels"], 1)["dead_fraction_new"])
            dead8.append(channel(epoch(ctrl[s], 8)["channels"], 1)["dead_fraction_new"])
        print(f"[{opt}] jump {fmt(jumps, 2)}  s* {s_star}  s*^2/|g| {fmt(scale, 1)}  jump/(s*^2/|g|) {fmt(ratio, 4)}")
        print(f"[{opt}] column_change_ratio_median {fmt(colchg, 2)}  dead ep7 {fmt(dead7)}  dead ep8 {fmt(dead8)}")
        gain_ratio, gain8, eval_ratio, acc_diff, loss_diff, prot_dead8 = [], [], [], [], [], []
        for s in SEEDS:
            g6 = channel(epoch(prot[s], 6)["channels"], 1)
            g8 = channel(epoch(prot[s], 8)["channels"], 1)
            gain_ratio.append(g8["gain_new"] / g6["gain_new"])
            gain8.append(g8["gain_new"])
            eval_ratio.append(g8["eval_gain_new"] / g6["eval_gain_new"])
            prot_dead8.append(g8["dead_fraction_new"])
            acc_diff.append(100 * (epoch(prot[s], 8)["test_accuracy"] - epoch(ctrl[s], 8)["test_accuracy"]))
            loss_diff.append(epoch(prot[s], 8)["train_loss"] - epoch(ctrl[s], 8)["train_loss"])
        print(f"[{opt}] prot |g| ep8/ep6 {fmt(gain_ratio)}  |g| ep8 {fmt(gain8, 4)}  eval_gain ep8/ep6 {fmt(eval_ratio)}  prot dead ep8 {prot_dead8}")
        print(f"[{opt}] ep8 test acc prot-ctrl (pt) {fmt(acc_diff, 2)}  train loss diff {fmt(loss_diff, 4)}")
        for event in (2, 3):
            for mode in ("eval", "train"):
                fractions = []
                for s in SEEDS:
                    g = prot[s]["growth"][event]
                    given = g[f"loss_installed_{mode}"] - g["protection"][f"loss_unprotected_{mode}"]
                    scored = g[f"loss_before_{mode}"] - g[f"loss_scored_{mode}"]
                    fractions.append(given / scored)
                print(f"[{opt}] event {event} {mode} fraction given up {fmt(fractions)}")
        ev3_jump, ev3_s = [], []
        for s in SEEDS:
            g3 = prot[s]["growth"][3]
            pre = channel(g3["protection"]["channels_before_protection"], 1)["fan_out_new"]
            ep8 = channel(epoch(prot[s], 8)["channels"], 1)["fan_out_new"]
            ev3_jump.append(pre / ep8)
            ev3_s.append(g3["amplitude"])
        print(f"[{opt}] event-3 pre-restore ev1 fan-out / ep8: {fmt(ev3_jump, 1)}  s* {ev3_s}")
        for s in SEEDS:
            g3 = prot[s]["growth"][3]
            print(f"    seed {s} ev3 train: before {g3['loss_before_train']:.6f} installed {g3['loss_installed_train']:.6f}")

    # Does V3 (Adam with the reset) need the next growth to kill its regrowths?
    print("-- Adam with the reset (A2 V3 probes): event-1/2 regrowths' dead fraction before the next growth")
    for s in SEEDS:
        run = load(A / f"resnet18_adam_V3_eval_seed{s}_forced_lsall_stop8.json")
        row = []
        for event, ep in ((1, 5), (1, 6), (2, 7), (2, 8)):
            row.append(f"ev{event} ep{ep} dead {channel(epoch(run, ep)['channels'], event)['dead_fraction_new']:.3f} |g| {channel(epoch(run, ep)['channels'], event)['gain_new']:.4f}")
        print(f"  seed {s}: " + "; ".join(row))
    print("-- first1 (Adam reset, B2): regrowths dead at the record before the block's next growth")
    for s in SEEDS:
        run = load(B / f"resnet18_adam_V3_eval_seed{s}_fgf1_replay-V3_lsall.json")
        growth = run["growth"]
        dead_before, total = 0, 0
        for k, g in enumerate(growth):
            ci = g.get("channels_installed")
            if not ci or ci["start"] == 0:
                continue
            nxt = k + 1
            if nxt >= len(growth) or growth[nxt]["layer_index"] != g["layer_index"]:
                continue
            ep_before = growth[nxt]["epoch"]
            ch = channel(epoch(run, ep_before)["channels"], k)
            total += 1
            dead_before += ch["dead_fraction_new"] >= 0.5
        print(f"  seed {s}: dead before next same-block growth {dead_before}/{total}")


def b2_runs():
    arms = {
        "V3": lambda s: R2 / f"resnet18_adam_V3_eval_seed{s}.json",
        "rgf1": lambda s: B / f"resnet18_adam_V3_eval_seed{s}_rgf1_replay-V3_lsall.json",
        "first1": lambda s: B / f"resnet18_adam_V3_eval_seed{s}_fgf1_replay-V3_lsall.json",
        "gf1": lambda s: R3 / f"resnet18_adam_V3_eval_seed{s}_gf1_replay-V3.json",
        "baseline": lambda s: R2 / f"resnet18_adam_baseline_eval_seed{s}_replay-V3.json",
        "rgf0.2": lambda s: R3 / f"resnet18_adam_V3_eval_seed{s}_rgf0.2_replay-V3.json",
    }
    return {arm: {s: load(path(s)) for s in SEEDS} for arm, path in arms.items()}


def section3() -> None:
    print("=" * 30, "SECTION 3: first install against regrowths")
    runs = b2_runs()
    acc = {}
    for arm, by_seed in runs.items():
        counts, leads_after3, leads_from2, leads_from4 = [], [], [], []
        acc[arm] = []
        for s in SEEDS:
            leads = [score_lead(g) for g in by_seed[s]["growth"]]
            counts.append(sum(lead > 1 for lead in leads[1:20]))
            leads_from2.append(max(leads[2:20]))
            leads_from4.append(max(leads[4:20]))
            acc[arm].append(100 * by_seed[s]["final_test"]["accuracy"])
        print(f"{arm:9s} lead>1 ev1-19 {counts}  max ev2-19 {fmt(leads_from2, 2)}  max ev4-19 {fmt(leads_from4, 2)}  "
              f"acc {fmt(acc[arm], 2)}  mean {np.mean(acc[arm]):.2f} +- {sd(acc[arm]):.2f}")
    diff = lambda a, b: np.array(acc[a]) - np.array(acc[b])
    for a, b in (("first1", "gf1"), ("rgf1", "gf1"), ("V3", "gf1"), ("gf1", "baseline")):
        d = diff(a, b)
        print(f"{a} - {b}: {fmt(d, 2)}  mean {d.mean():.2f} +- {sd(d):.2f}")
    total = diff("first1", "gf1") + diff("rgf1", "gf1")
    inter = diff("V3", "gf1") - total
    t_value = inter.mean() / (sd(inter) / math.sqrt(3))
    print(f"sum of single costs {fmt(total, 2)} mean {total.mean():.2f} +- {sd(total):.2f}")
    print(f"interaction {fmt(inter, 2)} mean {inter.mean():.2f} +- {sd(inter):.2f}  t {t_value:.2f}  p(two-sided, df 2) {t_p_two_sided_df2(t_value):.3f}")

    # Regrowth install gains: first1 vs V3 (median over the run's regrowth installs)
    for s in SEEDS:
        med = {}
        for arm in ("first1", "V3", "rgf1"):
            gains = [g["channels_installed"]["gain_new"] for g in runs[arm][s]["growth"]
                     if g.get("channels_installed") and g["channels_installed"]["start"] > 0]
            med[arm] = (np.median(gains), len(gains))
        print(f"seed {s} regrowth install median gain: first1 {med['first1'][0]:.2e} (n {med['first1'][1]}), "
              f"V3 {med['V3'][0]:.2e} (n {med['V3'][1]}), ratio V3/first1 {med['V3'][0] / med['first1'][0]:.2f}")

    # Dead regrowths at epoch 50 and event-0 gain at epoch 50; block openings
    for arm in ("first1", "rgf1", "rgf0.2"):
        dead50, n_reg, g0_50, openings = 0, 0, [], []
        for s in SEEDS:
            run = runs[arm][s]
            last = run["epochs"][-1]
            for k, g in enumerate(run["growth"]):
                ci = g.get("channels_installed")
                if not ci:
                    continue
                if ci["start"] == 0:
                    if k > 0:
                        openings.append((s, k))
                    continue
                n_reg += 1
                try:
                    ch = channel(last["channels"], k)
                except KeyError:
                    continue
                if ch.get("dead_fraction_new") is not None and ch["dead_fraction_new"] >= 0.5:
                    dead50 += 1
            g0_50.append(channel(last["channels"], 0)["gain_new"])
        print(f"{arm}: regrowths dead at epoch {last['epoch']}: {dead50}/{n_reg}; event-0 |g| at ep50 {fmt(g0_50)}; block openings (seed, event) {openings}")

    # rgf0.2: regrowths dead at any record? (per regrowth, max dead fraction over records after install)
    for s in SEEDS:
        run = runs["rgf0.2"][s]
        worst = []
        for k, g in enumerate(run["growth"]):
            ci = g.get("channels_installed")
            if not ci or ci["start"] == 0:
                continue
            fr = []
            for record in run["epochs"]:
                if record["epoch"] <= g["epoch"] or not record.get("channels"):
                    continue
                try:
                    ch = channel(record["channels"], k)
                except KeyError:
                    continue
                if ch.get("dead_fraction_new") is not None:
                    fr.append(ch["dead_fraction_new"])
            worst.append(max(fr) if fr else None)
        print(f"rgf0.2 seed {s}: per-regrowth max dead fraction over later records: {worst}")


def section4() -> None:
    print("=" * 30, "SECTION 4: optimiser")
    settings = {
        "Adam 1e-3": "resnet18_adam_baseline_eval_seed{s}_lsall_stop2.json",
        "AdamW 0.25": "resnet18_adamw_baseline_eval_seed{s}_wd0.25_lsall_stop2.json",
        "Adam 1e-4": "resnet18_adam_baseline_eval_seed{s}_lr0.0001_lsall_stop2.json",
        "SGD 0.05 wd": "resnet18_sgd_baseline_eval_seed{s}_lsall_stop2.json",
        "SGD 0.05 wd0": "resnet18_sgd_baseline_eval_seed{s}_wd0_lsall_stop2.json",
        "SGD 0.005 wd": "resnet18_sgd_baseline_eval_seed{s}_lr0.005_lsall_stop2.json",
        "SGD 0.005 wd0": "resnet18_sgd_baseline_eval_seed{s}_lr0.005_wd0_lsall_stop2.json",
    }
    lead, real, fo0 = {}, {}, {}
    for name, pattern in settings.items():
        lead[name], real[name], losses, fo0[name], train_lead = [], [], [], [], []
        for s in SEEDS:
            run = load(A / pattern.format(s=s))
            g = run["growth"][0]
            lead[name].append(score_lead(g))
            real[name].append(realised_lead(g, "eval"))
            train_lead.append(realised_lead(g, "train"))
            losses.append(epoch(run, 2)["train_loss"])
            fo0[name].append(max(g["first_order_improvements"][i] for i in STAGE0))
        below = sum(r < 1 for r in real[name])
        print(f"{name:14s} score {fmt(lead[name], 2)}  realised eval {fmt(real[name], 2)} (below 1: {below}/3)  "
              f"train {fmt(train_lead, 2)}  ep2 train loss {min(losses):.4f}-{max(losses):.4f}")
    ratio = lambda a, b: np.array(lead[a]) / np.array(lead[b])
    print("AdamW/Adam", fmt(ratio("AdamW 0.25", "Adam 1e-3")))
    print("SGD wd/wd0 at 0.05", fmt(ratio("SGD 0.05 wd", "SGD 0.05 wd0")))
    print("SGD wd/wd0 at 0.005", fmt(ratio("SGD 0.005 wd", "SGD 0.005 wd0")))
    print("stage-0 FO Adam/SGD", fmt(np.array(fo0["Adam 1e-3"]) / np.array(fo0["SGD 0.05 wd"]), 2))

    # A1/A2: ratio of V3 lead to gf1 lead vs first-install gain at the record before each event
    def probe(arm: str, s: int) -> dict:
        return load(A / arm.format(s=s))

    adam_arms = {
        "V3": "resnet18_adam_V3_eval_seed{s}_forced_lsall_stop8.json",
        "fgf0.2": "resnet18_adam_V3_eval_seed{s}_fgf0.2_forced_lsall_stop8.json",
        "fgf0.3": "resnet18_adam_V3_eval_seed{s}_fgf0.3_forced_lsall_stop8.json",
        "fgf0.5": "resnet18_adam_V3_eval_seed{s}_fgf0.5_forced_lsall_stop8.json",
        "fgf0.7": "resnet18_adam_V3_eval_seed{s}_fgf0.7_forced_lsall_stop8.json",
        "fgf1": "resnet18_adam_V3_eval_seed{s}_fgf1_forced_lsall_stop8.json",
    }
    gf1 = {s: probe("resnet18_adam_V3_eval_seed{s}_gf1_forced_lsall_stop8.json", s) for s in SEEDS}
    for event, ep in ((1, 4), (2, 6), (3, 8)):
        xs, ys = [], []
        for arm, pattern in adam_arms.items():
            for s in SEEDS:
                run = probe(pattern, s)
                xs.append(channel(epoch(run, ep)["channels"], 0)["gain_new"])
                ys.append(score_lead(run["growth"][event]) / score_lead(gf1[s]["growth"][event]))
        order = np.argsort(xs)
        print(f"event {event}: Spearman {spearman(xs, ys):.3f}; (gain, ratio) sorted:",
              " ".join(f"({xs[i]:.2f},{ys[i]:.2f})" for i in order))
    # SGD and Adam first-install gain growth, install -> epoch-4 record
    for name, pattern in (("Adam V3", "resnet18_adam_V3_eval_seed{s}_forced_lsall_stop8.json"),
                          ("SGD V3", "resnet18_sgd_V3_eval_seed{s}_forced_lsall_stop8.json"),
                          ("SGD wd0 V3", "resnet18_sgd_V3_eval_seed{s}_wd0_forced_lsall_stop8.json")):
        inc, lvl = [], []
        for s in SEEDS:
            run = probe(pattern, s)
            g_after = channel(run["growth"][0]["channels_after_growth"], 0)["gain_new"]
            g4 = channel(epoch(run, 4)["channels"], 0)["gain_new"]
            inc.append(g4 - g_after)
            lvl.append(g4)
        print(f"{name}: increment to ep4 {fmt(inc)}  level ep4 {fmt(lvl)}")


if __name__ == "__main__":
    section2()
    section3()
    section4()


def curve_check() -> None:
    """Per-event Adam curve (V3 + fgf0.2-fgf1) and SGD residuals with |gamma| and eval gain."""
    print("=" * 30, "SECTION 4b: Adam curve and SGD z-scores")
    adam = ["", "_fgf0.2", "_fgf0.3", "_fgf0.5", "_fgf0.7", "_fgf1"]
    gf1 = {s: load(A / f"resnet18_adam_V3_eval_seed{s}_gf1_forced_lsall_stop8.json") for s in SEEDS}
    sgd_sets = {
        "SGD": ("resnet18_sgd_V3_eval_seed{s}_forced_lsall_stop8.json", "resnet18_sgd_V3_eval_seed{s}_gf1_forced_lsall_stop8.json"),
        "SGD wd0": ("resnet18_sgd_V3_eval_seed{s}_wd0_forced_lsall_stop8.json", "resnet18_sgd_V3_eval_seed{s}_wd0_gf1_forced_lsall_stop8.json"),
    }
    for measure in ("gain_new", "eval_gain_new"):
        for event, ep in ((1, 4), (2, 6), (3, 8)):
            xs, ys, labels = [], [], []
            for arm in adam:
                for s in SEEDS:
                    run = load(A / f"resnet18_adam_V3_eval_seed{s}{arm}_forced_lsall_stop8.json")
                    xs.append(math.log(channel(epoch(run, ep)["channels"], 0)[measure]))
                    ys.append(math.log(score_lead(run["growth"][event]) / score_lead(gf1[s]["growth"][event])))
                    labels.append((arm or "V3", s))
            xs, ys = np.array(xs), np.array(ys)
            slope, intercept = np.polyfit(xs, ys, 1)
            resid = ys - (slope * xs + intercept)
            rsd = math.sqrt((resid ** 2).sum() / (len(xs) - 2))
            out = []
            for name, (v3p, g1p) in sgd_sets.items():
                zs = []
                for s in SEEDS:
                    v3 = load(A / v3p.format(s=s))
                    g1 = load(A / g1p.format(s=s))
                    x = math.log(channel(epoch(v3, ep)["channels"], 0)[measure])
                    y = math.log(score_lead(v3["growth"][event]) / score_lead(g1["growth"][event]))
                    zs.append((y - (slope * x + intercept)) / rsd)
                out.append(f"{name} z {fmt(zs, 1)}")
            # leave-one-out z of Adam V3 points
            loo = []
            for i, (arm, s) in enumerate(labels):
                if arm != "V3":
                    continue
                mask = np.arange(len(xs)) != i
                sl, ic = np.polyfit(xs[mask], ys[mask], 1)
                rr = ys[mask] - (sl * xs[mask] + ic)
                sdd = math.sqrt((rr ** 2).sum() / (mask.sum() - 2))
                loo.append((ys[i] - (sl * xs[i] + ic)) / sdd)
            print(f"[{measure}] event {event}: slope {slope:.2f} rsd {rsd:.3f}; " + "; ".join(out) + f"; Adam V3 LOO z {fmt(loo, 1)}")


def rgf1_next_growth() -> None:
    """rgf1 / first1: regrowths followed directly by a same-block growth, its s*, and the fan-out ratio."""
    print("=" * 30, "rgf1/first1 regrowths hit by the block's next growth")
    for arm in ("rgf1", "fgf1"):
        for s in SEEDS:
            run = load(B / f"resnet18_adam_V3_eval_seed{s}_{arm}_replay-V3_lsall.json")
            growth = run["growth"]
            rows = []
            for k, g in enumerate(growth):
                ci = g.get("channels_installed")
                if not ci or ci["start"] == 0 or k + 1 >= len(growth):
                    continue
                nxt = growth[k + 1]
                if nxt["layer_index"] != g["layer_index"]:
                    continue
                before = channel(epoch(run, nxt["epoch"])["channels"], k)
                after = channel(nxt["channels_after_growth"], k)
                rows.append((k, nxt["amplitude"], round(after["fan_out_new"] / before["fan_out_new"], 3),
                             round(before["dead_fraction_new"], 2)))
            big = [r for r in rows if r[1] >= 1]
            print(f"{arm} seed {s}: n {len(rows)}; s*>=1: {big}; max s* {max(r[1] for r in rows)}")


curve_check()
rgf1_next_growth()


def pooled_fit() -> None:
    """The plan's literal pooled fit: V3 + all A2 arms incl. rgf1, events 1-3, gain_new at ep 4/6/8."""
    print("=" * 30, "SECTION 4c: pooled fit")
    arms = ["", "_fgf0.2", "_fgf0.3", "_fgf0.5", "_fgf0.7", "_fgf1", "_rgf1"]
    gf1 = {s: load(A / f"resnet18_adam_V3_eval_seed{s}_gf1_forced_lsall_stop8.json") for s in SEEDS}
    xs, ys = [], []
    for arm in arms:
        for s in SEEDS:
            run = load(A / f"resnet18_adam_V3_eval_seed{s}{arm}_forced_lsall_stop8.json")
            for event, ep in ((1, 4), (2, 6), (3, 8)):
                xs.append(math.log(channel(epoch(run, ep)["channels"], 0)["gain_new"]))
                ys.append(math.log(score_lead(run["growth"][event]) / score_lead(gf1[s]["growth"][event])))
    xs, ys = np.array(xs), np.array(ys)
    n = len(xs)
    slope, intercept = np.polyfit(xs, ys, 1)
    resid = ys - (slope * xs + intercept)
    rsd = math.sqrt((resid ** 2).sum() / (n - 2))
    sxx = ((xs - xs.mean()) ** 2).sum()
    t_crit = 2.0  # t(61) 97.5% is about 2.0
    for name, v3p, g1p in (("SGD", "resnet18_sgd_V3_eval_seed{s}_forced_lsall_stop8.json", "resnet18_sgd_V3_eval_seed{s}_gf1_forced_lsall_stop8.json"),
                           ("SGD wd0", "resnet18_sgd_V3_eval_seed{s}_wd0_forced_lsall_stop8.json", "resnet18_sgd_V3_eval_seed{s}_wd0_gf1_forced_lsall_stop8.json")):
        outside, negative = 0, 0
        for s in SEEDS:
            v3 = load(A / v3p.format(s=s))
            g1 = load(A / g1p.format(s=s))
            for event, ep in ((1, 4), (2, 6), (3, 8)):
                x = math.log(channel(epoch(v3, ep)["channels"], 0)["gain_new"])
                y = math.log(score_lead(v3["growth"][event]) / score_lead(g1["growth"][event]))
                r = y - (slope * x + intercept)
                half = t_crit * rsd * math.sqrt(1 + 1 / n + (x - xs.mean()) ** 2 / sxx)
                outside += abs(r) > half
                negative += r < 0
        print(f"pooled n {n} slope {slope:.3f} rsd {rsd:.3f}: {name} outside {outside}/9, negative residuals {negative}/9")


pooled_fit()
