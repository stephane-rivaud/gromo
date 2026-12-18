"""Independent verification of question 4 (optimiser) of the BN-growth round-4 study.

Reads only the round-4 stage-A JSONs and the round-2/3 twins, and recomputes:
(i) event-0 score and realised leads for the 21 A0 probes, rule (i), the B4 trigger;
(ii) V3/gf1 score-lead ratios at events 1-3 against the first install's gain,
     Adam's curve (V3 + A2 floors), and whether SGD points fall on it.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar")
STAGE_A = ROOT / "round4" / "stageA"
ROUND2 = ROOT / "followup" / "results"
ROUND3 = ROOT / "round3" / "results"
STAGE0 = (0, 4)
OTHERS = (1, 2, 3, 5, 6, 7)
SEEDS = (0, 1, 2)


def load(path: Path) -> dict:
    """Load one run's JSON."""
    with open(path) as handle:
        return json.load(handle)


def probe(name: str) -> dict:
    """Load a stage-A probe by run name; raise if missing."""
    path = STAGE_A / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"missing run {name}")
    return load(path)


def lead(values: list[float]) -> float:
    """Best stage-0 value over best value outside stage 0."""
    return max(values[i] for i in STAGE0) / max(values[i] for i in OTHERS)


def score_lead(run: dict, event: int) -> float:
    """Event's first-order score lead."""
    return lead(run["growth"][event]["first_order_improvements"])


def drops(run: dict, event: int, mode: str) -> list[float]:
    """Per-layer loss drop at the layer's own best amplitude (positive = loss goes down)."""
    search = run["growth"][event]["line_search_all"]
    if mode == "eval":
        return [search["loss_before_eval"] - x for x in search["loss_best_eval"]]
    return [search["loss_before_train"] - x for x in search["loss_best_train_installed"]]


def epoch_record(run: dict, epoch: int) -> dict:
    """End-of-epoch record of a given epoch (1-based)."""
    matches = [e for e in run["epochs"] if e["epoch"] == epoch]
    if len(matches) != 1:
        raise KeyError(f"epoch {epoch} not found once in {run['run']}")
    return matches[0]


def channel(entries: list[dict], event: int) -> dict:
    """Tracked-channel entry of a growth event."""
    matches = [c for c in entries if c["event"] == event]
    if len(matches) != 1:
        raise KeyError(f"event {event} entry not found once")
    return matches[0]


def ranks(values: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged."""
    order = np.argsort(values, kind="mergesort")
    result = np.empty(len(values))
    sorted_values = values[order]
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and sorted_values[j + 1] == sorted_values[i]:
            j += 1
        result[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return result


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation."""
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def t_pdf(t: float, df: int) -> float:
    """Student t density."""
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    return c * (1 + t * t / df) ** (-(df + 1) / 2)


def t_quantile_975(df: int) -> float:
    """0.975 quantile of Student t by numeric integration and bisection."""
    def cdf(t: float) -> float:
        grid = np.linspace(0, t, 20001)
        values = np.array([t_pdf(g, df) for g in grid])
        return 0.5 + np.trapezoid(values, grid)
    low, high = 0.0, 20.0
    for _ in range(60):
        mid = (low + high) / 2
        if cdf(mid) < 0.975:
            low = mid
        else:
            high = mid
    return (low + high) / 2


class Fit:
    """Least-squares line of log ratio against log gain, with prediction intervals."""

    def __init__(self, gains: list[float], ratios: list[float]) -> None:
        self.x = np.log(np.array(gains))
        self.y = np.log(np.array(ratios))
        self.n = len(self.x)
        design = np.vstack([np.ones(self.n), self.x]).T
        (self.intercept, self.slope), *_ = np.linalg.lstsq(design, self.y, rcond=None)
        fitted = self.intercept + self.slope * self.x
        residual = self.y - fitted
        self.sd = math.sqrt(float(residual @ residual) / (self.n - 2))
        total = float(((self.y - self.y.mean()) ** 2).sum())
        self.r2 = 1 - float(residual @ residual) / total
        self.xbar = float(self.x.mean())
        self.sxx = float(((self.x - self.xbar) ** 2).sum())
        self.t = t_quantile_975(self.n - 2)
        self.spearman = spearman(self.x, self.y)

    def assess(self, gain: float, ratio: float) -> tuple[float, float, bool, float]:
        """Return prediction, z = residual/sd, outside 95% PI, residual (log)."""
        x0 = math.log(gain)
        predicted = self.intercept + self.slope * x0
        residual = math.log(ratio) - predicted
        half = self.t * self.sd * math.sqrt(1 + 1 / self.n + (x0 - self.xbar) ** 2 / self.sxx)
        return math.exp(predicted), residual / self.sd, abs(residual) > half, residual


def fmt(values, digits=2):
    return "/".join(f"{v:.{digits}f}" for v in values)


def main() -> None:
    out: list[str] = []
    say = out.append

    # ------------------------------------------------------------------
    # (i) A0: event-0 leads
    # ------------------------------------------------------------------
    a0 = {
        "adam lr1e-3 (ref)": "resnet18_adam_baseline_eval_seed{s}_lsall_stop2",
        "adamw wd0.25": "resnet18_adamw_baseline_eval_seed{s}_wd0.25_lsall_stop2",
        "sgd lr0.05 wd5e-4 (ref)": "resnet18_sgd_baseline_eval_seed{s}_lsall_stop2",
        "sgd lr0.05 wd0": "resnet18_sgd_baseline_eval_seed{s}_wd0_lsall_stop2",
        "adam lr1e-4": "resnet18_adam_baseline_eval_seed{s}_lr0.0001_lsall_stop2",
        "sgd lr0.005 wd5e-4": "resnet18_sgd_baseline_eval_seed{s}_lr0.005_lsall_stop2",
        "sgd lr0.005 wd0": "resnet18_sgd_baseline_eval_seed{s}_lr0.005_wd0_lsall_stop2",
    }
    say("=== (i) A0 event 0 ===")
    a0_leads: dict[str, list[float]] = {}
    realised_eval_below1 = 0
    mismatch_eval = mismatch_train = 0
    for setting, pattern in a0.items():
        rows = []
        for s in SEEDS:
            name = pattern.format(s=s)
            run = probe(name)
            assert run["status"] == "stopped", name
            assert len(run["growth"]) == 1, name
            g = run["growth"][0]
            foi = g["first_order_improvements"]
            assert foi[0] == foi[4], (name, foi[0], foi[4])
            sl = lead(foi)
            de = drops(run, 0, "eval")
            dt = drops(run, 0, "train")
            # denominators
            den_e = max(de[i] for i in OTHERS)
            den_t = max(dt[i] for i in OTHERS)
            re = max(de[i] for i in STAGE0) / den_e
            rt = max(dt[i] for i in STAGE0) / den_t
            realised_eval_below1 += re < 1
            e2 = epoch_record(run, 2)
            # top layer with stage 0 counted as one group
            def top(values):
                best = max(range(8), key=values.__getitem__)
                return "S0" if best in STAGE0 else best
            mismatch_eval += top(foi) != top(de)
            mismatch_train += top(foi) != top(dt)
            rows.append(dict(
                name=name, sl=sl, re=re, rt=rt, den_e=den_e, den_t=den_t,
                s0drop_e=max(de[i] for i in STAGE0), s0drop_t=max(dt[i] for i in STAGE0),
                train_loss=e2["train_loss"], acc=e2["test_accuracy"],
                s0fo=max(foi[i] for i in STAGE0), ofo=max(foi[i] for i in OTHERS),
                chosen=g["layer_index"], top_e=top(de), top_t=top(dt),
            ))
        a0_leads[setting] = [r["sl"] for r in rows]
        say(f"{setting}")
        say(f"  score lead {fmt([r['sl'] for r in rows])}")
        say(f"  realised eval {fmt([r['re'] for r in rows])}  (den {fmt([r['den_e'] for r in rows], 4)}, s0 drop {fmt([r['s0drop_e'] for r in rows], 4)})")
        say(f"  realised train-installed {fmt([r['rt'] for r in rows])}  (den {fmt([r['den_t'] for r in rows], 4)}, s0 drop {fmt([r['s0drop_t'] for r in rows], 4)})")
        say(f"  ep2 train loss {fmt([r['train_loss'] for r in rows], 4)}  test acc {fmt([r['acc'] for r in rows], 4)}")
        say(f"  stage0 FO x1e3 {fmt([1e3 * r['s0fo'] for r in rows], 3)}  best other FO x1e3 {fmt([1e3 * r['ofo'] for r in rows], 3)}")
        say(f"  chosen layer {[r['chosen'] for r in rows]}  top eval-drop {[r['top_e'] for r in rows]}  top train-drop {[r['top_t'] for r in rows]}")
    say(f"realised eval lead < 1 in {realised_eval_below1}/21; score-top != eval-top {mismatch_eval}/21; != train-top {mismatch_train}/21")

    # twins: round-2 baselines event 0
    say("--- twin check, A0 refs vs round-2 baselines, growth[0] FO")
    for opt in ("adam", "sgd"):
        for s in SEEDS:
            a = probe(f"resnet18_{opt}_baseline_eval_seed{s}_lsall_stop2")
            b = load(ROUND2 / f"resnet18_{opt}_baseline_eval_seed{s}.json")
            same = a["growth"][0]["first_order_improvements"] == b["growth"][0]["first_order_improvements"]
            say(f"  {opt} s{s}: FO identical {same}; round-2 lead {lead(b['growth'][0]['first_order_improvements']):.4f}")

    # rule (i)
    say("--- rule (i)")
    adam_ok = all(v > 1.5 for v in a0_leads["adam lr1e-3 (ref)"]) and all(v > 1.5 for v in a0_leads["adamw wd0.25"])
    sgd_ok = all(v < 1 for v in a0_leads["sgd lr0.05 wd5e-4 (ref)"]) and all(v < 1 for v in a0_leads["sgd lr0.05 wd0"])
    wd_label = all(v > 1.5 for v in a0_leads["sgd lr0.05 wd0"]) and all(v < 1 for v in a0_leads["adamw wd0.25"])
    say(f"  normalised-step label: Adam&AdamW >1.5 3/3 = {adam_ok}; both SGD <1 3/3 = {sgd_ok} -> {adam_ok and sgd_ok}")
    say(f"  weight-decay label: {wd_label}")
    def ratio(a, b):
        return [x / y for x, y in zip(a0_leads[a], a0_leads[b])]
    say(f"  AdamW/Adam {fmt(ratio('adamw wd0.25', 'adam lr1e-3 (ref)'), 3)}")
    say(f"  SGDwd/SGDwd0 {fmt(ratio('sgd lr0.05 wd5e-4 (ref)', 'sgd lr0.05 wd0'), 3)}")
    say(f"  SGD0.005 wd/wd0 {fmt(ratio('sgd lr0.005 wd5e-4', 'sgd lr0.005 wd0'), 3)}")
    say(f"  Adam/SGDwd0 {fmt(ratio('adam lr1e-3 (ref)', 'sgd lr0.05 wd0'), 3)}")
    say(f"  AdamW/SGD {fmt(ratio('adamw wd0.25', 'sgd lr0.05 wd5e-4 (ref)'), 3)}")
    say(f"  Adam1e-4/Adam1e-3 {fmt(ratio('adam lr1e-4', 'adam lr1e-3 (ref)'), 3)}")
    say(f"  SGD0.005/SGDref {fmt(ratio('sgd lr0.005 wd5e-4', 'sgd lr0.05 wd5e-4 (ref)'), 3)}")
    say(f"  Adam1e-4/SGD0.005 {fmt(ratio('adam lr1e-4', 'sgd lr0.005 wd5e-4'), 3)}")

    # B4 trigger first part
    say("--- B4 trigger first part")
    for setting in ("adam lr1e-4", "adamw wd0.25"):
        n = sum(v < 1 for v in a0_leads[setting])
        say(f"  Adam family {setting}: crosses (lead<1) {n}/3")
    for setting in ("sgd lr0.05 wd0", "sgd lr0.005 wd5e-4", "sgd lr0.005 wd0"):
        n = sum(v > 1 for v in a0_leads[setting])
        say(f"  SGD family {setting}: crosses (lead>1) {n}/3")

    # ------------------------------------------------------------------
    # (ii) A1/A2: leads at events 1-3, ratios, gains
    # ------------------------------------------------------------------
    say("")
    say("=== (ii) A1/A2 ===")
    a1 = {
        "adam": ("resnet18_adam_V3_eval_seed{s}_forced_lsall_stop8", "resnet18_adam_V3_eval_seed{s}_gf1_forced_lsall_stop8"),
        "adamw": ("resnet18_adamw_V3_eval_seed{s}_wd0.25_forced_lsall_stop8", "resnet18_adamw_V3_eval_seed{s}_wd0.25_gf1_forced_lsall_stop8"),
        "sgd": ("resnet18_sgd_V3_eval_seed{s}_forced_lsall_stop8", "resnet18_sgd_V3_eval_seed{s}_gf1_forced_lsall_stop8"),
        "sgd wd0": ("resnet18_sgd_V3_eval_seed{s}_wd0_forced_lsall_stop8", "resnet18_sgd_V3_eval_seed{s}_wd0_gf1_forced_lsall_stop8"),
    }
    a2 = {
        f"fgf{f}": f"resnet18_adam_V3_eval_seed{{s}}_fgf{f}_forced_lsall_stop8" for f in ("0.2", "0.3", "0.5", "0.7", "1")
    }
    a2["rgf1"] = "resnet18_adam_V3_eval_seed{s}_rgf1_forced_lsall_stop8"

    def check_forced(run):
        assert run["status"] == "stopped" and len(run["growth"]) == 4, run["run"]
        assert [g["layer_index"] for g in run["growth"]] == [0, 0, 0, 0], run["run"]
        assert len(run["epochs"]) == 8, run["run"]

    def gains(run, event_source=0):
        """First install's gain: after install (channels_after_growth of growth 0), epochs 4/6/8."""
        result = {"after": channel(run["growth"][0]["channels_after_growth"], 0)["gain_new"],
                  "after_eval": channel(run["growth"][0]["channels_after_growth"], 0)["eval_gain_new"]}
        for ep in (2, 4, 6, 8):
            rec = epoch_record(run, ep)
            entries = rec["channels"]
            if ep == 2:
                assert entries == [] or all(c["event"] != 0 for c in entries), (run["run"], entries)
                continue
            c = channel(entries, 0)
            result[ep] = c["gain_new"]
            result[f"eval{ep}"] = c["eval_gain_new"]
        return result

    points = []  # (setting, arm, seed, event, gain_g, gain_e, ratio, v3lead, gf1lead)
    leads_table = {}
    for setting, (v3p, gfp) in a1.items():
        for s in SEEDS:
            v3 = probe(v3p.format(s=s))
            gf = probe(gfp.format(s=s))
            check_forced(v3)
            check_forced(gf)
            gv = gains(v3)
            gg = gains(gf)
            for k in (1, 2, 3):
                lv, lg = score_lead(v3, k), score_lead(gf, k)
                rec_ep = 2 * (k + 1)
                points.append((setting, "V3", s, k, gv[rec_ep], gv[f"eval{rec_ep}"], lv / lg, lv, lg, gv[4], gv[6]))
                leads_table[(setting, s, k)] = (lv, lg)
            say(f"{setting} s{s}: V3 leads {fmt([score_lead(v3, k) for k in (1, 2, 3)])}  gf1 leads {fmt([score_lead(gf, k) for k in (1, 2, 3)])}  "
                f"ratio {fmt([score_lead(v3, k) / score_lead(gf, k) for k in (1, 2, 3)])}")
            say(f"    V3 first-install gain_new after {gv['after']:.3f} ep4 {gv[4]:.3f} ep6 {gv[6]:.3f} ep8 {gv[8]:.3f}; "
                f"eval_gain after {gv['after_eval']:.3f} ep4 {gv['eval4']:.3f} ep6 {gv['eval6']:.3f} ep8 {gv['eval8']:.3f}")
            say(f"    gf1 first-install gain_new after {gg['after']:.3f} ep4 {gg[4]:.3f} ep6 {gg[6]:.3f} ep8 {gg[8]:.3f}; eval ep4 {gg['eval4']:.3f} ep6 {gg['eval6']:.3f}")
            # regrowth gains of V3 (events 1..3) at epochs 6, 8
            regs = []
            for ep in (6, 8):
                rec = epoch_record(v3, ep)
                regs.append([round(c["gain_new"], 4) for c in rec["channels"] if c["event"] >= 1])
            say(f"    V3 regrowth gain_new at ep6 {regs[0]}, ep8 {regs[1]}")
    for arm, pattern in a2.items():
        for s in SEEDS:
            run = probe(pattern.format(s=s))
            check_forced(run)
            gf = probe(a1["adam"][1].format(s=s))
            gv = gains(run)
            ratios = []
            for k in (1, 2, 3):
                lv, lg = score_lead(run, k), score_lead(gf, k)
                rec_ep = 2 * (k + 1)
                points.append(("adam", arm, s, k, gv[rec_ep], gv[f"eval{rec_ep}"], lv / lg, lv, lg, gv[4], gv[6]))
                ratios.append(lv / lg)
            say(f"{arm} s{s}: gain after {gv['after']:.3f} ep4 {gv[4]:.3f} ep6 {gv[6]:.3f} ep8 {gv[8]:.3f} eval4 {gv['eval4']:.3f}; "
                f"leads {fmt([score_lead(run, k) for k in (1, 2, 3)])} ratio {fmt(ratios)}")
            if arm == "rgf1":
                regs = []
                for ep in (6, 8):
                    rec = epoch_record(run, ep)
                    regs.append([round(c["gain_new"], 4) for c in rec["channels"] if c["event"] >= 1])
                say(f"    rgf1 regrowth gain_new at ep6 {regs[0]}, ep8 {regs[1]}")

    # point table
    say("--- points (setting, arm, seed, event, gain_new@pre-record, eval_gain@pre-record, ratio)")
    for p in points:
        say(f"  {p[0]:8s} {p[1]:7s} s{p[2]} e{p[3]} gain {p[4]:.3f} eval_gain {p[5]:.3f} ratio {p[6]:.3f} (V3 lead {p[7]:.3f}, gf1 lead {p[8]:.3f})")

    # rgf1 at event 1 equals V3?
    for s in SEEDS:
        r = probe(a2["rgf1"].format(s=s))
        v = probe(a1["adam"][0].format(s=s))
        f1 = probe(a2["fgf1"].format(s=s))
        g1 = probe(a1["adam"][1].format(s=s))
        say(f"  s{s}: rgf1 e1 FO == V3 e1 FO: {r['growth'][1]['first_order_improvements'] == v['growth'][1]['first_order_improvements']}; "
            f"fgf1 e1 FO == gf1 e1 FO: {f1['growth'][1]['first_order_improvements'] == g1['growth'][1]['first_order_improvements']}")

    # Adam's curve per event
    say("--- Adam curve per event (V3 + fgf0.2..fgf1), x = gain at the record preceding the event")
    adam_arms = ("V3", "fgf0.2", "fgf0.3", "fgf0.5", "fgf0.7", "fgf1")
    for gain_index, label in ((4, "gain_new"), (5, "eval_gain")):
        say(f"  gain measure: {label}")
        for k in (1, 2, 3):
            pts = [p for p in points if p[0] == "adam" and p[1] in adam_arms and p[3] == k]
            fit = Fit([p[gain_index] for p in pts], [p[6] for p in pts])
            say(f"   event {k}: n {fit.n} slope {fit.slope:.3f} R2 {fit.r2:.3f} sd {fit.sd:.3f} spearman {fit.spearman:.3f} t {fit.t:.3f}")
            # discordant pairs within seed and event
            disc = tot = 0
            for s in SEEDS:
                sp = [p for p in pts if p[2] == s]
                for a, b in itertools.combinations(sp, 2):
                    tot += 1
                    if (a[gain_index] - b[gain_index]) * (a[6] - b[6]) > 0:
                        disc += 1
            say(f"     discordant (gain and ratio both up) {disc}/{tot}")
            for setting in ("sgd", "sgd wd0", "adamw"):
                sp = sorted([p for p in points if p[0] == setting and p[3] == k], key=lambda p: p[2])
                res = [fit.assess(p[gain_index], p[6]) for p in sp]
                say(f"     {setting:8s} gain {fmt([p[gain_index] for p in sp], 3)} ratio {fmt([p[6] for p in sp])} "
                    f"pred {fmt([r[0] for r in res])} z {fmt([r[1] for r in res], 1)} outside {[r[2] for r in res]}")
            # rgf1 against the curve
            sp = sorted([p for p in points if p[0] == "adam" and p[1] == "rgf1" and p[3] == k], key=lambda p: p[2])
            res = [fit.assess(p[gain_index], p[6]) for p in sp]
            say(f"     rgf1     gain {fmt([p[gain_index] for p in sp], 3)} ratio {fmt([p[6] for p in sp])} z {fmt([r[1] for r in res], 1)} outside {[r[2] for r in res]}")
    # Same per-event curve including rgf1
    say("--- Adam curve per event, including rgf1 (gain_new)")
    for k in (1, 2, 3):
        pts = [p for p in points if p[0] == "adam" and p[3] == k]
        fit = Fit([p[4] for p in pts], [p[6] for p in pts])
        out_count = 0
        for setting in ("sgd", "sgd wd0"):
            for p in [q for q in points if q[0] == setting and q[3] == k]:
                out_count += fit.assess(p[4], p[6])[2]
        say(f"   event {k}: n {fit.n} slope {fit.slope:.3f} R2 {fit.r2:.3f} sd {fit.sd:.3f}; SGD+SGDwd0 outside {out_count}/6")
    # The plan's literal pooled fit: all events, V3 + A2 (incl. rgf1)
    say("--- pooled fit over events 1-3, Adam V3 + all A2 arms (incl rgf1), gain_new")
    for include_dup in (True, False):
        pts = [p for p in points if p[0] == "adam" and not (not include_dup and p[1] == "rgf1" and p[3] == 1)]
        fit = Fit([p[4] for p in pts], [p[6] for p in pts])
        say(f"  include rgf1@e1 dup {include_dup}: n {fit.n} slope {fit.slope:.3f} R2 {fit.r2:.3f} sd {fit.sd:.3f}")
        for setting in ("sgd", "sgd wd0", "adamw"):
            sp = [p for p in points if p[0] == setting]
            res = [fit.assess(p[4], p[6]) for p in sp]
            neg = sum(r[3] < 0 for r in res)
            outside = sum(r[2] for r in res)
            mean_factor = math.exp(np.mean([r[3] for r in res]))
            say(f"    {setting:8s}: residual<0 {neg}/9, outside {outside}/9, mean factor x{mean_factor:.3f}")
    # Alternative x per the plan's literal "epochs 4 and 6": all events against ep4 gain, and against ep6 gain
    say("--- alternative x: gain at epoch 4 (all events) and epoch 6 (all events), per event fits")
    for xi, label in ((9, "ep4"), (10, "ep6")):
        for k in (1, 2, 3):
            pts = [p for p in points if p[0] == "adam" and p[1] in adam_arms and p[3] == k]
            fit = Fit([p[xi] for p in pts], [p[6] for p in pts])
            zs = {}
            for setting in ("sgd", "sgd wd0"):
                sp = sorted([p for p in points if p[0] == setting and p[3] == k], key=lambda p: p[2])
                zs[setting] = [fit.assess(p[xi], p[6]) for p in sp]
            say(f"   x={label} event {k}: slope {fit.slope:.3f} R2 {fit.r2:.3f}; SGD z {fmt([r[1] for r in zs['sgd']], 1)} out {[r[2] for r in zs['sgd']]}; "
                f"SGDwd0 z {fmt([r[1] for r in zs['sgd wd0']], 1)} out {[r[2] for r in zs['sgd wd0']]}")

    # Round-3 figures: SGD V3 replay / SGD baseline replay at event 1; Adam V3 / gf1 replay at event 1
    say("--- round-3 reproduction at event 1")
    for s in SEEDS:
        sv = load(ROUND3 / f"resnet18_sgd_V3_eval_seed{s}_replay-adam-V3.json")
        sb = load(ROUND3 / f"resnet18_sgd_baseline_eval_seed{s}_replay-adam-V3.json")
        av = load(ROUND2 / f"resnet18_adam_V3_eval_seed{s}.json")
        ag = load(ROUND3 / f"resnet18_adam_V3_eval_seed{s}_gf1_replay-V3.json")
        ab = load(ROUND2 / f"resnet18_adam_baseline_eval_seed{s}_replay-V3.json")
        say(f"  s{s}: SGD V3/base e1 {score_lead(sv, 1) / score_lead(sb, 1):.3f}; Adam V3/gf1 e1 {score_lead(av, 1) / score_lead(ag, 1):.3f}; "
            f"Adam V3/base e1 {score_lead(av, 1) / score_lead(ab, 1):.3f}; "
            f"probe SGD V3 e1 lead == r3 twin: {abs(score_lead(sv, 1) - leads_table[('sgd', s, 1)][0]) < 1e-12}")

    path = Path(__file__).with_suffix(".txt")
    path.write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
