"""Independent verification of B6 held-out claims (C16-C18, heldout-C0..C7). Read-only on evidence."""
import glob
import json
import math
import statistics as st
from pathlib import Path

EV = Path("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar")
SHORT = ["S0B0", "S1B0", "S2B0", "S3B0", "S0B1", "S1B1", "S2B1", "S3B1"]
OTHER = {"train": "eval", "eval": "train"}
out = []
P = out.append


def ld(p):
    with open(p) as f:
        return json.load(f)


def se(x):
    if len(x) < 2:
        return float("nan")
    return st.stdev(x) / math.sqrt(len(x))


def q(x, p):
    """Quantile with linear interpolation (numpy default)."""
    s = sorted(x)
    pos = (len(s) - 1) * p
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def din(ls, m):
    if m == "train":
        return [ls["loss_before_train"] - x for x in ls["loss_best_train_installed"]]
    return [ls["loss_before_eval"] - x for x in ls["loss_best_eval"]]


def dho(ls, m):
    if m == "train":
        return [ls["held_out_loss_before_train"] - x for x in ls["held_out_loss_best_train_installed"]]
    return [ls["held_out_loss_before_eval"] - x for x in ls["held_out_loss_best_eval"]]


def amax_low(v):
    b = max(v)
    return min(i for i in range(len(v)) if v[i] == b)


def amax_set(v):
    b = max(v)
    return {i for i in range(len(v)) if v[i] == b}


def crank(v, i):
    return 1 + sum(1 for x in v if x > v[i])


def avg_rank(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = avg_rank(a), avg_rank(b)
    ma, mb = st.fmean(ra), st.fmean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den


rows = {}
nonfinite = 0
himg = set()
for m in ("train", "eval"):
    for v in ("V3", "baseline"):
        for s in (0, 1, 2):
            r = ld(EV / f"round4/B6/runs/resnet18_adam_{v}_eval_seed{s}_lsall_seldrop-{m}.json")
            lst = []
            for k, g in enumerate(r["growth"]):
                ls = g["line_search_all"]
                himg.add(ls["held_out_images"])
                for key in ("held_out_loss_before_eval", "held_out_loss_before_train"):
                    nonfinite += not math.isfinite(ls[key])
                for key in ("held_out_loss_best_eval", "held_out_loss_best_train_installed", "loss_best_eval", "loss_best_train_installed"):
                    nonfinite += sum(not math.isfinite(x) for x in ls[key])
                fo = g["first_order_improvements"]
                lst.append(dict(k=k, c=g["layer_index"], t=g["free_choice_index"], fo=fo,
                                din={mm: din(ls, mm) for mm in ("train", "eval")},
                                dho={mm: dho(ls, mm) for mm in ("train", "eval")},
                                elig=[i for i in range(8) if ls["best_amplitude"][i] > 0],
                                tset=amax_set(fo)))
            rows[(m, v, s)] = lst

P(f"held_out_images values: {himg}; non-finite count: {nonfinite}")

# ---------- C0 integrity ----------
lt8 = sum(len(e["elig"]) < 8 for L in rows.values() for e in L)
tin = sum(e["t"] not in e["elig"] for L in rows.values() for e in L)
hb_diff = 0
for (m, v, s), L in rows.items():
    for e in L:
        h = e["dho"][m]
        hb_all = amax_low(h)
        hb_el = max(e["elig"], key=lambda i: (h[i], -i))
        hb_diff += hb_all != hb_el
P(f"C0: fewer than 8 eligible {lt8}/240; TINY ineligible {tin}/240; held-out best all vs eligible differ {hb_diff}/240")

# ---------- (1) held-out advantage ----------
P("\n== (1) held-out advantage h(c)-h(f), own mode ==")
pooled = {"train": [], "eval": []}
for (m, v, s), L in rows.items():
    a = [0.0 if e["c"] == e["t"] else e["dho"][m][e["c"]] - e["dho"][m][e["t"]] for e in L]
    pooled[m] += a
    P(f"drop-{m} {v} s{s}: mean {st.fmean(a):+.5f} (SE {se(a):.5f}) median {st.median(a):+.5f} >0 {sum(x>0 for x in a)} <0 {sum(x<0 for x in a)} =0 {sum(x==0 for x in a)}")
for m in ("train", "eval"):
    a = pooled[m]
    P(f"pooled drop-{m}: mean {st.fmean(a):+.5f} median {st.median(a):+.5f} >0 {sum(x>0 for x in a)} <0 {sum(x<0 for x in a)} =0 {sum(x==0 for x in a)} /{len(a)}")

# ---------- (2) top-1 ----------
P("\n== (2) top-1 held-out agreement ==")
for m in ("train", "eval"):
    tc = tt = 0
    rc_all, rt_all, sc_all, stt_all, hc_all, ht_all, hb_all = [], [], [], [], [], [], []
    exp_ties = 0.0
    for v in ("V3", "baseline"):
        for s in (0, 1, 2):
            L = rows[(m, v, s)]
            ac = at = 0
            for e in L:
                h = e["dho"][m]
                hb = amax_low(h)
                ac += e["c"] == hb
                at += e["t"] == hb
                rc_all.append(crank(h, e["c"]))
                rt_all.append(crank(h, e["t"]))
                sc_all.append(max(h) - h[e["c"]])
                stt_all.append(max(h) - h[e["t"]])
                hc_all.append(h[e["c"]])
                ht_all.append(h[e["t"]])
                hb_all.append(max(h))
                exp_ties += len(amax_set(h)) / 8
            tc += ac
            tt += at
            P(f"drop-{m} {v} s{s}: chosen top1 {ac}/20 TINY {at}/20")
    n = len(rc_all)
    P(f"pooled drop-{m}: chosen {tc}/{n} = {100*tc/n:.1f}% (n/8 = {n/8:.1f}; with held-out ties {exp_ties:.2f}); TINY {tt}/{n}")
    P(f"   held-out rank chosen mean {st.fmean(rc_all):.2f} median {st.median(rc_all)}; TINY mean {st.fmean(rt_all):.2f} median {st.median(rt_all)}")
    P(f"   shortfall chosen mean {st.fmean(sc_all):.5f} median {st.median(sc_all):.5f}; TINY mean {st.fmean(stt_all):.5f}")
    P(f"   mean held-out drop chosen {st.fmean(hc_all):.5f} TINY {st.fmean(ht_all):.5f} best {st.fmean(hb_all):.5f}")

# ---------- C16/C18 ratios ----------
P("\n== shrink ratios h(c)/d(c), d(c)-h(c), advantage kept ==")
for m in ("train", "eval"):
    pr, padv_h, padv_d = [], [], []
    for v in ("V3", "baseline"):
        for s in (0, 1, 2):
            L = rows[(m, v, s)]
            ratio = [e["dho"][m][e["c"]] / e["din"][m][e["c"]] for e in L]
            shr = [e["din"][m][e["c"]] - e["dho"][m][e["c"]] for e in L]
            ah = [0.0 if e["c"] == e["t"] else e["dho"][m][e["c"]] - e["dho"][m][e["t"]] for e in L]
            ad = [0.0 if e["c"] == e["t"] else e["din"][m][e["c"]] - e["din"][m][e["t"]] for e in L]
            pr += ratio
            padv_h += ah
            padv_d += ad
            P(f"drop-{m} {v} s{s}: median h/d {st.median(ratio):.3f}; median shrink {st.median(shr):+.5f}; adv kept {st.fmean(ah)/st.fmean(ad):.3f} (in-sample adv mean {st.fmean(ad):+.5f})")
    P(f"pooled drop-{m}: median h/d {st.median(pr):.3f} IQR {q(pr,0.25):.3f}-{q(pr,0.75):.3f}; adv kept {st.fmean(padv_h)/st.fmean(padv_d):.3f}")

# ---------- C17 / C2 context ----------
P("\n== TINY's choice in drop-train runs; signs ==")
for m in ("train", "eval"):
    for v in ("V3", "baseline"):
        for s in (0, 1, 2):
            L = rows[(m, v, s)]
            tl = [SHORT[e["t"]] for e in L]
            ht = [e["dho"][m][e["t"]] for e in L]
            hc = [e["dho"][m][e["c"]] for e in L]
            dt = [e["din"][m][e["t"]] for e in L]
            P(f"drop-{m} {v} s{s}: TINY=S0B0 {sum(x=='S0B0' for x in tl)}/20, TINY in stage0 {sum(e['t']%4==0 for e in L)}/20, "
              f"tset has stage0 {sum(bool(e['tset'] & {0,4}) for e in L)}/20, |tset|>1 {sum(len(e['tset'])>1 for e in L)}; "
              f"held-out TINY drop neg {sum(x<0 for x in ht)} median {st.median(ht):+.4f} mean {st.fmean(ht):+.5f} min {min(ht):+.3f}; "
              f"chosen held-out median {st.median(hc):+.4f}; in-sample TINY neg {sum(x<0 for x in dt)} mean {st.fmean(dt):+.5f}")
for m in ("train", "eval"):
    L = [e for (mm, v, s), LL in rows.items() if mm == m for e in LL]
    P(f"drop-{m}: TINY=S0B0 {sum(e['t']==0 for e in L)}/120; best-score set has stage0 {sum(bool(e['tset'] & {0,4}) for e in L)}/120")
for v in ("V3", "baseline"):
    L = [e for (mm, vv, s), LL in rows.items() if mm == "train" and vv == v for e in LL]
    dt = [e["din"]["train"][e["t"]] for e in L]
    ht = [e["dho"]["train"][e["t"]] for e in L]
    sub = [0.0 if e["c"] == e["t"] else e["dho"]["train"][e["c"]] - e["dho"]["train"][e["t"]] for e in L if e["dho"]["train"][e["t"]] > 0]
    P(f"drop-train {v}: TINY in-sample neg {sum(x<0 for x in dt)}/60 mean {st.fmean(dt):+.5f}; held-out neg {sum(x<0 for x in ht)}/60; "
      f"adv where TINY held-out>0: n={len(sub)} mean {(st.fmean(sub) if sub else float("nan")):+.5f} SE {se(sub):.5f} >0 {sum(x>0 for x in sub)}")

# ---------- (3) shrinkage ----------
P("\n== (3) shrinkage d-h own mode ==")
for m in ("train", "eval"):
    sc, stn, so, dc, paired, sdo, gaps = [], [], [], [], [], [], []
    paired_by = {"V3": [], "baseline": []}
    run_paired = {}
    for (mm, v, s), L in rows.items():
        if mm != m:
            continue
        rp = []
        for e in L:
            sh = [e["din"][m][i] - e["dho"][m][i] for i in range(8)]
            sc.append(sh[e["c"]])
            stn.append(sh[e["t"]])
            oth = [sh[i] for i in e["elig"] if i != e["c"]]
            so += oth
            dc.append(e["din"][m][e["c"]])
            x = sh[e["c"]] - st.fmean(oth)
            paired.append(x)
            paired_by[v].append(x)
            rp.append(x)
            sdo.append(st.stdev(oth))
            srt = sorted((e["din"][m][i] for i in e["elig"]), reverse=True)
            gaps.append(srt[0] - srt[1])
        run_paired[(v, s)] = st.fmean(rp)
    P(f"drop-{m} n={len(sc)}: chosen mean {st.fmean(sc):+.5f} (SE {se(sc):.5f}) median {st.median(sc):+.5f}; mean in-sample chosen drop {st.fmean(dc):.5f}; ratio {st.fmean(sc)/st.fmean(dc):.3f}")
    P(f"   TINY mean {st.fmean(stn):+.5f} (SE {se(stn):.5f}) median {st.median(stn):+.5f}")
    P(f"   non-chosen eligible (n={len(so)}) mean {st.fmean(so):+.5f} (SE {se(so):.5f})")
    P(f"   paired excess mean {st.fmean(paired):+.5f} (SE {se(paired):.5f}) median {st.median(paired):+.5f} >0 {sum(x>0 for x in paired)}/{len(paired)}; "
      f"excess / mean chosen drop {st.fmean(paired)/st.fmean(dc):.3f}; t = {st.fmean(paired)/se(paired):.2f}")
    for v in ("V3", "baseline"):
        P(f"   {v}: paired excess {st.fmean(paired_by[v]):+.5f} (SE {se(paired_by[v]):.5f})")
    P(f"   per-run paired excess means: " + ", ".join(f"{k[0]} s{k[1]} {x:+.5f}" for k, x in run_paired.items()))
    P(f"   noise scale (median within-event SD non-chosen shrink) {st.median(sdo):.5f}; median top-2 gap {st.median(gaps):.5f}")

# ---------- (4) in-sample advantage, coincidence ----------
P("\n== (4) in-sample d(c)-d(f) own mode ==")
for m in ("train", "eval"):
    pa, co = [], []
    for v in ("V3", "baseline"):
        rel = []
        for s in (0, 1, 2):
            L = rows[(m, v, s)]
            a = [e["din"][m][e["c"]] - e["din"][m][e["t"]] for e in L]
            pa += a
            co += [(v, s, e["k"]) for e in L if e["c"] == e["t"]]
            rel += [(e["din"][m][e["c"]] - e["din"][m][e["t"]]) / e["din"][m][e["c"]] for e in L if e["c"] != e["t"]]
            P(f"drop-{m} {v} s{s}: mean {st.fmean(a):.5f}")
        P(f"   {v} share given up (disagreement events) median {st.median(rel):.3f} quartiles {q(rel,0.25):.3f}-{q(rel,0.75):.3f} n={len(rel)}")
    P(f"pooled drop-{m}: mean {st.fmean(pa):+.5f} median {st.median(pa):+.5f} >0 {sum(x>0 for x in pa)} <0 {sum(x<0 for x in pa)}; coincidences {len(co)}: {co}")

# ---------- (5) score vs drop ----------
P("\n== (5) best-score set intersects best-drop set ==")
for dm in ("train", "eval"):
    obs = exp = n = 0
    for (m, v, s), L in rows.items():
        for e in L:
            ds = amax_set(e["din"][dm])
            obs += bool(ds & e["tset"])
            exp += len(ds) / 8
            n += 1
    P(f"{dm}-mode drop, all 12 runs: {obs}/{n} = {100*obs/n:.1f}% (random {exp:.1f}/{n} = {100*exp/n:.1f}%)")
    for rm in ("train", "eval"):
        obs = n = 0
        for (m, v, s), L in rows.items():
            if m != rm:
                continue
            for e in L:
                obs += bool(amax_set(e["din"][dm]) & e["tset"])
                n += 1
        P(f"   {dm}-mode drop in drop-{rm} runs: {obs}/{n}")
for dm in ("train", "eval"):
    rho_all = [spearman(e["fo"], e["din"][dm]) for L in rows.values() for e in L]
    P(f"Spearman(score, {dm} drop) median over 240 events {st.median(rho_all):.3f}")
    for rm in ("train", "eval"):
        rho = [spearman(e["fo"], e["din"][dm]) for (m, v, s), L in rows.items() if m == rm for e in L]
        P(f"   in drop-{rm} runs: median {st.median(rho):.3f}")
rho_own = [spearman(e["fo"], e["din"][m]) for (m, v, s), L in rows.items() for e in L]
P(f"Spearman(score, own-mode drop) median: train runs {st.median([spearman(e['fo'], e['din']['train']) for (m,v,s),L in rows.items() if m=='train' for e in L]):.3f}, "
  f"eval runs {st.median([spearman(e['fo'], e['din']['eval']) for (m,v,s),L in rows.items() if m=='eval' for e in L]):.3f}")
inter = sum(bool(amax_set(e["din"]["eval"]) & amax_set(e["din"]["train"])) for L in rows.values() for e in L)
P(f"eval-best and train-best sets intersect, B6: {inter}/240 = {100*inter/240:.1f}%")

# round-4 stage-B
P("\n== round-4 stage B ==")
files = sorted(glob.glob(str(EV / "round4/stageB/*.json")))
groups = {"adam": [f for f in files if "_adam_" in f], "sgd": [f for f in files if "_sgd_" in f]}
groups["all"] = files
for name, fl in groups.items():
    res = {}
    for dm in ("eval", "train"):
        obs = n = s0 = 0
        exp = 0.0
        for f in fl:
            for g in ld(f)["growth"]:
                ls = g["line_search_all"]
                ds = amax_set(din(ls, dm))
                ts = amax_set(g["first_order_improvements"])
                obs += bool(ds & ts)
                exp += len(ds) / 8
                n += 1
                s0 += bool(ts & {0, 4})
        res[dm] = (obs, n, exp, s0)
    inter = n = 0
    for f in fl:
        for g in ld(f)["growth"]:
            ls = g["line_search_all"]
            inter += bool(amax_set(din(ls, "eval")) & amax_set(din(ls, "train")))
            n += 1
    P(f"{name} ({len(fl)} runs): eval {res['eval'][0]}/{res['eval'][1]} = {100*res['eval'][0]/res['eval'][1]:.1f}%, "
      f"train {res['train'][0]}/{res['train'][1]} = {100*res['train'][0]/res['train'][1]:.1f}%; best-score set in stage 0 {res['eval'][3]}/{n}; "
      f"eval/train best intersect {inter}/{n} = {100*inter/n:.1f}%")

# ---------- (6) other mode ----------
P("\n== (6) other mode ==")
for m in ("train", "eval"):
    o = OTHER[m]
    L = [(v, e) for (mm, v, s), LL in rows.items() if mm == m for e in LL]
    rk = [crank(e["din"][o], e["c"]) for v, e in L]
    rt = [crank(e["din"][o], e["t"]) for v, e in L]
    r1 = {vv: sum(1 for (v, e) in L if v == vv and crank(e["din"][o], e["c"]) == 1) for vv in ("V3", "baseline")}
    frac = [e["din"][o][e["c"]] / max(e["din"][o]) for v, e in L]
    ain = [e["din"][o][e["c"]] - e["din"][o][e["t"]] for v, e in L]
    aho = [e["dho"][o][e["c"]] - e["dho"][o][e["t"]] for v, e in L]
    P(f"drop-{m} runs, chosen {o}-rank mean {st.fmean(rk):.2f} median {st.median(rk)} rank1 {sum(x==1 for x in rk)}/120 {r1}; "
      f"TINY {o}-rank mean {st.fmean(rt):.2f} rank1 {sum(x==1 for x in rt)}/120; chosen/best {o} drop median {st.median(frac):.3f}")
    P(f"   {o} drop chosen-TINY in-sample mean {st.fmean(ain):+.5f} median {st.median(ain):+.5f} >0 {sum(x>0 for x in ain)}; "
      f"held-out mean {st.fmean(aho):+.5f} median {st.median(aho):+.5f} >0 {sum(x>0 for x in aho)}")
    for vv in ("V3", "baseline"):
        Lv = [e for v, e in L if v == vv]
        P(f"   {vv}: chosen {o} drop neg in-sample {sum(e['din'][o][e['c']]<0 for e in Lv)}/60 held-out {sum(e['dho'][o][e['c']]<0 for e in Lv)}/60; "
          f"TINY {o} drop neg in-sample {sum(e['din'][o][e['t']]<0 for e in Lv)}/60")

Path(__file__).with_suffix(".txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
