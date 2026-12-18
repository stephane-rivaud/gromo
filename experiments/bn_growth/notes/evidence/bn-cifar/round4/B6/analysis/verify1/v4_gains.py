"""C5, C6, C7, C10, C14, C15: install gains, their evolution, dead regrowths, rank correlations."""
from __future__ import annotations

from vcommon import ALL, NAMES, S0, SEEDS, chan, first, load, med


def rows(arm, s):
    r = load(arm, s)
    out = []
    for k, g in enumerate(r["growth"]):
        e = 2 * (k + 1)
        ci = g["channels_installed"]
        p2, end = chan(r, e + 2, k), chan(r, 50, k)
        def pc(c):
            if c is None or c.get("dead_fraction_new") is None:
                return None
            return c["dead_fraction_new"] >= 0.5
        def px(c):
            if c is None or not c.get("gain_new") or c.get("bias_new") is None:
                return None
            return c["bias_new"] / c["gain_new"] < -3
        out.append(dict(k=k, L=g["layer_index"], st=g["layer_index"] % 4, first=first(g), s=g["amplitude"],
                        w=g["added_neurons"], gi=ci["gain_new"], egi=ci.get("eval_gain_new"),
                        g2=p2["gain_new"] if p2 else None, g50=end["gain_new"] if end else None,
                        pc2=pc(p2), pc50=pc(end), px2=px(p2), px50=px(end),
                        df50=end.get("dead_fraction_new") if end else None,
                        w50=end["end"] - end["start"] if end else None))
    return out


R = {(a, s): rows(a, s) for a in ALL for s in SEEDS}


def cnt(xs):
    xs = [x for x in xs if x is not None]
    return f"{sum(xs)}/{len(xs)}"


print("== Identity check: eval_gain_new at install vs s* (V3 arms, B6) ==")
for a in ("V3-train", "V3-eval"):
    dev = max(abs(r["egi"] - r["s"]) / r["s"] for s in SEEDS for r in R[(a, s)])
    print(f"  {a}: max relative |eval_gain - s*| = {dev:.2e}")

print("\n== C5: median g@inst / s* by kind and stage ==")
for a in ("V3-train", "V3-eval", "V3", "gf1"):
    for kind in ("first", "regrow"):
        parts = []
        for st in range(4):
            v = [r["gi"] / r["s"] for s in SEEDS for r in R[(a, s)] if r["st"] == st and r["first"] == (kind == "first")]
            if v:
                parts.append(f"S{st} {med(v):.4f} (n={len(v)})")
        print(f"  {a:9s} {kind:6s}: " + "; ".join(parts))

print("\n== C6/C7: pooled regrowths per arm ==")
for a in ALL:
    reg = [r for s in SEEDS for r in R[(a, s)] if not r["first"]]
    fi = [r for s in SEEDS for r in R[(a, s)] if r["first"]]
    print(f"  {a:10s} regrowths n={len(reg)}: median gain inst {med([r['gi'] for r in reg]):.4f} +2 {med([r['g2'] for r in reg]):.4f}"
          f" ep50 {med([r['g50'] for r in reg]):.4f}; inst>=0.05 {sum(r['gi'] >= 0.05 for r in reg)}/{len(reg)};"
          f" dead pc +2 {cnt([r['pc2'] for r in reg])} 50 {cnt([r['pc50'] for r in reg])};"
          f" proxy +2 {cnt([r['px2'] for r in reg])} 50 {cnt([r['px50'] for r in reg])};"
          f" first installs n={len(fi)} median inst {med([r['gi'] for r in fi]):.4f}")
    for s in SEEDS:
        rg = [r for r in R[(a, s)] if not r["first"]]
        print(f"      s{s}: regrowths {len(rg)}, inst<0.05 {sum(r['gi'] < 0.05 for r in rg)}, dead50 pc {cnt([r['pc50'] for r in rg])}"
              f" px {cnt([r['px50'] for r in rg])}, dead+2 pc {cnt([r['pc2'] for r in rg])} px {cnt([r['px2'] for r in rg])}")

print("\n== C6/C7: V3-train regrowths by stage ==")
reg = [(s, r) for s in SEEDS for r in R[("V3-train", s)] if not r["first"]]
for st in range(4):
    v = [r for _, r in reg if r["st"] == st]
    if v:
        print(f"  S{st} n={len(v)}: inst {med([r['gi'] for r in v]):.4f} +2 {med([r['g2'] for r in v]):.4f} 50 {med([r['g50'] for r in v]):.4f};"
              f" dead50 pc {cnt([r['pc50'] for r in v])} px {cnt([r['px50'] for r in v])}")
dead = [(s, r) for s, r in reg if r["pc50"]]
print("  dead at 50 (pc):", [(s, r["k"], NAMES[r["L"]], round(r["gi"], 4)) for s, r in dead])
print("  of which inst < 0.05:", sum(r["gi"] < 0.05 for _, r in dead))
print("  dead at +2 (pc):", [(s, r["k"], NAMES[r["L"]], round(r["gi"], 4)) for s, r in reg if r["pc2"]])
print("  proxy dead 50 equal to pc dead 50 per event:", all(r["pc50"] == r["px50"] for _, r in reg))
print("  V3 partner regrowths gain inst >= 0.05:", [(s, r["k"], NAMES[r["L"]], round(r["gi"], 4)) for s in SEEDS for r in R[("V3", s)] if not r["first"] and r["gi"] >= 0.05])
v3reg = [r for s in SEEDS for r in R[("V3", s)] if not r["first"]]
print("  V3 partner regrowths by stage:", {st: (len([r for r in v3reg if r['st'] == st]), med([r['gi'] for r in v3reg if r['st'] == st]),
                                            med([r['g2'] for r in v3reg if r['st'] == st]), med([r['g50'] for r in v3reg if r['st'] == st]))
                                       for st in range(4) if any(r['st'] == st for r in v3reg)})

print("\n== C14/C15: V3-eval seeds ==")
for s in SEEDS:
    rr = R[("V3-eval", s)]
    f0 = [round(r["gi"], 4) for r in rr if r["first"] and r["L"] in S0]
    r0 = [r for r in rr if not r["first"] and r["L"] in S0]
    reg = [r for r in rr if not r["first"]]
    print(f"  s{s}: stage0 first installs gain {f0}; stage0 regrowths n={len(r0)}")
    if r0:
        gi = [r["gi"] for r in r0]
        print(f"      st0 regrow inst median {med(gi):.4f} range {min(gi):.4f}-{max(gi):.4f}; +2 {med([r['g2'] for r in r0]):.4f};"
              f" 50 {med([r['g50'] for r in r0]):.4f}; dead pc +2 {cnt([r['pc2'] for r in r0])} 50 {cnt([r['pc50'] for r in r0])}")
    print(f"      all regrowths n={len(reg)}: inst<0.05 {sum(r['gi'] < 0.05 for r in reg)}; dead50 pc {cnt([r['pc50'] for r in reg])};"
          f" layers of dead: {sorted(set(NAMES[r['L']] for r in reg if r['pc50']))}; final {100 * load('V3-eval', s)['final_test']['accuracy']:.2f}")
v3s0 = [r for s in SEEDS for r in R[("V3", s)] if not r["first"] and r["L"] in S0]
print(f"  V3 partner stage-0 regrowths n={len(v3s0)}: inst median {med([r['gi'] for r in v3s0]):.4f};"
      f" proxy dead +2 {cnt([r['px2'] for r in v3s0])} 50 {cnt([r['px50'] for r in v3s0])}")

print("\n== C10: per V3-by-drop run ==")
import statistics


def spearman(x, y):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        rk = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for t in range(i, j + 1):
                rk[order[t]] = (i + j) / 2 + 1
            i = j + 1
        return rk
    rx, ry = rank(x), rank(y)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den


acc, deadch, chlevel, chlevel_reg, st3, par = [], [], [], [], [], []
for a in ("V3-train", "V3-eval"):
    for s in SEEDS:
        run = load(a, s)
        rr = R[(a, s)]
        dch = sum(r["w"] for r in rr if not r["first"] and r["pc50"])
        cl = sum(r["df50"] * r["w"] for r in rr if r["df50"] is not None)
        clr = sum(r["df50"] * r["w"] for r in rr if r["df50"] is not None and not r["first"])
        s3 = sum(r["w"] for r in rr if r["st"] == 3)
        acc.append(100 * run["final_test"]["accuracy"]); deadch.append(dch); chlevel.append(cl); chlevel_reg.append(clr)
        st3.append(s3); par.append(run["final_parameters"])
        print(f"  {a} s{s}: acc {acc[-1]:.2f} dead regrowth ch {dch} channel-level dead (all events) {cl:.1f} (regrowths {clr:.1f})"
              f" stage3 ch {s3} params {par[-1]}")
print(f"  Spearman acc~deadch {spearman(acc, deadch):+.3f}; acc~chlevel(all) {spearman(acc, chlevel):+.3f};"
      f" acc~chlevel(regrowths) {spearman(acc, chlevel_reg):+.3f}; acc~stage3 {spearman(acc, st3):+.3f};"
      f" acc~params {spearman(acc, par):+.3f}; params~deadch {spearman(par, deadch):+.3f}")
base = {s: 100 * load("base", s)["final_test"]["accuracy"] for s in SEEDS}
print("  acc - baseline partner:", [f"{a} s{s} {100 * load(a, s)['final_test']['accuracy'] - base[s]:+.2f}" for a in ("V3-train", "V3-eval") for s in SEEDS])
