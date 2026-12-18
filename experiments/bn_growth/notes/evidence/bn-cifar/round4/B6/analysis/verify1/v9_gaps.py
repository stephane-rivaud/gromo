"""C22 detail: sorted best-second gaps for eval-mode runs, raw vs exact-tie merged."""
from vcommon import SEEDS, drop, load
for a in ("V3-eval", "base-eval"):
    for s in SEEDS:
        r = load(a, s)
        raw, mer = [], []
        for g in r["growth"]:
            d = drop(g, "eval"); el = g["selection"]["eligible"]
            v = sorted((d[i] for i in el), reverse=True); raw.append(v[0] - v[1])
            el2 = [i for i in el if not (i == 4 and 0 in el and d[0] == d[4])]
            v2 = sorted((d[i] for i in el2), reverse=True); mer.append(v2[0] - v2[1])
        print(a, s, "raw", [round(x, 4) for x in sorted(raw)][8:12], "merged", [round(x, 4) for x in sorted(mer)][8:12])
