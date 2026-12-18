"""C15 per-event detail for V3-eval s1; C10 extra Spearman (params vs alternative dead measures)."""
from v4_gains import R, spearman, NAMES, load, SEEDS
print("\nV3-eval s1 regrowths: (event, layer, gain inst, dead+2 pc, dead50 pc, df50)")
for r in R[("V3-eval", 1)]:
    if not r["first"]:
        print(f"  ev{r['k']:2d} {NAMES[r['L']]} {r['gi']:.4f} {r['pc2']} {r['pc50']} {r['df50']}")
par, dch, cl = [], [], []
for a in ("V3-train", "V3-eval"):
    for s in SEEDS:
        rr = R[(a, s)]
        par.append(load(a, s)["final_parameters"])
        dch.append(sum(r["w"] for r in rr if not r["first"] and r["pc50"]))
        cl.append(sum(r["df50"] * r["w"] for r in rr if r["df50"] is not None))
print("params~deadch", round(spearman(par, dch), 3), "params~chlevel", round(spearman(par, cl), 3))
