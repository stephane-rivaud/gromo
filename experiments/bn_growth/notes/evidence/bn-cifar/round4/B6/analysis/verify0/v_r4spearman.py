"""Median Spearman(score, drop) per event in round-4 stage-B full runs, for comparison with B6."""
import glob, json, math, statistics as st
from pathlib import Path
EV = Path("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar")
def avg_rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0]*len(v); i = 0
    while i < len(v):
        j = i
        while j+1 < len(v) and v[o[j+1]] == v[o[i]]: j += 1
        for k in range(i, j+1): r[o[k]] = (i+j)/2+1
        i = j+1
    return r
def sp(a, b):
    ra, rb = avg_rank(a), avg_rank(b); ma, mb = st.fmean(ra), st.fmean(rb)
    return sum((x-ma)*(y-mb) for x, y in zip(ra, rb))/math.sqrt(sum((x-ma)**2 for x in ra)*sum((y-mb)**2 for y in rb))
files = sorted(glob.glob(str(EV/"round4/stageB/*.json")))
for name, fl in (("adam", [f for f in files if "_adam_" in f]), ("sgd", [f for f in files if "_sgd_" in f]), ("all", files)):
    for m in ("train", "eval"):
        rho = []
        for f in fl:
            for g in json.load(open(f))["growth"]:
                ls = g["line_search_all"]
                after = ls["loss_best_train_installed"] if m == "train" else ls["loss_best_eval"]
                rho.append(sp(g["first_order_improvements"], [ls[f"loss_before_{m}"]-x for x in after]))
        print(f"round-4 stage B {name} ({len(fl)} runs) Spearman(score, {m} drop): median {st.median(rho):+.3f} over {len(rho)} events")
