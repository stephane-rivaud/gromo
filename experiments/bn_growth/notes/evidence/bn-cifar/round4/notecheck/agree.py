"""Recompute layer-level agreement and Spearman between TINY score and realised drops."""
import glob, json, os, math
from collections import defaultdict
import numpy as np
R4 = "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/round4"
S0 = (0, 4); OT = (1, 2, 3, 5, 6, 7)
def ranks(v):
    a = np.asarray(v, float); o = np.argsort(-a, kind="mergesort"); r = np.empty(len(a)); p = 0
    while p < len(a):
        e = p
        while e + 1 < len(a) and a[o[e+1]] == a[o[p]]: e += 1
        r[o[p:e+1]] = (p+e)/2+1; p = e+1
    return r
def sp(a, b):
    ra, rb = ranks(a), ranks(b); ra -= ra.mean(); rb -= rb.mean()
    return float((ra*rb).sum()/math.sqrt((ra*ra).sum()*(rb*rb).sum()))
def best(v):
    m = max(v); return {i for i, x in enumerate(v) if x == m}
def group(name):
    opt = name.split("_")[1]
    lr = None
    if opt == "sgd": lr = "0.005" if "lr0.005" in name else "0.05"
    if opt == "adam": lr = "1e-4" if "lr0.0001" in name else "1e-3"
    gain1 = ("_gf1_" in name)
    return opt, lr, gain1
rows = []
for stage in ("stageA", "stageB"):
    for f in sorted(glob.glob(f"{R4}/{stage}/*.json")):
        name = os.path.basename(f)[:-5]; d = json.load(open(f))
        for k, g in enumerate(d["growth"]):
            s = g["line_search_all"]; F = [float(x) for x in g["first_order_improvements"]]
            de = [s["loss_before_eval"] - x for x in s["loss_best_eval"]]
            dt = [s["loss_before_train"] - x for x in s["loss_best_train_installed"]]
            opt, lr, g1 = group(name)
            rows.append(dict(stage=stage, name=name, k=k, opt=opt, lr=lr, gf1=g1,
                             ae=bool(best(F) & best(de)), at=bool(best(F) & best(dt)),
                             se=sp(F, de), st=sp(F, dt), F=F, de=de, dt=dt))
def summ(sel, label):
    n = len(sel)
    if not n: return
    ae = sum(r["ae"] for r in sel); at = sum(r["at"] for r in sel)
    print(f"{label:45s} n={n:3d} agree eval {ae}/{n}={ae/n:.1%} train {at}/{n}={at/n:.1%} | med sp e {np.median([r['se'] for r in sel]):+.3f} t {np.median([r['st'] for r in sel]):+.3f}")
A = [r for r in rows if r["stage"] == "stageA"]; B = [r for r in rows if r["stage"] == "stageB"]
summ(A, "stageA all")
summ([r for r in A if r["opt"] == "adam" and r["lr"] == "1e-3"], "stageA adam lr1e-3")
summ([r for r in A if r["opt"] == "sgd" and r["lr"] == "0.05"], "stageA sgd lr0.05 (wd any)")
summ([r for r in A if r["opt"] == "sgd" and r["lr"] == "0.05" and "_wd0" not in r["name"]], "stageA sgd lr0.05 wd5e-4")
summ([r for r in A if r["opt"] == "adamw"], "stageA adamw")
summ([r for r in A if r["gf1"]], "stageA gf1 (all-scope floor)")
summ([r for r in A if r["name"].endswith("_stop2")], "stageA A0")
summ(B, "stageB all")
for arm in ("fgf1", "rgf1", "sgd"):
    summ([r for r in B if (arm in r["name"] if arm != "sgd" else r["opt"] == "sgd")], f"stageB {arm}")
summ([r for r in B if r["opt"] == "adam"], "stageB adam")
# per-arm spearman SGD lr0.05 stage A
arms = defaultdict(list)
for r in A:
    if r["opt"] == "sgd" and r["lr"] == "0.05":
        key = r["name"].replace("_seed0", "_seedX").replace("_seed1", "_seedX").replace("_seed2", "_seedX")
        arms[key].append(r)
for k, v in sorted(arms.items()): summ(v, k[:45])
