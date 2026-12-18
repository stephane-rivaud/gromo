"""Recompute Adam's curve (ratio of arm lead to Adam gf1 lead vs first-install gain) and SGD residuals."""
import json
import math
from pathlib import Path

import numpy as np

A = Path("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/round4/stageA")


def lead(growth: dict) -> float:
    """Score lead: max stage-0 first-order score over max outside stage 0."""
    f = growth["first_order_improvements"]
    return max(f[0], f[4]) / max(f[i] for i in range(8) if i not in (0, 4))


def first_install(run: dict, epoch: int, key: str) -> float:
    """Event-0 channel value at an epoch record."""
    rec = next(e for e in run["epochs"] if e["epoch"] == epoch)
    return next(c for c in rec["channels"] if c["event"] == 0)[key]


def load(name: str) -> dict:
    return json.loads((A / f"{name}.json").read_text())


def points(prefix: str, suffix: str, comparator_prefix: str, comparator_suffix: str, key: str):
    out = []
    for s in range(3):
        run = load(f"{prefix}_seed{s}{suffix}")
        comp = load(f"{comparator_prefix}_seed{s}{comparator_suffix}")
        for k in (1, 2, 3):
            ratio = lead(run["growth"][k]) / lead(comp["growth"][k])
            x = first_install(run, 2 * (k + 1), key)
            out.append((s, k, x, ratio))
    return out


ADAM_ARMS = ["", "_fgf0.2", "_fgf0.3", "_fgf0.5", "_fgf0.7", "_fgf1"]


def adam_curve(key: str, with_rgf1: bool = False):
    pts = []
    arms = ADAM_ARMS + (["_rgf1"] if with_rgf1 else [])
    for arm in arms:
        for p in points("resnet18_adam_V3_eval", f"{arm}_forced_lsall_stop8", "resnet18_adam_V3_eval", "_gf1_forced_lsall_stop8", key):
            pts.append((arm or "V3",) + p)
    return pts


def fit(xs, ys):
    X = np.column_stack([np.ones(len(xs)), xs])
    beta, *_ = np.linalg.lstsq(X, ys, rcond=None)
    res = ys - X @ beta
    sd = math.sqrt(res @ res / (len(xs) - 2))
    return beta, sd, X


def predict(beta, sd, X, x0, t=2.120):
    xtx_inv = np.linalg.inv(X.T @ X)
    v = np.array([1.0, x0])
    se = sd * math.sqrt(1 + v @ xtx_inv @ v)
    mu = beta @ v
    return mu, mu - t * se, mu + t * se


for key in ("gain_new", "eval_gain_new"):
    print("==== x =", key)
    adam = adam_curve(key)
    sgd = points("resnet18_sgd_V3_eval", "_forced_lsall_stop8", "resnet18_sgd_V3_eval", "_gf1_forced_lsall_stop8", key)
    sgdwd0 = points("resnet18_sgd_V3_eval", "_wd0_forced_lsall_stop8", "resnet18_sgd_V3_eval", "_wd0_gf1_forced_lsall_stop8", key)
    for k in (1, 2, 3):
        a = [p for p in adam if p[2] == k]
        xs = np.log([p[3] for p in a]); ys = np.log([p[4] for p in a])
        beta, sd, X = fit(xs, ys)
        rho = None
        # spearman
        rx = np.argsort(np.argsort(xs)); ry = np.argsort(np.argsort(ys))
        rho = np.corrcoef(rx, ry)[0, 1]
        line = f"event {k}: slope {beta[1]:+.3f} sd {sd:.3f} spearman {rho:+.3f}"
        print(line)
        for label, pts in (("sgd", sgd), ("sgd_wd0", sgdwd0)):
            zs = []
            for (s, kk, x, r) in pts:
                if kk != k:
                    continue
                mu, lo, hi = predict(beta, sd, X, math.log(x))
                z = (math.log(r) - mu) / sd
                zs.append(f"s{s} x={x:.3f} r={r:.2f} pred={math.exp(mu):.2f} z={z:+.1f}{' OUT' if not (lo <= math.log(r) <= hi) else ''}")
            print("   ", label, "; ".join(zs))
        if key == "gain_new":
            # leave-one-out for Adam V3 points
            for i, p in enumerate(a):
                if p[0] != "V3":
                    continue
                keep = [q for j, q in enumerate(a) if j != i]
                b2, sd2, X2 = fit(np.log([q[3] for q in keep]), np.log([q[4] for q in keep]))
                mu, lo, hi = predict(b2, sd2, X2, math.log(p[3]), t=2.131)
                print(f"    LOO Adam V3 s{p[1]}: r={p[4]:.2f} pred={math.exp(mu):.2f} z={(math.log(p[4]) - mu) / sd2:+.1f} {'OUT' if not (lo <= math.log(p[4]) <= hi) else 'in'}")
    if key == "gain_new":
        print("event-1 Adam curve points (arm, seed, gain, ratio):")
        for p in sorted([p for p in adam if p[2] == 1], key=lambda q: q[3]):
            print(f"   {p[0]:7s} s{p[1]} {p[3]:.3f} {p[4]:.2f}")
        # pooled fit, all events, with rgf1
        pooled = adam_curve(key, with_rgf1=True)
        xs = np.log([p[3] for p in pooled]); ys = np.log([p[4] for p in pooled])
        beta, sd, X = fit(xs, ys)
        print(f"pooled n={len(pooled)} slope {beta[1]:+.3f} sd {sd:.3f}")
        for label, pts in (("sgd", sgd), ("sgd_wd0", sgdwd0)):
            res = []; out = 0
            for (s, k, x, r) in pts:
                mu, lo, hi = predict(beta, sd, X, math.log(x), t=2.0)
                res.append(math.log(r) - mu)
                out += not (lo <= math.log(r) <= hi)
            print(f"   pooled {label}: outside {out}/9, negative residuals {sum(r < 0 for r in res)}/9, mean ratio x{math.exp(np.mean(res)):.2f}")

# gain growth from install to epoch 4
print("==== first-install gain growth, install -> epoch 4")
for label, name in (("adam", "resnet18_adam_V3_eval_seed{s}_forced_lsall_stop8"), ("sgd", "resnet18_sgd_V3_eval_seed{s}_forced_lsall_stop8")):
    vals = []
    for s in range(3):
        run = load(name.format(s=s))
        inst = next(c for c in run["growth"][0]["channels_after_growth"] if c["event"] == 0)["gain_new"]
        ep4 = first_install(run, 4, "gain_new")
        vals.append((inst, ep4, ep4 - inst))
    print(label, [(round(a, 4), round(b, 4), round(c, 4)) for a, b, c in vals])
