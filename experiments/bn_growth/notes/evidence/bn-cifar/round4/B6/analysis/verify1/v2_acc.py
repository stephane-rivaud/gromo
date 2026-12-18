"""C8, C9, C18: accuracy and parameter contrasts; epoch-2 parameter ratio; train-loss gaps; recovered fraction."""
from __future__ import annotations

from vcommon import SEEDS, load, msd


def acc(arm, s):
    return 100 * load(arm, s)["final_test"]["accuracy"]


def par(arm, s):
    return load(arm, s)["final_parameters"]


def tl50(arm, s):
    return load(arm, s)["epochs"][49]["train_loss"]


def contrast(a, b):
    d = [acc(a, s) - acc(b, s) for s in SEEDS]
    p = [100 * (par(a, s) / par(b, s) - 1) for s in SEEDS]
    m, sd = msd(d)
    t = [tl50(a, s) - tl50(b, s) for s in SEEDS]
    lab = "selection changes capacity" if any(abs(x) > 15 for x in p) else "-"
    print(f"{a:10s} - {b:10s}: acc {'/'.join(f'{x:+.2f}' for x in d)} (mean {m:+.2f} sd {sd:.2f}); "
          f"params {'/'.join(f'{x:+.1f}%' for x in p)} [{lab}; >15% in seeds {[s for s in SEEDS if abs(p[s]) > 15]}]; "
          f"ep50 train loss diff {'/'.join(f'{x:+.3f}' for x in t)}; same sign {len({x > 0 for x in d}) == 1}")
    return d


print("final acc per arm:")
for arm in ("V3-train", "V3-eval", "base-train", "base-eval", "V3", "base", "gf1"):
    a = [acc(arm, s) for s in SEEDS]
    m, sd = msd(a)
    print(f"  {arm:10s} {'/'.join(f'{x:.2f}' for x in a)} mean {m:.2f} sd {sd:.2f}; params {[par(arm, s) for s in SEEDS]};"
          f" ep50 train loss {[round(tl50(arm, s), 4) for s in SEEDS]}")

print()
contrast("V3-train", "V3")
contrast("V3-eval", "V3")
contrast("V3-train", "gf1")
contrast("V3-train", "base")
contrast("V3-train", "base-train")
contrast("V3-eval", "base-eval")
contrast("base-train", "base")
contrast("base-eval", "base")
contrast("gf1", "base")
contrast("V3", "base")

print("\nrecovered fraction (X - V3) / (base - V3):")
for arm in ("V3-train", "V3-eval", "gf1"):
    print(f"  {arm}: {'/'.join(f'{(acc(arm, s) - acc('V3', s)) / (acc('base', s) - acc('V3', s)):.3f}' for s in SEEDS)}")

print("\nparameter ratio after event 0 (epoch-2 parameters_after_growth) vs V3 partner:")
for arm in ("V3-train", "V3-eval"):
    r = [load(arm, s)["epochs"][1]["parameters_after_growth"] / load("V3", s)["epochs"][1]["parameters_after_growth"] for s in SEEDS]
    print(f"  {arm}: {['%.3f' % x for x in r]}")
print("parameter ratio at the epoch-2 record ('parameters', before growth):",
      [load("V3-train", s)["epochs"][1]["parameters"] / load("V3", s)["epochs"][1]["parameters"] for s in SEEDS])
print("parameter ratio epoch-3 record:",
      ['%.3f' % (load("V3-train", s)["epochs"][2]["parameters"] / load("V3", s)["epochs"][2]["parameters"]) for s in SEEDS])
