"""Check the Q2-regrowths decomposition: install gain = s* x (gain/s*), S2B0 regrowths, lr 0.005 vs lr 0.05."""
import math
import statistics
from vcommon import NAMES, SEEDS, b4, kinds, sgd05


def rows(fn, layer):
    """(s*, install gain) for regrowths of one layer."""
    out = []
    for s in SEEDS:
        r = fn(s)
        for g, kind in zip(r["growth"], kinds(r)):
            if kind == "regrowth" and NAMES[g["layer_index"]] == layer:
                out.append((g["amplitude"], g["channels_installed"]["gain_new"]))
    return out


def gm(values):
    """Geometric mean."""
    return math.exp(statistics.mean(math.log(v) for v in values))


a = rows(lambda s: b4("V3", s), "S2B0")
b = rows(lambda s: sgd05("V3", s), "S2B0")
c = rows(lambda s: sgd05("V3", s), "S3B0")
for lab, r in (("lr0.005 S2B0", a), ("lr0.05 S2B0", b), ("lr0.05 S3B0", c)):
    amp = [x[0] for x in r]; gain = [x[1] for x in r]; per = [x[1] / x[0] for x in r]
    print(f"{lab}: n {len(r)} median gain {statistics.median(gain):.4g} median s* {statistics.median(amp)} median gain/s* {statistics.median(per):.4g}"
          f" | median gain / median s* {statistics.median(gain) / statistics.median(amp):.4g} | GM gain {gm(gain):.4g} GM s* {gm(amp):.4g} GM gain/s* {gm(per):.4g}")
print("ratio lr0.05/lr0.005 S2B0: median gain %.2f; median s* %.2f; median gain/s* %.2f; GM gain %.2f; GM s* %.2f; GM gain/s* %.2f" % (
    statistics.median([x[1] for x in b]) / statistics.median([x[1] for x in a]),
    statistics.median([x[0] for x in b]) / statistics.median([x[0] for x in a]),
    statistics.median([x[1] / x[0] for x in b]) / statistics.median([x[1] / x[0] for x in a]),
    gm([x[1] for x in b]) / gm([x[1] for x in a]), gm([x[0] for x in b]) / gm([x[0] for x in a]),
    gm([x[1] / x[0] for x in b]) / gm([x[1] / x[0] for x in a])))
# within lr0.005, gain/s* by s*
for amp in sorted(set(x[0] for x in a)):
    sub = [x[1] / x[0] for x in a if x[0] == amp]
    print(f"  lr0.005 s*={amp}: n {len(sub)} median gain/s* {statistics.median(sub):.4f}")
for amp in sorted(set(x[0] for x in b)):
    sub = [x[1] / x[0] for x in b if x[0] == amp]
    print(f"  lr0.05 S2B0 s*={amp}: n {len(sub)} median gain/s* {statistics.median(sub):.4f}")
