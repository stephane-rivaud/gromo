"""Twin decisions where the eval- and train-drop differences disagree in sign; binomial odds for the <=3 rule."""
import runpy, io, contextlib, math
buffer = io.StringIO()
with contextlib.redirect_stdout(buffer):
    namespace = runpy.run_path("twins_mode.py")
rows = namespace["rows"]
split = [r for r in rows if r[5] * r[6] < 0]
print(f"pairs where eval and train drop differences disagree in sign: {len(split)} of {len(rows)}")
for label, j in (("next-epoch train loss", 8), ("next-epoch test loss", 9), ("next-epoch test acc", 10), ("final acc", 11)):
    e = sum(1 for r in split if r[5] * r[j] > 0); t = sum(1 for r in split if r[6] * r[j] > 0)
    print(f"  {label:22s}: eval drop right {e}, train drop right {t}")
adam = [r for r in rows if "_sgd_" not in r[0]]
for label, j in (("next-epoch test acc", 10), ("next-epoch train loss", 8)):
    e = sum(1 for r in adam if r[5] * r[j] > 0); t = sum(1 for r in adam if r[6] * r[j] > 0)
    print(f"Adam only ({len(adam)}), {label}: eval {e}, train {t}")
def tail(k, n):  # P(X >= k), X ~ Bin(n, 1/2)
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n
print(f"P(>=19 of 24 | coin) = {tail(19, 24):.4f}; P(>=18 of 24) = {tail(18, 24):.4f}")
def at_most(k, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))
for label, p in (("uniform over 8 layers", 0.25), ("stage-B Adam eval-best", 39 / 120), ("stage-B Adam train-best", 14 / 120)):
    one = at_most(3, 20, p)
    print(f"stage-0 rate {p:.3f} ({label}): P(<=3 of 20) = {one:.3f}; all 3 seeds = {one**3:.4f}")
