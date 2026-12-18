"""Q4: train-loss and test-accuracy trajectories of the B6 runs against their partners.

For each pair (drop run, comparator), same seed: per-epoch differences (drop - comparator) of the
end-of-epoch train loss (nats) and test accuracy (pt). Prints the first epoch where they differ,
values at selected epochs, the extreme differences and their epochs, the last epoch where the test
accuracy difference changes sign, and the mean over epochs 41-50.

Run: python3 m3_traj.py > m3_traj.txt
"""
from __future__ import annotations

import numpy as np

from common import SEEDS, load, table

PAIRS = [("V3-train", "V3"), ("V3-eval", "V3"), ("base-train", "base"), ("base-eval", "base"),
         ("V3-train", "gf1"), ("V3-train", "base"), ("V3-eval", "base"), ("V3-train", "base-train"),
         ("V3-eval", "base-eval")]
EPOCHS = (2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 30, 36, 40, 42, 46, 50)


def series(arm: str, seed: int, key: str) -> np.ndarray:
    """Per-epoch values of an epoch-record key."""
    return np.array([e[key] for e in load(arm, seed)["epochs"]], dtype=float)


def first_diff(a: str, b: str, seed: int) -> int | None:
    """First epoch (1-based) whose record differs in train loss, test loss or test accuracy."""
    ra, rb = load(a, seed)["epochs"], load(b, seed)["epochs"]
    for i, (x, y) in enumerate(zip(ra, rb)):
        if any(x[k] != y[k] for k in ("train_loss", "test_loss", "test_accuracy", "train_accuracy")):
            return i + 1
    return None


def last_sign_change(d: np.ndarray) -> int | None:
    """Last epoch (1-based) from which the sign of d stays the same through epoch 50."""
    signs = np.sign(d)
    final = signs[-1]
    for i in range(len(d) - 1, -1, -1):
        if signs[i] != final:
            return i + 2
    return 1


for key, scale, label in (("train_loss", 1.0, "train loss (nats)"), ("test_accuracy", 100.0, "test accuracy (pt)")):
    print("=" * 100)
    print(f"{label}: drop run - comparator, per seed")
    print("=" * 100)
    for a, b in PAIRS:
        rows = []
        for s in SEEDS:
            d = scale * (series(a, s, key) - series(b, s, key))
            imax, imin = int(np.argmax(d)), int(np.argmin(d))
            rows.append([s, first_diff(a, b, s)] + [f"{d[e - 1]:+.3f}" for e in EPOCHS] +
                        [f"{d[imax]:+.3f}@{imax + 1}", f"{d[imin]:+.3f}@{imin + 1}", last_sign_change(d),
                         f"{d[40:].mean():+.3f}"])
        print(f"\n  {a} - {b}")
        print(table(["seed", "first differing epoch"] + [f"ep{e}" for e in EPOCHS] +
                    ["max@ep", "min@ep", "sign stable from ep", "mean ep41-50"], rows))

print("\n" + "=" * 100)
print("Absolute values at selected epochs (train loss / test acc %)")
print("=" * 100)
for arm in ("V3-train", "V3-eval", "base-train", "base-eval", "V3", "base", "gf1"):
    rows = []
    for s in SEEDS:
        tl = series(arm, s, "train_loss")
        ta = 100 * series(arm, s, "test_accuracy")
        rows.append([s] + [f"{tl[e - 1]:.3f} / {ta[e - 1]:.2f}" for e in (2, 4, 8, 12, 20, 30, 40, 50)])
    print(f"\n  {arm}")
    print(table(["seed"] + [f"ep{e}" for e in (2, 4, 8, 12, 20, 30, 40, 50)], rows))

print("\n" + "=" * 100)
print("Parameters at selected epochs (after that epoch's growth where it grows), drop run / partner ratio")
print("=" * 100)
for a, b in PAIRS[:4]:
    rows = []
    for s in SEEDS:
        pa = [e.get("parameters_after_growth") or e["parameters"] for e in load(a, s)["epochs"]]
        pb = [e.get("parameters_after_growth") or e["parameters"] for e in load(b, s)["epochs"]]
        rows.append([s] + [f"{pa[e - 1] / pb[e - 1]:.2f}" for e in (2, 4, 8, 12, 20, 30, 40, 50)])
    print(f"\n  {a} / {b}")
    print(table(["seed"] + [f"ep{e}" for e in (2, 4, 8, 12, 20, 30, 40, 50)], rows))
