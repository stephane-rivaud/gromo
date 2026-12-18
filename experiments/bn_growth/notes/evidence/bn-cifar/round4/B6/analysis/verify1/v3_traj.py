"""C19-C21: per-epoch test-accuracy and train-loss differences between arms."""
from __future__ import annotations

from vcommon import SEEDS, load


def series(a, b, s, key):
    ea, eb = load(a, s)["epochs"], load(b, s)["epochs"]
    f = 100.0 if key == "test_accuracy" else 1.0
    return [f * (ea[e][key] - eb[e][key]) for e in range(50)]


def describe(a, b, key, sign_peak=+1):
    print(f"\n--- {a} - {b}: {key} ---")
    for s in SEEDS:
        d = series(a, b, s, key)
        ep = list(range(1, 51))
        peak_i = max(range(50), key=lambda i: sign_peak * d[i])
        trough_i = min(range(50), key=lambda i: sign_peak * d[i])
        first_nonzero = next((e for e, x in zip(ep, d) if x != 0), None)
        neg_after4 = [e for e, x in zip(ep, d) if e > 4 and x < 0]
        pos = [e for e, x in zip(ep, d) if x > 0]
        neg = [e for e, x in zip(ep, d) if x < 0]
        # last sign change: epoch from which the sign stays
        stays_pos_from = next((e for e in ep if all(x > 0 for x in d[e - 1:])), None)
        stays_neg_from = next((e for e in ep if all(x < 0 for x in d[e - 1:])), None)
        print(f" s{s}: first nonzero ep {first_nonzero}; ep3 {d[2]:+.3f} ep4 {d[3]:+.3f} ep5 {d[4]:+.3f}; "
              f"peak {d[peak_i]:+.3f}@{peak_i + 1}; trough {d[trough_i]:+.3f}@{trough_i + 1}; ep16 {d[15]:+.3f}; ep50 {d[49]:+.3f}")
        print(f"      epochs >0: {pos}")
        print(f"      epochs <0: {neg}")
        print(f"      stays >0 from {stays_pos_from}; stays <0 from {stays_neg_from}")


describe("V3-train", "V3", "test_accuracy")
describe("V3-train", "V3", "train_loss", -1)
describe("V3-eval", "V3", "test_accuracy")
describe("V3-eval", "V3", "train_loss", -1)
describe("V3-train", "base", "test_accuracy")
describe("V3-train", "base", "train_loss")
describe("V3-train", "base-train", "train_loss")
describe("V3-train", "base-train", "test_accuracy")
describe("base-train", "base", "test_accuracy")
describe("base-train", "base", "train_loss", -1)
describe("base-eval", "base", "test_accuracy")
describe("base-eval", "base", "train_loss")
