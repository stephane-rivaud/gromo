"""Print selected per-epoch differences for C20/C21."""
from vcommon import SEEDS, load
def ser(a, b, s, key):
    ea, eb = load(a, s)["epochs"], load(b, s)["epochs"]
    f = 100.0 if key == "test_accuracy" else 1.0
    return [f * (ea[e][key] - eb[e][key]) for e in range(50)]
for s in SEEDS:
    d = ser("V3-train", "base", s, "train_loss")
    print(f"V3-train - base train loss s{s}: " + " ".join(f"{e+1}:{d[e]:+.3f}" for e in range(6, 14)))
for s in SEEDS:
    d = ser("base-train", "base", s, "test_accuracy")
    print(f"base-train - base test acc s{s}: " + " ".join(f"{e+1}:{d[e]:+.2f}" for e in range(9, 26)))
    m = [sum(d[e:e+5])/5 for e in range(0, 46)]
    print(f"   5-epoch running mean from ep 10..26: " + " ".join(f"{e+1}:{m[e]:+.2f}" for e in range(9, 26)))
