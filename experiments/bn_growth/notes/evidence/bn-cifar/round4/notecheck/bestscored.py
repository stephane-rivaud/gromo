"""Count the best-scored layer per full run (stage B)."""
import glob, json, os
from collections import Counter
R4 = "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/round4"
L = ["S0B0", "S1B0", "S2B0", "S3B0", "S0B1", "S1B1", "S2B1", "S3B1"]
for f in sorted(glob.glob(f"{R4}/stageB/*.json")):
    d = json.load(open(f)); c = Counter()
    for g in d["growth"]:
        F = g["first_order_improvements"]; m = max(F)
        c["/".join(L[i] for i, x in enumerate(F) if x == m)] += 1
    print(os.path.basename(f)[:-5], dict(c.most_common()))
