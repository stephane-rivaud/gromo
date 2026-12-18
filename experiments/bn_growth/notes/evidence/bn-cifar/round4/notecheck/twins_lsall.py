"""Check whether line_search_all is bit-identical in twin pairs (seconds excluded)."""
import json, sys
from pathlib import Path
R4 = Path("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/round4")
sys.path.insert(0, str(R4))
import twins
dirs = [R4/"stageA", R4/"stageB"]
def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k not in ("seconds",)}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x
n_r4 = n_same = 0
for label, p, t, le, lee in twins.pairs():
    pp = twins.find(dirs, p); tp = twins.find(dirs + [twins.ROUND2, twins.ROUND3], t)
    a = json.loads(pp.read_text()); b = json.loads(tp.read_text())
    ga = [g for g in a["growth"] if g["epoch"] <= lee]; gb = [g for g in b["growth"] if g["epoch"] <= lee]
    has_b = all("line_search_all" in g for g in gb)
    if not has_b:
        print("NO-LSALL twin:", label, t); continue
    n_r4 += 1
    same = all(strip(x["line_search_all"]) == strip(y["line_search_all"]) for x, y in zip(ga, gb)) and len(ga) == len(gb)
    n_same += same
    print("SAME" if same else "DIFF", label, p, len(ga))
print(n_r4, n_same)
