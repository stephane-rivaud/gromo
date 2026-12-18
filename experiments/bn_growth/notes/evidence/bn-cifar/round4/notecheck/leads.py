"""Score lead and realised leads at events 1-3 for each stage-A arm; event-0 too."""
import glob, json, os
from collections import defaultdict
R4 = "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/round4"
S0 = (0, 4); OT = (1, 2, 3, 5, 6, 7)
def lead(v):
    n = max(v[i] for i in S0); d = max(v[i] for i in OT); return n / d if d > 0 else float("nan")
out = defaultdict(list)
for f in sorted(glob.glob(f"{R4}/stageA/*_stop8.json")) + sorted(glob.glob(f"{R4}/stageB/*.json")):
    name = os.path.basename(f)[:-5]; d = json.load(open(f))
    arm = name.replace("_seed0", "_s").replace("_seed1", "_s").replace("_seed2", "_s")
    for k, g in enumerate(d["growth"][:4]):
        s = g["line_search_all"]
        F = g["first_order_improvements"]
        de = [s["loss_before_eval"] - x for x in s["loss_best_eval"]]
        dt = [s["loss_before_train"] - x for x in s["loss_best_train_installed"]]
        out[(arm, k)].append((lead(F), lead(de), lead(dt)))
for (arm, k), v in sorted(out.items()):
    if k == 0: continue
    print(f"{arm[:55]:55s} e{k} score " + "/".join(f"{x[0]:.2f}" for x in v) + " | eval " + "/".join(f"{x[1]:.2f}" for x in v) + " | train " + "/".join(f"{x[2]:.2f}" for x in v))
