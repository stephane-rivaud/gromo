"""Mean parameter cost per added channel of score picks vs by-drop picks (same events)."""
import json, statistics
COST = {0: 1154, 4: 1154, 1: 1730, 5: 2306, 2: 3458, 6: 4610, 3: 6914, 7: 9218}  # layer 1 inferred: (64+128)*9+2
rows = json.load(open("/private/tmp/claude-1188235592/s/874500987710/scratchpad/bn-cifar/r4/b6review/design/drops.json"))
for label, sel in (("stageB adam", [r for r in rows["stageB"] if "_adam_" in r["run"]]),
                   ("stageB all", rows["stageB"]), ("stageA all", rows["stageA"])):
    for key, name in (("free", "score"), ("ce", "drop-eval"), ("ct", "drop-train")):
        mean = statistics.mean(COST[r[key]] for r in sel if r[key] is not None)
        print(f"{label:12s} {name:10s} mean params/channel {mean:6.0f}")
d = json.load(open("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/followup/results/resnet18_adam_baseline_eval_seed0.json"))
print("initial parameters", d["initial_parameters"], "final", d["final_parameters"], "grown", d["final_parameters"] - d["initial_parameters"])
