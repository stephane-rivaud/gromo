"""Parameter cost per added channel, by layer, and stage mix of by-drop picks."""
import json, glob, os, collections
EV = "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar"
STAGE = {0: 0, 4: 0, 1: 1, 5: 1, 2: 2, 6: 2, 3: 3, 7: 3}
cost = collections.defaultdict(set)
paths = glob.glob(f"{EV}/followup/results/*.json") + glob.glob(f"{EV}/round3/results/*.json") + glob.glob(f"{EV}/round4/stage*/*.json")
for path in paths:
    d = json.load(open(path))
    previous = None
    for i, ep in enumerate(d["epochs"]):
        if "parameters_after_growth" in ep and ep["parameters_after_growth"] != ep["parameters"]:
            pass
    for e in d["growth"]:
        if e["rejected"] or not e["added_neurons"]:
            continue
        epoch = e["epoch"]
        before = d["epochs"][epoch - 1]["parameters"]
        cost[e["layer_index"]].add(round((e["parameters"] - before) / e["added_neurons"], 1))
for layer in range(8):
    print(f"layer {layer} (stage {STAGE[layer]}): params per added channel {sorted(cost[layer])}")

rows = json.load(open("/private/tmp/claude-1188235592/s/874500987710/scratchpad/bn-cifar/r4/b6review/design/drops.json"))
for stage in ("stageA", "stageB"):
    for key in ("free", "ce", "ct"):
        c = collections.Counter(STAGE[r[key]] for r in rows[stage] if r[key] is not None)
        print(stage, key, "picks by stage", dict(sorted(c.items())))
# Stage B Adam only
adam = [r for r in rows["stageB"] if "_adam_" in r["run"]]
for key in ("free", "ce", "ct"):
    c = collections.Counter(STAGE[r[key]] for r in adam)
    print("stageB adam", key, dict(sorted(c.items())), "of", len(adam))
