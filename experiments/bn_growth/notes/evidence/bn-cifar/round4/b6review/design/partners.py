"""Partner-run statistics for the B6 design review (read-only)."""
import json, statistics, glob, os
R = "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/followup/results"
R3 = "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/round3/results"
STAGE = {0: 0, 4: 0, 1: 1, 5: 1, 2: 2, 6: 2, 3: 3, 7: 3}

def load(path):
    return json.load(open(path))

def summary(path):
    d = load(path)
    g = d["growth"]
    acc = d["final_test"]["accuracy"] * 100
    params = d["final_parameters"]
    rejected = sum(1 for e in g if e["rejected"])
    stage0 = sum(1 for e in g if not e["rejected"] and STAGE[e["layer_index"]] == 0)
    stage0_all = sum(1 for e in g if STAGE[e["layer_index"]] == 0)
    stages = [0, 0, 0, 0]
    for e in g:
        if not e["rejected"]:
            stages[STAGE[e["layer_index"]]] += e["added_neurons"]
    seq = "".join(str(e["layer_index"]) + ("r" if e["rejected"] else "") + "," for e in g)
    return acc, params, rejected, stage0, stage0_all, stages, seq, len(g)

def sd(values):
    return statistics.stdev(values) if len(values) > 1 else float("nan")

for name in ["resnet18_adam_baseline_eval", "resnet18_adam_V3_eval",
             "resnet18_adam_baseline_eval_{}_replay-V3", "resnet18_adam_V3_eval_{}_replay-baseline",
             "resnet18_adam_baseline_eval_{}_zwfix", "resnet18_adam_V3_eval_{}_zwfix"]:
    rows = []
    for seed in (0, 1, 2):
        stem = name.format(f"seed{seed}") if "{}" in name else f"{name}_seed{seed}"
        path = os.path.join(R, stem + ".json")
        rows.append(summary(path))
        acc, params, rej, s0, s0all, stages, seq, n = rows[-1]
        print(f"{stem:48s} acc {acc:6.2f} params {params:9d} rejected {rej} stage0-grown {s0} (incl rejected {s0all}) channels/stage {stages} events {n}")
        print("   seq", seq)
    accs = [r[0] for r in rows]
    print(f"   mean {statistics.mean(accs):.2f} sd {sd(accs):.2f} range {max(accs)-min(accs):.2f}")
