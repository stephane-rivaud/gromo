"""Near-ties among candidate drops, and in-sample vs test-set drop of the grown layer."""
import json, glob, os, statistics
EV = "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar"
def q(values, p):
    values = sorted(values); k = (len(values) - 1) * p; f = int(k); c = min(f + 1, len(values) - 1)
    return values[f] + (values[c] - values[f]) * (k - f)
for stage in ("stageA", "stageB"):
    gaps = {"eval": [], "train": []}; abs_gaps = {"eval": [], "train": []}
    ins, test = [], []
    for path in sorted(glob.glob(f"{EV}/round4/{stage}/*.json")):
        d = json.load(open(path))
        for e in d["growth"]:
            ls = e.get("line_search_all")
            if not ls: continue
            for mode, key in (("eval", "loss_best_eval"), ("train", "loss_best_train_installed")):
                dr = [ls[f"loss_before_{mode}"] - x for x, s in zip(ls[key], ls["best_amplitude"]) if s > 0]
                # drop exact duplicates of the symmetric pair (layers 0 and 4 at width 0)
                dr = sorted(set(dr), reverse=True)
                if len(dr) >= 2 and dr[0] > 0:
                    gaps[mode].append((dr[0] - dr[1]) / dr[0]); abs_gaps[mode].append(dr[0] - dr[1])
            if "prot" in path or e.get("gain_floor") and e["gain_floor"].get("raised"):
                continue
            ins.append(e["loss_before_eval"] - e["loss_installed_eval"])
            test.append(e["test_loss_before"] - e["test_loss_after"])
    for mode in ("eval", "train"):
        g = gaps[mode]; a = abs_gaps[mode]
        print(f"{stage} {mode}: n {len(g)}; best-second gap / best: median {statistics.median(g):.3f}, "
              f"quartiles {q(g,.25):.3f}-{q(g,.75):.3f}, share < 5%: {sum(x < .05 for x in g)/len(g):.0%}, < 10%: {sum(x < .10 for x in g)/len(g):.0%}; "
              f"absolute gap median {statistics.median(a):.4f} nats")
    diff = [t - i for t, i in zip(test, ins)]
    print(f"{stage}: grown layer, in-sample eval drop vs test-set drop (n {len(ins)}): median in-sample {statistics.median(ins):.4f}, "
          f"median test {statistics.median(test):.4f}, median |test - in| {statistics.median([abs(x) for x in diff]):.4f}, "
          f"corr {statistics.correlation(ins, test):.2f}")
