"""Event-0 search of the Adam baseline and V3 probes; V1 correction of the baseline's train loss."""
import json, glob, os
BASE = "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/round4/stageA"
STAGE = {0: 0, 4: 0, 1: 1, 5: 1, 2: 2, 6: 2, 3: 3, 7: 3}
def fmt(v): return "[" + " ".join("   None" if x is None else f"{x:+.4f}" for x in v) + "]"
maxdiff = []
for path in sorted(glob.glob(os.path.join(BASE, "*.json"))):
    d = json.load(open(path)); name = os.path.basename(path)[:-5]
    for k, e in enumerate(d["growth"]):
        ls = e.get("line_search_all")
        if not ls: continue
        if ls["variant"] == "baseline":
            diff = [a - b for a, b in zip(ls["loss_best_train"], ls["loss_best_train_installed"])]
            maxdiff.append((max(abs(x) for x in diff), name, k, ls["chosen_installed_minus_search_train"], ls["chosen_installed_minus_search_eval"]))
    if ("adam_baseline_eval_seed" in name and "lr" not in name) or ("adam_V3_eval_seed" in name and name.endswith("_forced_lsall_stop8") and "gf" not in name and "keep" not in name):
        e = d["growth"][0]; ls = e["line_search_all"]
        de = [ls["loss_before_eval"] - x for x in ls["loss_best_eval"]]
        dt = [ls["loss_before_train"] - x for x in ls["loss_best_train_installed"]]
        sc = e["first_order_improvements"]
        print(name)
        print("  score  ", fmt([s / max(sc) for s in sc]))
        print("  dEval  ", fmt(de), "argmax", max(range(8), key=de.__getitem__))
        print("  dTrain ", fmt(dt), "argmax", max(range(8), key=dt.__getitem__))
        print("  amp    ", ls["best_amplitude"], "free", e["free_choice_index"], "grown", e["layer_index"])
maxdiff.sort(reverse=True)
print("baseline |loss_best_train - installed(V1)| max per event, top 6:")
for row in maxdiff[:6]: print("  ", row)
print("baseline chosen_installed_minus_search_train:", sorted(set(r[3] for r in maxdiff)))
print("baseline chosen_installed_minus_search_eval:", sorted(set(r[4] for r in maxdiff)))
