"""By-drop pick sequences in stage-B Adam runs; realised leads at A1 Adam V3 events 1-3; partner GPUs."""
import json, glob, os
EV = "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar"
STAGE = {0: 0, 4: 0, 1: 1, 5: 1, 2: 2, 6: 2, 3: 3, 7: 3}
rows = json.load(open("/private/tmp/claude-1188235592/s/874500987710/scratchpad/bn-cifar/r4/b6review/design/drops.json"))
for name in sorted(set(r["run"] for r in rows["stageB"])):
    rr = [r for r in rows["stageB"] if r["run"] == name]
    print(f"{name:52s} grown  {''.join(str(r['layer']) for r in rr)}")
    print(f"{'':52s} eval   {''.join(str(r['ce']) for r in rr)}  stage0 at events 4-19: {sum(1 for r in rr[4:] if STAGE[r['ce']]==0)}")
    print(f"{'':52s} train  {''.join(str(r['ct']) for r in rr)}  stage0 at events 4-19: {sum(1 for r in rr[4:] if STAGE[r['ct']]==0)}")
print()
for s in (0, 1, 2):
    d = json.load(open(f"{EV}/round4/stageA/resnet18_adam_V3_eval_seed{s}_forced_lsall_stop8.json"))
    for k in (1, 2, 3):
        ls = d["growth"][k]["line_search_all"]
        out = []
        for mode, key in (("eval", "loss_best_eval"), ("train", "loss_best_train_installed")):
            dr = [ls[f"loss_before_{mode}"] - x for x in ls[key]]
            s0 = max(dr[0], dr[4]); other = max(dr[i] for i in (1, 2, 3, 5, 6, 7))
            out.append(f"{mode} lead {s0/other:.2f}")
        print(f"A1 Adam V3 seed {s} event {k}: " + ", ".join(out))
print()
for path in sorted(glob.glob(f"{EV}/followup/results/resnet18_adam_*_eval_seed?.json")):
    d = json.load(open(path))
    print(os.path.basename(path), d["environment"].get("gpu"), d.get("seconds"))
for path in sorted(glob.glob(f"{EV}/round4/stageB/*adam*.json")):
    d = json.load(open(path))
    print(os.path.basename(path), d["environment"].get("gpu"), round(d.get("seconds") / 60, 1), "min")
