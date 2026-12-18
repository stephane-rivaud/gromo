"""Drop-selection statistics from round-4 line_search_all records (read-only)."""
import json, glob, os, statistics, collections
BASE = "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/round4"
STAGE = {0: 0, 4: 0, 1: 1, 5: 1, 2: 2, 6: 2, 3: 3, 7: 3}

def drops(ls, mode):
    before = ls[f"loss_before_{mode}"]
    if mode == "eval":
        after = ls["loss_best_eval"]
    else:
        after = ls["loss_best_train_installed"]
    return [None if a is None else before - a for a in after]

def by_drop_choice(ls, mode):
    d = drops(ls, mode)
    eligible = [i for i, s in enumerate(ls["best_amplitude"]) if s > 0 and d[i] is not None]
    if not eligible:
        return None
    return max(eligible, key=lambda i: d[i])

def runs(stage):
    for path in sorted(glob.glob(os.path.join(BASE, stage, "*.json"))):
        yield os.path.basename(path)[:-5], json.load(open(path))

out = collections.defaultdict(list)
for stage in ("stageA", "stageB"):
    for name, d in runs(stage):
        for k, e in enumerate(d["growth"]):
            ls = e.get("line_search_all")
            if ls is None:
                continue
            ce = by_drop_choice(ls, "eval")
            ct = by_drop_choice(ls, "train")
            de = drops(ls, "eval"); dt = drops(ls, "train")
            out[stage].append(dict(run=name, event=k, layer=e["layer_index"], free=e["free_choice_index"],
                                   ce=ce, ct=ct, de=de, dt=dt, amp=ls["best_amplitude"],
                                   ie=ls["chosen_installed_minus_search_eval"],
                                   it=ls["chosen_installed_minus_search_train"],
                                   variant=ls["variant"], ls=ls, e=e))

for stage, rows in out.items():
    n = len(rows)
    same = sum(1 for r in rows if r["ce"] == r["ct"])
    s0e = sum(1 for r in rows if r["ce"] is not None and STAGE[r["ce"]] == 0)
    s0t = sum(1 for r in rows if r["ct"] is not None and STAGE[r["ct"]] == 0)
    agree_e = sum(1 for r in rows if r["ce"] == r["free"])
    agree_t = sum(1 for r in rows if r["ct"] == r["free"])
    print(f"{stage}: events {n}; drop-eval == drop-train choice {same} ({same/n:.0%}); "
          f"stage0 best eval {s0e} ({s0e/n:.0%}), train {s0t} ({s0t/n:.0%}); "
          f"score==eval-best {agree_e}, score==train-best {agree_t}")
    ie = [abs(r["ie"]) for r in rows if r["ie"] is not None and "prot" not in r["run"]]
    it = [abs(r["it"]) for r in rows if r["it"] is not None and "prot" not in r["run"]]
    print(f"   max |installed - search| eval {max(ie):.2e}, train {max(it):.2e} (n {len(ie)}, {len(it)}); zeros train {sum(1 for x in it if x == 0)}")

# Per stage-B run
print("\nStage B per run: stage-0 by-drop picks, train drops negative")
for name in sorted(set(r["run"] for r in out["stageB"])):
    rows = [r for r in out["stageB"] if r["run"] == name]
    s0e = sum(1 for r in rows if STAGE[r["ce"]] == 0)
    s0t = sum(1 for r in rows if STAGE[r["ct"]] == 0)
    neg_best_t = sum(1 for r in rows if r["dt"][r["ct"]] < 0)
    neg_any_t = sum(sum(1 for x in r["dt"] if x is not None and x < 0) for r in rows)
    same = sum(1 for r in rows if r["ce"] == r["ct"])
    print(f"  {name:55s} n {len(rows)} stage0 eval-best {s0e:2d} train-best {s0t:2d} | eval==train {same:2d} | train-best drop<0 at {neg_best_t} events; negative train drops {neg_any_t}/{8*len(rows)}")
json.dump({k: [{kk: vv for kk, vv in r.items() if kk not in ("ls", "e")} for r in v] for k, v in out.items()},
          open("/private/tmp/claude-1188235592/s/874500987710/scratchpad/bn-cifar/r4/b6review/design/drops.json", "w"))
