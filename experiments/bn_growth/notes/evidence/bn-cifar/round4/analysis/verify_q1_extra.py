"""Extra subsets for the Q1 verification (imports verify_q1's rows)."""
import contextlib, io, runpy, re
buffer = io.StringIO()
with contextlib.redirect_stdout(buffer):
    namespace = runpy.run_path("/private/tmp/claude-1188235592/s/874500987710/scratchpad/bn-cifar/r4/analysis/verify_q1.py")
rows, report = namespace["rows"], namespace["report"]
print("Adam-only (optimizer adam, lr 1e-3):")
report("adam lr1e-3 (no adamw)", [r for r in rows if r["optimizer"] == "adam" and r["lr"] == 0.001])
print("sub-arms:")
def sub(name):
    return re.sub(r"_seed\d", "", name).replace("resnet18_", "").replace("_forced_lsall_stop8", "").replace("_lsall_stop2", "")
for s in sorted({sub(r["name"]) for r in rows}):
    report(s, [r for r in rows if sub(r["name"]) == s])
bad = [(r["name"], r["event"]) for r in rows if r["growth"]["free_choice_index"] not in r["score_best"]]
print("free_choice not in score argmax set:", bad)
print("rule-1 events: stage-0 best layer eval/train")
c_eval = c_train = 0
for seed in range(3):
    for r in [r for r in rows if r["name"] == f"resnet18_adam_V3_eval_seed{seed}_forced_lsall_stop8" and r["event"] > 0]:
        be = [i for i in (0, 4) if r["drop_eval"][i] == r["drop_eval_num"]]
        bt = [i for i in (0, 4) if r["drop_train"][i] == r["drop_train_num"]]
        c_eval += 4 in be; c_train += 4 in bt
        print(f"  s{seed} e{r['event']}: eval L{be} train L{bt}; score L0>L4 {r['score'][0] > r['score'][4]}")
print(f"  layer 4 best stage-0 layer: eval {c_eval}/9, train {c_train}/9")
print("protected events: unprotected installed minus search (eval/train)")
for r in rows:
    p = r["growth"].get("protection")
    if p and p.get("protected_channels", 0) > 0:
        ls = r["ls"]; c = r["growth"]["layer_index"]
        print(f"  {r['name']} e{r['event']}: {p['loss_unprotected_eval'] - ls['loss_best_eval'][c]:.2e} / {p['loss_unprotected_train'] - ls['loss_best_train_installed'][c]:.2e}")
# floored events: max |inst-search|
fl = [r for r in rows if r["growth"].get("gain_floor") and r["growth"]["gain_floor"].get("raised", 0) > 0]
print(f"floored events with raised channels: {len(fl)}; max |inst-search| eval {max(abs(r['ls']['chosen_installed_minus_search_eval']) for r in fl):.2e}, train {max(abs(r['ls']['chosen_installed_minus_search_train']) for r in fl):.2e}")
from collections import Counter
amps = Counter(a for r in rows for a in r["ls"]["best_amplitude"])
print("best amplitude histogram over all layers/events:", dict(sorted(amps.items())))
zero_added = [(r["name"], r["event"], i) for r in rows for i, n in enumerate(r["ls"]["added_neurons"]) if n == 0]
print("layers with 0 added neurons:", len(zero_added))
# B6 with event 0 merged by network (score vector) in eval mode: 156 decisions
import json
unique = {}
for r in rows:
    key = json.dumps(r["score"]) if r["event"] == 0 else namespace["signature"](r, "eval")
    unique.setdefault(key, r)
sel = list(unique.values())
print(f"eval, event 0 merged by network: n={len(sel)} layer disagree {sum(not r['layer_agree_eval'] for r in sel)}, stage disagree {sum(not r['stage_agree_eval'] for r in sel)}")
