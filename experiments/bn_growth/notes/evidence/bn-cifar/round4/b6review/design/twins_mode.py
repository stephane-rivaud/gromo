"""At the first divergent decision of free/forced twins (bit-identical network before it),
does the eval-mode or the train-mode drop difference predict the next-epoch outcome?"""
import json, os
F = "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/followup/results"
R3 = "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/round3/results"
pairs = []
for s in (0, 1, 2):
    pairs += [
        (f"{F}/resnet18_adam_V3_eval_seed{s}.json", f"{F}/resnet18_adam_V3_eval_seed{s}_replay-baseline.json"),
        (f"{F}/resnet18_adam_baseline_eval_seed{s}.json", f"{F}/resnet18_adam_baseline_eval_seed{s}_replay-V3.json"),
        (f"{R3}/resnet18_adam_V3_eval_seed{s}_keepopt.json", f"{R3}/resnet18_adam_V3_eval_seed{s}_keepopt_replay-V3.json"),
        (f"{R3}/resnet18_adam_baseline_eval_seed{s}_keepopt.json", f"{R3}/resnet18_adam_baseline_eval_seed{s}_keepopt_replay-V3.json"),
        (f"{R3}/resnet18_adam_V3_eval_seed{s}_gf1.json", f"{R3}/resnet18_adam_V3_eval_seed{s}_gf1_replay-V3.json"),
        (f"{R3}/resnet18_adam_V3_eval_seed{s}_rgf0.2.json", f"{R3}/resnet18_adam_V3_eval_seed{s}_rgf0.2_replay-V3.json"),
        (f"{R3}/resnet18_sgd_V3_eval_seed{s}.json", f"{R3}/resnet18_sgd_V3_eval_seed{s}_replay-adam-V3.json"),
        (f"{R3 if s == 0 else F}/resnet18_sgd_baseline_eval_seed{s}.json", f"{R3}/resnet18_sgd_baseline_eval_seed{s}_replay-adam-V3.json"),
    ]
rows = []
for a, b in pairs:
    if not (os.path.exists(a) and os.path.exists(b)):
        print("missing", a if not os.path.exists(a) else b); continue
    A, B = json.load(open(a)), json.load(open(b))
    for k, (ea, eb) in enumerate(zip(A["growth"], B["growth"])):
        if ea["layer_index"] != eb["layer_index"]:
            break
    else:
        continue
    same = ea["loss_before_eval"] == eb["loss_before_eval"] and ea["loss_before_train"] == eb["loss_before_train"] and ea["first_order_improvements"] == eb["first_order_improvements"]
    if not same:
        print("not identical before", os.path.basename(b), k); continue
    epoch = ea["epoch"]  # growth after this epoch; next epoch index = epoch (0-based list)
    nxt_a, nxt_b = A["epochs"][epoch], B["epochs"][epoch]
    d_eval = (ea["loss_before_eval"] - ea["loss_installed_eval"]) - (eb["loss_before_eval"] - eb["loss_installed_eval"])
    d_train = (ea["loss_before_train"] - ea["loss_installed_train"]) - (eb["loss_before_train"] - eb["loss_installed_train"])
    d_score = ea["first_order_improvements"][ea["layer_index"]] - ea["first_order_improvements"][eb["layer_index"]]
    o_train = nxt_b["train_loss"] - nxt_a["train_loss"]      # >0: A better next epoch
    o_test = nxt_b["test_loss"] - nxt_a["test_loss"]
    o_acc = nxt_a["test_accuracy"] - nxt_b["test_accuracy"]
    o_imm = eb["test_loss_after"] - ea["test_loss_after"]   # immediate test loss after growth, eval mode
    o_fin = (A["final_test"]["accuracy"] - B["final_test"]["accuracy"]) * 100
    rows.append((os.path.basename(b)[:-5], k, ea["layer_index"], eb["layer_index"], d_score, d_eval, d_train, o_imm, o_train, o_test, o_acc, o_fin))
print(f"{'twin':52s} ev A  B  dScore   dEval    dTrain  | immTest  nextTrain nextTest nextAcc  final")
for r in rows:
    print(f"{r[0]:52s} {r[1]:2d} {r[2]}  {r[3]} {r[4]:+8.3g} {r[5]:+8.4f} {r[6]:+8.4f} | {r[7]:+8.4f} {r[8]:+8.4f} {r[9]:+8.4f} {r[10]*100:+6.2f} {r[11]:+6.2f}")
def agree(i, j):
    n = sum(1 for r in rows if r[i] != 0 and r[j] != 0)
    return sum(1 for r in rows if r[i] * r[j] > 0), n
names = {4: "score", 5: "eval drop", 6: "train drop"}
for i in (4, 5, 6):
    for j, label in ((7, "immediate test loss"), (8, "next-epoch train loss"), (9, "next-epoch test loss"), (10, "next-epoch test acc"), (11, "final acc")):
        a, n = agree(i, j)
        print(f"sign({names[i]:10s} diff) == sign({label:22s} diff): {a}/{n}")
