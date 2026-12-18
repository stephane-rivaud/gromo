"""Independent recomputation (no shared code with heldout.py) of items (1), (2), (4) per run.

    python3 verify.py > verify.txt
"""
import json

D = ("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/"
     "evidence/bn-cifar/round4/B6/runs/resnet18_adam_{v}_eval_seed{s}_lsall_seldrop-{m}.json")

for m in ("train", "eval"):
    tot_top1 = 0
    for v in ("V3", "baseline"):
        for s in (0, 1, 2):
            G = json.load(open(D.format(v=v, s=s, m=m)))["growth"]
            adv, top1, coin = [], 0, 0
            for g in G:
                L = g["line_search_all"]
                key = "held_out_loss_best_train_installed" if m == "train" else "held_out_loss_best_eval"
                h = [L["held_out_loss_before_" + m] - x for x in L[key]]
                c, t = g["layer_index"], g["free_choice_index"]
                adv.append(h[c] - h[t])
                hb = h.index(max(h))  # list.index gives the lowest index on ties
                top1 += c == hb
                coin += c == t
            tot_top1 += top1
            print(f"{m} {v} s{s}: mean held-out adv {sum(adv)/len(adv):+.5f}, top1 {top1}/20, TINY==chosen {coin}/20")
    print(f"{m} pooled top1 {tot_top1}/120")
