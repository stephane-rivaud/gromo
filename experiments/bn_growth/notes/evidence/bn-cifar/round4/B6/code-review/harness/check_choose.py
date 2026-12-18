import sys, math
sys.path.insert(0, "/private/tmp/claude-1188235592/s/874500987710/scratchpad/bn-cifar/gromo/experiments/bn_growth")
import cifar_growth as cg
nan = float("nan")
def s(before_e, before_t, eval_, train_inst, amp):
    return {"loss_before_eval": before_e, "loss_before_train": before_t, "loss_best_eval": eval_,
            "loss_best_train_installed": train_inst, "best_amplitude": amp}
# tie between 0 and 4
print(cg.choose_by_drop(s(2.0, 2.1, [1.5,1.6,1.7,1.8,1.5,1.9,1.9,1.9], [2.0]*8, [1,1,1,1,1,1,1,1]), "drop-eval"))
# negative train drops, largest (least negative) wins
print(cg.choose_by_drop(s(2.0, 2.0, [1.5]*8, [2.3,2.2,2.5,2.1,2.4,2.6,2.7,2.8], [1]*8), "drop-train"))
# ineligible best (amp 0)
print(cg.choose_by_drop(s(2.0, 2.0, [1.0,1.5,1.6,1.7,1.8,1.9,1.9,1.9], [1.0]+[1.9]*7, [0,1,1,1,1,1,1,1]), "drop-eval"))
# NaN and None
print(cg.choose_by_drop(s(2.0, 2.0, [nan,1.5,1.6,1.7,1.8,1.9,1.9,1.9], [None, nan, 1.5, 1.5, 2, 2, 2, 2], [1]*8), "drop-train"))
# all amp 0
print(cg.choose_by_drop(s(2.0, 2.0, [2.0]*8, [2.0]*8, [0.0]*8), "drop-train"))
# float equality tie after subtraction: before - a == before - b when a == b exactly
print(cg.choose_by_drop(s(2.0, 2.0, [1.25, 1.25], [1,1], [0.5, 0.5]), "drop-eval"))
