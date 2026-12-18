"""Quartiles under both conventions (exclusive = statistics.quantiles default; inclusive = numpy linear)."""
import json, statistics as st
from pathlib import Path
EV = Path("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar")
def d(ls, m, held=False):
    if m == "train":
        b = ls["held_out_loss_before_train"] if held else ls["loss_before_train"]
        a = ls["held_out_loss_best_train_installed"] if held else ls["loss_best_train_installed"]
    else:
        b = ls["held_out_loss_before_eval"] if held else ls["loss_before_eval"]
        a = ls["held_out_loss_best_eval"] if held else ls["loss_best_eval"]
    return [b - x for x in a]
for m in ("train", "eval"):
    ratio = []; rel = {"V3": [], "baseline": []}
    for v in ("V3", "baseline"):
        for s in range(3):
            for g in json.load(open(EV/f"round4/B6/runs/resnet18_adam_{v}_eval_seed{s}_lsall_seldrop-{m}.json"))["growth"]:
                ls = g["line_search_all"]; c = g["layer_index"]; t = g["free_choice_index"]
                di = d(ls, m); dh = d(ls, m, True)
                ratio.append(dh[c] / di[c])
                if c != t: rel[v].append((di[c] - di[t]) / di[c])
    for meth in ("exclusive", "inclusive"):
        qr = st.quantiles(ratio, n=4, method=meth)
        print(m, meth, "h/d IQR %.3f-%.3f" % (qr[0], qr[2]), "| V3 share q %.3f-%.3f" % tuple(st.quantiles(rel["V3"], n=4, method=meth)[::2]),
              "| baseline share q %.3f-%.3f" % tuple(st.quantiles(rel["baseline"], n=4, method=meth)[::2]))
