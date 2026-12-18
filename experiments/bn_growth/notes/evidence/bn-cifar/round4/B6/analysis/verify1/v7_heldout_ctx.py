"""heldout-C8: event-0 equality between V3-eval and base-eval, exact 0/4 ties, event-0 held-out advantage."""
from __future__ import annotations

from vcommon import B6ARMS, NAMES, S0, SEEDS, drop, load

print("== event 0, V3-eval vs base-eval: eval-mode quantities ==")
for s in SEEDS:
    gv, gb = load("V3-eval", s)["growth"][0], load("base-eval", s)["growth"][0]
    lv, lb = gv["line_search_all"], gb["line_search_all"]
    keys = ["loss_before_eval", "held_out_loss_before_eval", "best_amplitude", "loss_best_eval", "held_out_loss_best_eval",
            "loss_before_train", "held_out_loss_before_train"]
    out = []
    for k in keys:
        a, b = lv[k], lb[k]
        if isinstance(a, list):
            dev = max(abs(x - y) for x, y in zip(a, b))
        else:
            dev = abs(a - b)
        out.append(f"{k} {dev:.2e}")
    sc = max(abs(x - y) for x, y in zip(gv["first_order_improvements"], gb["first_order_improvements"]))
    curves = max(abs(x - y) for cv, cb in zip(lv["curves"], lb["curves"]) for x, y in zip(cv, cb) if abs(x) < 1e3)
    print(f" s{s}: chosen {NAMES[gv['layer_index']]}/{NAMES[gb['layer_index']]}, TINY {NAMES[gv['free_choice_index']]}/{NAMES[gb['free_choice_index']]};"
          f" score max|diff| {sc:.2e}; " + "; ".join(out) + f"; curves(finite<1e3) {curves:.2e}")
    tr = max(abs(x - y) for x, y in zip(lv["loss_best_train_installed"], lb["loss_best_train_installed"]))
    print(f"      (train-mode installed loss max|diff| {tr:.2e}, for contrast)")

print("\n== exact 0/4 tie while both stage-0 blocks are empty (all B6 runs, all events) ==")
n = tie_e = tie_t = tie_he = tie_ht = tie_sc = tie_amp = 0
n_nonempty = tie_nonempty = 0
for a in B6ARMS:
    for s in SEEDS:
        r = load(a, s)
        grown0 = grown4 = False
        for g in r["growth"]:
            de, dt = drop(g, "eval"), drop(g, "train")
            he, ht = drop(g, "eval", True), drop(g, "train", True)
            sc = g["first_order_improvements"]
            amp = g["line_search_all"]["best_amplitude"]
            if not grown0 and not grown4:
                n += 1
                tie_e += de[0] == de[4]; tie_t += dt[0] == dt[4]; tie_he += he[0] == he[4]; tie_ht += ht[0] == ht[4]
                tie_sc += sc[0] == sc[4]; tie_amp += amp[0] == amp[4]
            else:
                n_nonempty += 1
                tie_nonempty += de[0] == de[4]
            grown0 |= g["layer_index"] == 0
            grown4 |= g["layer_index"] == 4
print(f"  events with stage 0 empty: {n}; exact ties eval {tie_e} train {tie_t} held-out eval {tie_he} held-out train {tie_ht}"
      f" score {tie_sc} best amp {tie_amp}; events with stage 0 non-empty: {n_nonempty}, eval tie {tie_nonempty}")

print("\n== event-0 held-out advantage (held-out drop chosen - TINY), own mode, B6 runs ==")
for a in B6ARMS:
    mode = a.split("-")[1]
    for s in SEEDS:
        g = load(a, s)["growth"][0]
        h = drop(g, mode, True)
        c, t = g["layer_index"], g["free_choice_index"]
        print(f"  {a:10s} s{s}: chosen {NAMES[c]} TINY {NAMES[t]} advantage {h[c] - h[t]:+.5f}")
