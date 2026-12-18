"""C0 and C23: prechecks, status, selection rule, partner divergence, parameter reconstruction."""
from __future__ import annotations

import json
import math

from vcommon import ALL, B6ARMS, CHK, COST, SEEDS, load, NAMES


def strip(o, drop=("seconds",)):
    """Remove keys named in drop, recursively."""
    if isinstance(o, dict):
        return {k: strip(v, drop) for k, v in o.items() if k not in drop}
    if isinstance(o, list):
        return [strip(v, drop) for v in o]
    return o


def diffs(a, b, p=""):
    """List of paths where a and b differ."""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(p + "/" + k + " (missing)")
            else:
                out += diffs(a[k], b[k], p + "/" + k)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(p + " (len)")
        for i, (x, y) in enumerate(zip(a, b)):
            out += diffs(x, y, p + f"[{i}]")
    else:
        if a != b and not (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)):
            out.append(p)
    return out


print("== Prechecks (stop2) vs seed-0 full runs ==")
for arm in B6ARMS:
    v, m = arm.split("-")
    vn = "V3" if v == "V3" else "baseline"
    pc = json.loads((CHK / f"resnet18_adam_{vn}_eval_seed0_lsall_seldrop-{m}_stop2.json").read_text())
    full = load(arm, 0)
    print(arm, "precheck epochs", len(pc["epochs"]), "growth", len(pc["growth"]), "status", pc["status"])
    d_ep = diffs(strip(pc["epochs"][:2]), strip(full["epochs"][:2]))
    d_g0 = diffs(strip(pc["growth"][0]), strip(full["growth"][0]))
    d_cfg = diffs(pc["config"], full["config"])
    d_ep_raw = diffs(pc["epochs"][:2], full["epochs"][:2])
    d_g0_raw = diffs(pc["growth"][0], full["growth"][0])
    print("   epochs1-2 diffs (no seconds):", d_ep, "| raw diffs:", d_ep_raw)
    print("   growth0 diffs (no seconds):", d_g0, "| raw diffs:", d_g0_raw)
    print("   config diffs:", d_cfg)
    print("   other top-level keys differing:", [k for k in pc if k not in ("epochs", "growth", "config") and pc.get(k) != full.get(k)])

print("\n== Status / rejected / selection rule ==")
tot_ok = 0
tot_n = 0
for arm in B6ARMS:
    for s in SEEDS:
        r = load(arm, s)
        mode = arm.split("-")[1]
        nrej = sum(bool(g["rejected"]) for g in r["growth"])
        ok_rule = ok_drop = ok_mode = 0
        maxdev = 0.0
        for g in r["growth"]:
            lsa = g["line_search_all"]
            before = lsa[f"loss_before_{mode}"]
            after = lsa["loss_best_train_installed"] if mode == "train" else lsa["loss_best_eval"]
            d = [before - x for x in after]
            rec = g["selection"]["drops"]
            dev = max(abs(a - b) for a, b in zip(d, rec))
            maxdev = max(maxdev, dev)
            ok_drop += dev == 0.0
            elig = [i for i in range(8) if lsa["best_amplitude"][i] > 0]
            best = max(d[i] for i in elig)
            choice = min(i for i in elig if d[i] == best)
            ok_rule += (choice == g["layer_index"]) and (elig == g["selection"]["eligible"])
            ok_mode += g["selection"]["mode"] == mode and g["selection"]["selected_by"] == f"drop-{mode}"
        tot_ok += ok_rule
        tot_n += len(r["growth"])
        print(f"{arm:10s} s{s}: status {r['status']} rejected_events {r['rejected_events']} rejected flags {nrej}"
              f" n_events {len(r['growth'])} rule {ok_rule}/20 drops exact {ok_drop}/20 (max dev {maxdev:.2e})"
              f" mode/selected_by {ok_mode}/20 epochs {len(r['epochs'])}")
print(f"rule pooled {tot_ok}/{tot_n}")

print("\n== First differing epoch vs score partner (core metrics) ==")
KEYS = ("train_loss", "train_accuracy", "test_loss", "test_accuracy", "parameters", "lr")
for arm in B6ARMS:
    partner = "V3" if arm.startswith("V3") else "base"
    for s in SEEDS:
        a, b = load(arm, s), load(partner, s)
        first_diff = None
        for e in range(50):
            if any(a["epochs"][e][k] != b["epochs"][e][k] for k in KEYS):
                first_diff = e + 1
                break
        # also full-record diff (common keys, minus seconds/peak memory) for epochs 1-2
        ex = ("seconds", "peak_memory_gib", "peak_memory_train_gib")
        full12 = []
        for e in range(2):
            ea, eb = strip(a["epochs"][e], ex), strip(b["epochs"][e], ex)
            common = set(ea) & set(eb)
            full12 += diffs({k: ea[k] for k in common if k != "channels"}, {k: eb[k] for k in common if k != "channels"})
        ev0 = (NAMES[a["growth"][0]["layer_index"]], NAMES[b["growth"][0]["layer_index"]],
               a["growth"][0]["amplitude"], b["growth"][0]["amplitude"])
        print(f"{arm:10s} s{s} vs {partner}: first differing epoch {first_diff}; epochs 1-2 common-key diffs {full12}; event0 {ev0}")

print("\n== C23: parameter reconstruction ==")
n_ok = 0
for arm in ALL:
    for s in SEEDS:
        r = load(arm, s)
        rec = r["initial_parameters"] + sum(g["added_neurons"] * COST[g["layer_index"]]
                                            for g in r["growth"] if not g["rejected"])
        nrej = sum(bool(g["rejected"]) for g in r["growth"])
        ok = rec == r["final_parameters"]
        n_ok += ok
        # also check the per-epoch final record
        print(f"{arm:10s} s{s}: recon - final = {rec - r['final_parameters']} (rejected {nrej}; final {r['final_parameters']}; last epoch params {r['epochs'][-1]['parameters']})")
print(f"C23: {n_ok}/21")
