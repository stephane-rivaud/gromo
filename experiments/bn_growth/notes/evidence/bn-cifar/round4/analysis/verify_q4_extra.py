"""Extra check: residual of each Adam V3 seed on the per-event Adam curve, leaving that point out."""
import importlib.util, math, sys
import numpy as np
spec = importlib.util.spec_from_file_location("v", "/private/tmp/claude-1188235592/s/874500987710/scratchpad/bn-cifar/r4/analysis/verify_q4.py")
v = importlib.util.module_from_spec(spec); spec.loader.exec_module(v)
arms = {"V3": "resnet18_adam_V3_eval_seed{s}_forced_lsall_stop8"}
for f in ("0.2", "0.3", "0.5", "0.7", "1"):
    arms[f"fgf{f}"] = f"resnet18_adam_V3_eval_seed{{s}}_fgf{f}_forced_lsall_stop8"
gf = "resnet18_adam_V3_eval_seed{s}_gf1_forced_lsall_stop8"
pts = []
for arm, pat in arms.items():
    for s in (0, 1, 2):
        r = v.probe(pat.format(s=s)); g = v.probe(gf.format(s=s))
        for k in (1, 2, 3):
            gain = v.channel(v.epoch_record(r, 2 * (k + 1))["channels"], 0)["gain_new"]
            pts.append((arm, s, k, gain, v.score_lead(r, k) / v.score_lead(g, k)))
for k in (2, 3):
    for s in (0, 1, 2):
        rest = [p for p in pts if p[2] == k and not (p[0] == "V3" and p[1] == s)]
        fit = v.Fit([p[3] for p in rest], [p[4] for p in rest])
        me = [p for p in pts if p[2] == k and p[0] == "V3" and p[1] == s][0]
        pred, z, out, res = fit.assess(me[3], me[4])
        print(f"event {k} Adam V3 s{s} (left out): gain {me[3]:.3f} ratio {me[4]:.2f} pred {pred:.2f} z {z:+.1f} outside {out}")

print("--- x = arm's first-install gain / its gf1 comparator's first-install gain (same record)")
def relpoints(setting_v3, setting_gf, s, k):
    r = v.probe(setting_v3.format(s=s)); g = v.probe(setting_gf.format(s=s))
    ep = 2 * (k + 1)
    gr = v.channel(v.epoch_record(r, ep)["channels"], 0)["gain_new"]
    gg = v.channel(v.epoch_record(g, ep)["channels"], 0)["gain_new"]
    return gr / gg, v.score_lead(r, k) / v.score_lead(g, k)
for k in (1, 2, 3):
    adam = [relpoints(pat, gf, s, k) for pat in arms.values() for s in (0, 1, 2)]
    fit = v.Fit([a[0] for a in adam], [a[1] for a in adam])
    line = f"event {k}: slope {fit.slope:.2f} R2 {fit.r2:.2f}"
    for name, pv, pg in (("sgd", "resnet18_sgd_V3_eval_seed{s}_forced_lsall_stop8", "resnet18_sgd_V3_eval_seed{s}_gf1_forced_lsall_stop8"),
                         ("sgd wd0", "resnet18_sgd_V3_eval_seed{s}_wd0_forced_lsall_stop8", "resnet18_sgd_V3_eval_seed{s}_wd0_gf1_forced_lsall_stop8"),
                         ("adamw", "resnet18_adamw_V3_eval_seed{s}_wd0.25_forced_lsall_stop8", "resnet18_adamw_V3_eval_seed{s}_wd0.25_gf1_forced_lsall_stop8")):
        res = [fit.assess(*relpoints(pv, pg, s, k)) for s in (0, 1, 2)]
        line += f" | {name} z {'/'.join(f'{r[1]:+.1f}' for r in res)} out {sum(bool(r[2]) for r in res)}/3"
    print(line)
