"""Summarise check_containers.py output. Usage: analyze_containers.py <impl json> [<base json>]"""

import json
import math
import sys
from collections import defaultdict

R = json.load(open(sys.argv[1]))
B = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else None
print("meta", R["meta"])
grid = [r for r in R.get("grid", []) if "error" not in r]
print("grid records", len(grid), "errors", len(R.get("grid", [])) - len(grid))

print("\n[G1] scored vs installed: max |output diff| and gap/scored_gain at s=1 (gain = pre - scored)")
agg = defaultdict(lambda: [0.0, 0.0, None])
for r in grid:
    for m in ("eval", "train"):
        a = agg[(r["model"], r["bn"], r["variant"], m)]
        a[0] = max(a[0], r[f"out_diff_{m}"])
        a[1] = max(a[1], abs(r[f"installed_{m}"] - r[f"scored_{m}"]))
        if r["s"] == 1.0:
            gain = r[f"pre_{m}"] - r[f"scored_{m}"]
            a[2] = abs(r[f"installed_{m}"] - r[f"scored_{m}"]) / abs(gain) if gain else float("inf")
for k in sorted(agg):
    a = agg[k]
    print(f"  {str(k):45s} out {a[0]:.2e}  |loss gap| {a[1]:.2e}  gap/gain(s=1) {a[2]:.3g}")

print("\n[G2] s=0 exactness (max abs output diff vs pre-growth)")
for r in grid:
    if r["s"] == 0:
        print(f"  {r['model']:8s} {r['bn']:8s} {r['variant']:8s} scored-pre eval {r['s0_scored_minus_pre_eval']:.1e} train {r['s0_scored_minus_pre_train']:.1e}"
              f" | installed-pre eval {r['s0_installed_minus_pre_eval']:.1e} train {r['s0_installed_minus_pre_train']:.1e}")

print("\n[G3] BN buffers changed by scoring. 'grown' = the grown norm; 'other' = any other BN")
for r in grid:
    if r["s"] != 1.0:
        continue
    for m in ("eval", "train"):
        ch = r[f"scoring_buffer_changes_{m}"]
        grown = [k for k in ch if (".first_layer.post_layer_function.0." in k and k.startswith("stages.0.0")) or k.startswith("features.0.convs.0.post_layer_function.0")]
        other = [k for k in ch if k not in grown]
        if ch:
            print(f"  {r['model']:8s} {r['bn']:8s} {r['variant']:8s} {m:5s} grown {len(grown)} buffers changed {sorted(set(k.rsplit('.',1)[1] for k in grown))}; other {len(other)}")

print("\n[G4] installed amplitude (rms(new BN out)/rms(s z_unit)); 1 = intact")
for r in grid:
    if r["s"] in (1e-4, 0.03, 1.0) and r["variant"] in ("baseline", "V1", "V2", "V3", "base"):
        a_e, a_t = r.get("amp_eval"), r.get("amp_train")
        if a_e is None:
            continue
        f = lambda a: f"[{min(a['rms_ratio']):.3g},{max(a['rms_ratio']):.3g}] relerr {a['rel_err']:.2e}"
        print(f"  {r['model']:8s} {r['bn']:8s} {r['variant']:8s} s={r['s']:<6} eval {f(a_e)}  train {f(a_t)}")

print("\n[G5] reference moments vs data pass over all 96 samples (eval and train mode)")
for r in grid:
    if r["s"] != 1.0 or "moments_mean" not in r or r["variant"] != "V3":
        continue
    for m in ("eval", "train"):
        dm = [abs(a - b) for a, b in zip(r["moments_mean"], r[f"datapass_{m}_mean"])]
        rmsd = [math.sqrt(v + mu * mu) for v, mu in zip(r[f"datapass_{m}_var"], r[f"datapass_{m}_mean"])]
        dv = [abs(a - b) / b for a, b in zip(r["moments_var"], r[f"datapass_{m}_var"])]
        print(f"  {r['model']:8s} {r['bn']:8s} vs {m:5s}: |mean err|/rms {[f'{a/b:.2e}' for a,b in zip(dm, rmsd)]}  var rel err {[f'{x:.2e}' for x in dv]}  src={r['moments_source']}")

if "optim" in R:
    print("\n[O] amplitude after one optimiser step (held-out batches 2-3); rms ratio range")
    for r in R["optim"]:
        if "error" in r:
            print("  ERR", r)
            continue
        f = lambda a: f"[{min(a['rms_ratio']):.3g},{max(a['rms_ratio']):.3g}]"
        g = ""
        if "gain_before" in r:
            g = " gain " + ",".join(f"{a:.2e}->{b:.2e}" for a, b in zip(r["gain_before"], r["gain_after"]))
        print(f"  {r['model']:6s} {r['bn']:8s} {r['variant']:8s} s={r['s']:<6} {r['opt']:4s} train before {f(r['before_train'])} after {f(r['after_train'])} | eval before {f(r['before_eval'])} after {f(r['after_eval'])}{g}")

if "twice" in R:
    print("\n[T] two growth events in a row")
    for r in R["twice"]:
        if "error" in r:
            print(f"  {r['model']} {r['variant']} ERROR (last line): {r['error'].strip().splitlines()[-1][:160]}")
            continue
        for e in r["events"]:
            mm = ""
            if "moments_mean" in e:
                mm = (f" moments mean {['%.3e' % v for v in e['moments_mean']]} datapass {['%.3e' % v for v in e['datapass_eval_mean']]}"
                      f" var {['%.3e' % v for v in e['moments_var']]} datapass {['%.3e' % v for v in e['datapass_eval_var']]}")
            amp = e.get("amp_train")
            print(f"  {r['model']:8s} {r['variant']:8s} event {e['event']} c_old {e['c_old']} out_diff eval {e['out_diff_eval']:.1e} train {e['out_diff_train']:.1e}"
                  f" | after apply: moments={e['moments_after_apply'][:20]} ext={e['prev_extended_output_layer_after_apply'][:10]}"
                  f" nf={e.get('norm_num_features')} old_gain_same={e.get('old_channels_gain_unchanged')}"
                  f" amp_train {None if amp is None else [round(v, 3) for v in amp['rms_ratio']]}{mm}")

if B is not None:
    print("\n[B] patched 'baseline' vs base 118be45b: exact equality of all scalar fields")
    bk = {(r["model"], r["bn"], r["s"]): r for r in B["grid"] if "error" not in r}
    n = nd = 0
    for r in grid:
        if r["variant"] != "baseline":
            continue
        b = bk[(r["model"], r["bn"], r["s"])]
        for f in r:
            if f.startswith(("pre_", "scored_", "installed_", "out_diff", "s0_", "amp_", "datapass")):
                n += 1
                if r[f] != b[f]:
                    nd += 1
                    print("   differs:", r["model"], r["bn"], r["s"], f)
    print(f"   {n} fields compared, {nd} differ")
    bo = {(r["model"], r["bn"], r["s"], r["opt"]): r for r in B["optim"] if "error" not in r}
    n = nd = 0
    for r in R["optim"]:
        if r.get("variant") != "baseline" or "error" in r:
            continue
        b = bo[(r["model"], r["bn"], r["s"], r["opt"])]
        for f in ("before_train", "after_train", "before_eval", "after_eval", "gain_after"):
            n += 1
            nd += r.get(f) != b.get(f)
    print(f"   optim: {n} fields compared, {nd} differ")
