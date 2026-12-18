"""Summarise check_block.py output. Usage: python analyze_block.py <json> [<base json>]"""

import json
import sys
from collections import defaultdict

recs = [r for r in json.load(open(sys.argv[1])) if "error" not in r]
errs = [r for r in json.load(open(sys.argv[1])) if "error" in r]
print("records", len(recs), "errors", len(errs))
for e in errs[:5]:
    print("  ERR", e)


def key(r):
    return (r["variant"], r["bn"], r["n_eval"])


# 1. scored vs installed: max |out diff| and max |loss gap| per variant/bn/mode
print("\n[1] scored vs installed, max over kind/hidden/bias/s (outputs; loss gap; rel loss gap)")
agg = defaultdict(lambda: defaultdict(float))
for r in recs:
    for m in ("eval", "train"):
        a = agg[key(r) + (m,)]
        a["out"] = max(a["out"], r[f"maxdiff_out_{m}"])
        a["gap"] = max(a["gap"], abs(r[f"gap_{m}"]))
        a["rel"] = max(a["rel"], abs(r[f"gap_{m}"]) / max(abs(r[f"scored_{m}"]), 1e-300))
for k in sorted(agg):
    a = agg[k]
    print(f"  {str(k):40s} out {a['out']:.2e}  gap {a['gap']:.2e}  rel {a['rel']:.2e}")

# 1b. per kind/hidden/bias for V3 and V2 worst cases
print("\n[1b] worst output diff per (variant, kind, hidden, bias, bn, mode), n_eval=32, s<=3")
agg2 = defaultdict(float)
for r in recs:
    if r["n_eval"] != 32:
        continue
    for m in ("eval", "train"):
        k = (r["variant"], r["kind"], r["hidden"], r["bias"], r["bn"], m)
        agg2[k] = max(agg2[k], r[f"maxdiff_out_{m}"])
for k in sorted(agg2):
    if agg2[k] > 1e-10:
        print("  ", k, f"{agg2[k]:.3e}")

# 2. s = 0
print("\n[2] s=0: max |scored - pre| and |installed - pre| per variant")
s0 = defaultdict(lambda: [0.0, 0.0])
for r in recs:
    if r["s"] == 0:
        for m in ("eval", "train"):
            s0[r["variant"]][0] = max(s0[r["variant"]][0], r[f"s0_scored_vs_pre_{m}"])
            s0[r["variant"]][1] = max(s0[r["variant"]][1], r[f"s0_installed_vs_pre_{m}"])
for v, (a, b) in sorted(s0.items()):
    print(f"  {v:9s} scored-pre {a:.3e} installed-pre {b:.3e}")

# 3. buffers changed during scoring
print("\n[3] BN buffers changed during scoring (count of cases, by variant/bn/mode)")
cnt = defaultdict(int)
for r in recs:
    for m, ch in r["scoring_buffer_changes"].items():
        if ch:
            cnt[(r["variant"], r["bn"], m, tuple(sorted(k.rsplit(".", 1)[1] for k in ch)))] += 1
for k, v in sorted(cnt.items()):
    print("  ", k, v)
if not cnt:
    print("   none")

# 4. amplitude: installed new-channel BN output vs s*z_unit
print("\n[4] installed amplitude: rel L2 error vs s*z_unit and rms ratio range (n_eval=32)")
amp = defaultdict(list)
for r in recs:
    if r["n_eval"] != 32:
        continue
    for m, a in r["amplitude"].items():
        amp[(r["variant"], r["bn"], m, r["s"])].append(
            (a["rel_err_vs_s_z"], min(a["rms_ratio"]), max(a["rms_ratio"]), r["kind"], r["hidden"], r["bias"])
        )
for k in sorted(amp):
    v = amp[k]
    print(
        f"  {str(k):38s} relerr max {max(t[0] for t in v):.2e}"
        f"  rms ratio [{min(t[1] for t in v):.3g}, {max(t[2] for t in v):.3g}]"
    )

# 5. batch size 2
print("\n[5] batch size 2 (train-mode scoring and install on 2 samples)")
for r in recs:
    if r["n_eval"] == 2:
        a = r["amplitude"].get("train", {})
        print(
            f"  {r['variant']:8s} {r['kind']:6s} {r['bn']:8s} s={r['s']:<4} scored_tr {r['scored_train']:.6f}"
            f" inst_tr {r['installed_train']:.6f} out diff {r['maxdiff_out_train']:.1e}"
            f" relerr {a.get('rel_err_vs_s_z', float('nan')):.2e}"
        )

# 6. moment sources
print("\n[6] moment sources")
src = defaultdict(set)
for r in recs:
    src[(r["kind"], r["bias"])].add(r["moment_source"])
for k, v in sorted(src.items()):
    print("  ", k, v)

# 7. compare to base
if len(sys.argv) > 2:
    base = {
        (r["kind"], r["hidden"], r["bias"], r["bn"], r["s"], r["n_eval"]): r
        for r in json.load(open(sys.argv[2]))
        if "error" not in r
    }
    print("\n[7] patched 'baseline' variant vs base 118be45b (losses, exact equality)")
    nd, n = 0, 0
    worst = 0.0
    for r in recs:
        if r["variant"] != "baseline":
            continue
        b = base[(r["kind"], r["hidden"], r["bias"], r["bn"], r["s"], r["n_eval"])]
        for f in ("pre_eval", "pre_train", "scored_eval", "scored_train", "installed_eval", "installed_train"):
            n += 1
            if r[f] != b[f]:
                nd += 1
                worst = max(worst, abs(r[f] - b[f]))
        for f in ("installed_new_gain", "installed_new_bias", "installed_new_rm", "installed_new_rv"):
            if f in r:
                n += 1
                if r[f] != b[f]:
                    nd += 1
    print(f"   {n} values compared, {nd} differ, worst {worst:.3e}")
