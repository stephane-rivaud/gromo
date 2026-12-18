"""Aggregate summary_variants.json into per-variant ranges (containers vs linear block).

Usage: python aggregate_variants.py summary_variants.json
"""
import json
import sys

summary = json.load(open(sys.argv[1]))


def rng(values):
    values = [v for v in values if v is not None]
    return f"[{min(values):.3g}, {max(values):.3g}]" if values else "-"


for label, rows in summary.items():
    print(f"\n#### {label}")
    for group, keep in (("containers", lambda r: r["model"] != "linear_block"), ("linear_block", lambda r: r["model"] == "linear_block")):
        for bn in ("running_stats", "batch_stats"):
            sel = [r for r in rows if keep(r) and r["bn"] == bn]
            print(f"  {group:12s} {bn:13s} max|gap| eval {max(r['max_abs_gap_eval_grid'] for r in sel):.2e} "
                  f"train {max(r['max_abs_gap_train_grid'] for r in sel):.2e} | gap/gain s=1 eval {rng([r['gap_over_gain_eval_s1'] for r in sel])} "
                  f"train {rng([r['gap_over_gain_train_s1'] for r in sel])} | rms rel inst-train s=.03 {rng([r['rms_rel_installed_train_s0.03'] for r in sel])} "
                  f"s=1 {rng([r['rms_rel_installed_train_s1'] for r in sel])} s* {rng([r['rms_rel_installed_train_s_star'] for r in sel])} "
                  f"inst-eval s=1 {rng([r['rms_rel_installed_eval_s1'] for r in sel])}")
            ct = [r["continuation_tutorial"] for r in sel]
            cs = [r["continuation_s_star"] for r in sel]
            print(f"  {'':12s} {'':13s} continuation tutorial s={rng([c['s'] for c in ct])}: step1 {rng([c['step1'] for c in ct])} mean {rng([c['mean'] for c in ct])} max|diff| {max(max(abs(c['step1']), abs(c['max'])) for c in ct):.2e}"
                  f" | from s*={rng([c['s'] for c in cs])}: step1 {rng([c['step1'] for c in cs])} mean {rng([c['mean'] for c in cs])} max {rng([c['max'] for c in cs])}")
