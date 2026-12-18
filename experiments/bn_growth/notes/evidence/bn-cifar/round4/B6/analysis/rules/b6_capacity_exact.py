"""Exact parameter ratios against the partner (4 decimals) for the 15% threshold. Run: python3 b6_capacity_exact.py"""
from b6_common import MODES, SEEDS, VARIANTS, b6_path, load, partner_path

for m in MODES:
    for v in VARIANTS:
        for s in SEEDS:
            a = load(b6_path(v, s, m))["final_parameters"]
            b = load(partner_path(v, s))["final_parameters"]
            print(f"{v:8s} drop-{m:5s} seed {s}: {a} / {b} - 1 = {a / b - 1:+.4f}  |diff| > 0.15: {abs(a / b - 1) > 0.15}")
