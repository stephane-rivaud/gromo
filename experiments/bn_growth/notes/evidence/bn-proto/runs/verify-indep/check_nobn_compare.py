"""Bitwise comparison of two dumps of check_nobn_dump.py. Usage: compare.py a.pt b.pt"""

import sys

import torch

a, b = torch.load(sys.argv[1]), torch.load(sys.argv[2])
print("A =", sys.argv[1], "| B =", sys.argv[2])
for name in a:
    if "error" in a[name] or "error" in b.get(name, {"error": 1}):
        print(f"  {name:14s} error A={a[name].get('error')} B={b.get(name, {}).get('error')}")
        continue
    keys = sorted(set(a[name]) | set(b[name]))
    n_diff, worst, missing = 0, 0.0, []
    for k in keys:
        if k not in a[name] or k not in b[name]:
            missing.append(k)
            continue
        ta, tb = a[name][k], b[name][k]
        if ta.shape != tb.shape or not torch.equal(ta, tb):
            n_diff += 1
            if ta.shape == tb.shape and ta.is_floating_point():
                worst = max(worst, (ta - tb).abs().max().item())
            else:
                worst = float("inf")
    print(f"  {name:14s} {len(keys):3d} tensors, {n_diff} not bit-identical, worst |diff| {worst:.3e}, missing {missing}")
