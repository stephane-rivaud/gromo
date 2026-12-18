"""Side check: TINY's score lead for stage 0 in the B6 runs, split by whether stage 0 is still empty.

Stage 0 is "empty" at event k if neither layer 0 nor layer 4 was grown at events < k.
Score lead = max first_order_improvements over layers 0/4 / max over the six others.

Run: python3 m5_score_lead.py > m5_score_lead.txt
"""
from __future__ import annotations

import numpy as np

from common import SEEDS, STAGE0, lead, load, table

rows = []
for arm in ("V3-train", "V3-eval", "base-train", "base-eval"):
    for s in SEEDS:
        run = load(arm, s)
        empty, opened = [], []
        grown0 = False
        for g in run["growth"]:
            ls = lead(g["first_order_improvements"])
            (opened if grown0 else empty).append(ls)
            if g["layer_index"] in STAGE0:
                grown0 = True
        def summ(v: list[float]) -> str:
            if not v:
                return "-"
            return f"n={len(v)} >1:{sum(x > 1 for x in v)} range {min(v):.2f}-{max(v):.2f} median {np.median(v):.2f}"
        rows.append([arm, s, summ(empty), summ(opened)])
print(table(["arm", "seed", "score lead, stage 0 empty", "score lead, stage 0 opened"], rows))
