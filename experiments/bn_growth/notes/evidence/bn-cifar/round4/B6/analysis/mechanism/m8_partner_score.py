"""Score lead (first_order_improvements, stage 0 over the best other layer) in the score-selected V3
partners, at their stage-0 events, against V3 drop-eval seed 0 at its stage-0 events.

The partners have no all-candidate search, so their realised leads are not available here.

Run: python3 m8_partner_score.py > m8_partner_score.txt
"""
from __future__ import annotations

import numpy as np

from common import SEEDS, STAGE0, lead, load

for arm in ("V3", "V3-eval"):
    for s in SEEDS:
        run = load(arm, s)
        st0 = [(k, lead(g["first_order_improvements"])) for k, g in enumerate(run["growth"])
               if g["layer_index"] in STAGE0]
        if not st0:
            print(f"{arm} s{s}: no stage-0 events")
            continue
        vals = [v for _, v in st0]
        ev13 = [v for k, v in st0 if 1 <= k <= 3]
        print(f"{arm} s{s}: stage-0 events {len(st0)}; score lead median {np.median(vals):.2f},"
              f" range {min(vals):.2f}-{max(vals):.2f}; events 1-3 at stage 0: "
              + (", ".join(f"{v:.2f}" for v in ev13) if ev13 else "none"))
