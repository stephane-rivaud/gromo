"""Caveat check: TINY's free choice in the B6 runs (layer, held-out drop in the run's mode).

Run: python3 b6_heldout_free.py > b6_heldout_free.txt
"""
import statistics
from collections import Counter

from b6_common import LAYER_SHORT, MODES, SEEDS, STAGE0, VARIANTS, b6_path, load
from b6_heldout import drops

for m in MODES:
    for v in VARIANTS:
        for s in SEEDS:
            run = load(b6_path(v, s, m))
            free = Counter(LAYER_SHORT[r["free_choice_index"]] for r in run["growth"])
            h_f = [drops(r["line_search_all"], m, True)[r["free_choice_index"]] for r in run["growth"]]
            h_c = [drops(r["line_search_all"], m, True)[r["layer_index"]] for r in run["growth"]]
            st0 = sum(r["free_choice_index"] in STAGE0 for r in run["growth"])
            print(f"{v:8s} drop-{m:5s} seed {s}: TINY's choice {dict(free)}; stage 0 at {st0}/20; "
                  f"held-out drop of TINY's choice median {statistics.median(h_f):+.5f} "
                  f"(min {min(h_f):+.5f}, negative at {sum(x < 0 for x in h_f)}/20); "
                  f"chosen median {statistics.median(h_c):+.5f} (negative at {sum(x < 0 for x in h_c)}/20)")
