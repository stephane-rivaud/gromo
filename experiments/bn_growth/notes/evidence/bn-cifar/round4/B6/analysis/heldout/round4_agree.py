"""Round-4 stage-B full runs: best-score set intersects best-drop set (same convention as
heldout.py item 5 and round-4 q1b.py), split Adam (fgf1 = first1, rgf1) vs SGD gf1, so the
B6 (Adam-only) numbers can be set against the Adam part of round 4's 16% / 25%.

    python3 round4_agree.py > round4_agree.txt
"""

from __future__ import annotations

import glob
import json
import os

STAGE_B = (
    "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/"
    "evidence/bn-cifar/round4/stageB"
)


def argmax_set(values: list[float]) -> set[int]:
    """Indices equal to the maximum exactly."""
    best = max(values)
    return {i for i, v in enumerate(values) if v == best}


def main() -> None:
    """Count agreements per optimiser group and mode."""
    groups: dict[str, list[str]] = {"adam (first1+rgf1)": [], "sgd gf1": []}
    for path in sorted(glob.glob(os.path.join(STAGE_B, "*.json"))):
        key = "adam (first1+rgf1)" if "_adam_" in os.path.basename(path) else "sgd gf1"
        groups[key].append(path)
    for name, paths in list(groups.items()) + [("all 9", sum(groups.values(), []))]:
        for mode in ("eval", "train"):
            obs = exp = n = 0
            score_s0 = 0
            for path in paths:
                for g in json.load(open(path))["growth"]:
                    ls = g["line_search_all"]
                    after = ls["loss_best_train_installed"] if mode == "train" else ls["loss_best_eval"]
                    drops = [ls[f"loss_before_{mode}"] - x for x in after]
                    dset = argmax_set(drops)
                    sset = argmax_set(g["first_order_improvements"])
                    obs += bool(dset & sset)
                    exp += len(dset) / 8
                    n += 1
                    score_s0 += bool(sset & {0, 4})
            print(f"{name:20s} {mode:5s}: {obs}/{n} = {100*obs/n:.1f}% (uniform random {exp:.1f}/{n}); "
                  f"best-score set in stage 0 at {score_s0}/{n}")
        both = n = 0
        for path in paths:
            for g in json.load(open(path))["growth"]:
                ls = g["line_search_all"]
                de = argmax_set([ls["loss_before_eval"] - x for x in ls["loss_best_eval"]])
                dt = argmax_set([ls["loss_before_train"] - x for x in ls["loss_best_train_installed"]])
                both += bool(de & dt)
                n += 1
        print(f"{name:20s} eval-best and train-best drop sets intersect: {both}/{n} = {100*both/n:.1f}%")


if __name__ == "__main__":
    main()
