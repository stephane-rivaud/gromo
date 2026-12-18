"""Max |difference| of the loss numbers between a harness JSON and a reference JSON.

Usage: python compare_to_reference.py <results.json> <reference.json>
Compares, for every (model, bn_setting, seed) present in both and every amplitude s
present in both, the scored/installed eval/train losses, the pre-growth losses and
the continuation step losses (same continuation label and same s).
"""
import json
import sys

FIELDS = ("scored_eval", "scored_train", "installed_eval", "installed_train")


def main() -> None:
    results = json.load(open(sys.argv[1]))
    reference = json.load(open(sys.argv[2]))
    ref_runs = {(r["model"], r["bn_setting"], r["seed"]): r for r in reference["runs"]}
    overall = 0.0
    compared = 0
    for run in results["runs"]:
        key = (run["model"], run["bn_setting"], run["seed"])
        if key not in ref_runs:
            continue
        ref = ref_runs[key]
        worst = max(abs(run["pre_growth"][m] - ref["pre_growth"][m]) for m in ("eval", "train"))
        ref_amp = {a["s"]: a for a in ref["amplitudes"]}
        for amp in run["amplitudes"]:
            if amp["s"] in ref_amp:
                for f in FIELDS:
                    worst = max(worst, abs(amp[f] - ref_amp[amp["s"]][f]))
                    compared += 1
        for label, cont in run["continuation"].items():
            rc = ref["continuation"].get(label)
            if rc is not None and rc["s"] == cont["s"]:
                for side in ("grown", "ungrown"):
                    for a, b in zip(cont[side]["step_losses"], rc[side]["step_losses"], strict=True):
                        worst = max(worst, abs(a - b))
                        compared += 1
        print(f"{key}: max |diff| = {worst:.3e}")
        overall = max(overall, worst)
    print(f"overall max |diff| = {overall:.3e} over {compared} compared values")


if __name__ == "__main__":
    main()
