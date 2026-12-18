#!/usr/bin/env python3
"""Overview of the B4 runs and their lr-0.05 references: layer sequence, added neurons, amplitude, final numbers."""
import json
from pathlib import Path

EV = Path("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar")
NAMES = ("S0B0", "S1B0", "S2B0", "S3B0", "S0B1", "S1B1", "S2B1", "S3B1")


def runs():
    """(label, seed, path) for every run used."""
    out = []
    for v in ("V3", "baseline"):
        for s in (0, 1, 2):
            out.append((f"B4 {v} lr0.005", s, EV / "round4/B4" / f"resnet18_sgd_{v}_eval_seed{s}_lr0.005_lsall.json"))
    for s in (0, 1, 2):
        out.append(("r3 V3 lr0.05", s, EV / "round3/results" / f"resnet18_sgd_V3_eval_seed{s}.json"))
    for s in (0, 1, 2):
        out.append(("r2 baseline lr0.05", s, EV / "followup/results" / f"resnet18_sgd_baseline_eval_seed{s}.json"))
    for v in ("V3", "baseline"):
        for s in (0, 1, 2):
            out.append((f"adam {v}", s, EV / "followup/results" / f"resnet18_adam_{v}_eval_seed{s}.json"))
    return out


def main():
    for label, seed, path in runs():
        d = json.load(open(path))
        c = d["config"]
        g = d["growth"]
        seq = " ".join(NAMES[x["layer_index"]] if not x.get("rejected") else "rej" for x in g)
        added = [x["added_neurons"] for x in g]
        amps = [x["amplitude"] for x in g]
        print(f"{label:20s} s{seed} idx={c.get('followup_index')} opt={c['optimizer']} lr={c.get('sgd_lr') if c['optimizer']=='sgd' else c.get('adam_lr')} wd={c.get('weight_decay')} status={d['status']} final_test={d['final_test']} params={d['final_parameters']} n_events={len(g)} rejected={d.get('rejected_events')}")
        print("   seq:", seq)
        print("   added:", added)
        print("   amp:", amps)


if __name__ == "__main__":
    main()
