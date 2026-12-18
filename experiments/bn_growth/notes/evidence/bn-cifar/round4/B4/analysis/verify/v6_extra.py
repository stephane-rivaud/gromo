"""Extra checks: dead first installs, first1 zeroing cost, lr0.05 S2B0 regrowths >= 0.1, lr0.005 gf1 run existence."""
from __future__ import annotations

import glob

from vcommon import EV, NAMES, SEEDS, b4, epoch, kinds, load, sgd05
from v5_gains import entry, is_dead  # noqa: E402  (re-runs v5 prints; suppressed below)

print("\n\n######## v6 extra ########")
arms = {"B4 V3": lambda s: b4("V3", s), "B4 bl": lambda s: b4("baseline", s),
        "05 V3": lambda s: sgd05("V3", s), "05 bl": lambda s: sgd05("baseline", s)}
for arm, fn in arms.items():
    dead_first = []
    n = 0
    for s in SEEDS:
        r = fn(s)
        for k, (g, kind) in enumerate(zip(r["growth"], kinds(r))):
            if kind != "first":
                continue
            n += 1
            E = g["epoch"]
            states = [entry(r, k, e) for e in range(E + 1, 51)]
            if any(is_dead(c) for c in states if c):
                dead_first.append((s, k, NAMES[g["layer_index"]]))
    print(f"{arm}: first installs {n}; dead (>=0.5 or proxy) at any epoch after install: {dead_first}")

print("\nfirst1 zeroing cost of all regrowths (raw and recalibrated, pt)")
for s in SEEDS:
    r = load(EV / "round4" / "stageB" / f"resnet18_adam_V3_eval_seed{s}_fgf1_replay-V3_lsall.json")
    fa = r["final_ablation"]
    ref = fa["reference"]
    grp = fa["groups"]["regrowths"]
    print(f"s{s}: reference {ref}; final_test {r['final_test']}; regrowths ablated acc {grp['accuracy']} recal {grp['recalibrated_accuracy']};"
          f" raw cost {100 * (ref['accuracy'] - grp['accuracy']):+.2f} pt; recal cost {100 * (ref.get('recalibrated_accuracy', float('nan')) - grp['recalibrated_accuracy']):+.2f} pt")

print("\nlr0.05 V3 S2B0 regrowths reaching 0.1 at ep50")
for s in SEEDS:
    r = sgd05("V3", s)
    order = 0
    for k, (g, kind) in enumerate(zip(r["growth"], kinds(r))):
        if NAMES[g["layer_index"]] != "S2B0" or kind != "regrowth":
            continue
        order += 1
        c = entry(r, k, 50)
        print(f"  s{s} ev{k} S2B0 regrowth #{order} s*={g['amplitude']} install {g['channels_installed']['gain_new']:.4f} ep50 {c['gain_new']:.4f}")

print("\nruns at lr 0.005 anywhere in the evidence tree:")
for p in sorted(glob.glob(str(EV / "**" / "*lr0.005*.json"), recursive=True)):
    print("  ", p.replace(str(EV) + "/", ""))
print("gf1 runs with sgd_lr 0.005:", [p for p in glob.glob(str(EV / "**" / "*gf1*.json"), recursive=True)
                                      if load(p)["config"].get("sgd_lr") == 0.005 and load(p)["config"].get("optimizer") == "sgd"])
