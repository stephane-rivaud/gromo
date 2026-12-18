"""Verify rule-C11 (B4 baseline vs stage-A probe twins) and rule-C12 (B4 V3 vs baseline shared start)."""
from __future__ import annotations

import math

from vcommon import B4, SEEDS, STAGEA, b4, epoch, load

TIMING = {"seconds", "peak_memory_gib", "peak_memory_train_gib"}


def leaves(obj, prefix=""):
    """Flatten into (path, value) leaves, skipping timing keys."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in TIMING:
                continue
            yield from leaves(v, f"{prefix}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from leaves(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def compare(a, b):
    """Return (n_leaves, list of differing paths), comparing exact equality (NaN==NaN)."""
    la, lb = dict(leaves(a)), dict(leaves(b))
    diffs = []
    for k in sorted(set(la) | set(lb)):
        x, y = la.get(k, "<missing>"), lb.get(k, "<missing>")
        same = x == y or (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y))
        if not same:
            diffs.append((k, x, y))
    return len(set(la) | set(lb)), diffs


print("=== C11 ===")
for s in SEEDS:
    full = b4("baseline", s)
    for tag in ("", "_wd0"):
        probe = load(STAGEA / f"resnet18_sgd_baseline_eval_seed{s}_lr0.005{tag}_lsall_stop2.json")
        head_full = {"initial_parameters": full["initial_parameters"], "initial_test": full["initial_test"],
                     "epochs": [{k: v for k, v in e.items() if k != "channels"} for e in full["epochs"][:2]]}
        head_probe = {"initial_parameters": probe["initial_parameters"], "initial_test": probe["initial_test"],
                      "epochs": [{k: v for k, v in e.items() if k != "channels"} for e in probe["epochs"][:2]]}
        n1, d1 = compare(head_full, head_probe)
        # channels of epochs 1-2 separately
        n1c, d1c = compare([e["channels"] for e in full["epochs"][:2]], [e["channels"] for e in probe["epochs"][:2]])
        n2, d2 = compare(full["growth"][0], probe["growth"][0])
        cfg_diff = {k: (full["config"].get(k), probe["config"].get(k)) for k in set(full["config"]) | set(probe["config"])
                    if full["config"].get(k) != probe["config"].get(k)}
        print(f"s{s} probe{tag or '(wd)'}: head leaves {n1} diffs {len(d1)}; epoch channels leaves {n1c} diffs {len(d1c)};"
              f" growth[0] leaves {n2} diffs {len(d2)}")
        print(f"   config diffs {cfg_diff}")
        print(f"   commits {full['environment']['gromo_sha'][:8]} vs {probe['environment']['gromo_sha'][:8]}")
        if d1:
            print("   first head diffs:", d1[:6])
        if tag == "":
            F = full["growth"][0]["first_order_improvements"]
            print(f"   F[0]={F[0]!r} F[4]={F[4]!r} equal {F[0] == F[4]}; max {max(F)==F[0]}")
        if d2:
            print("   first growth diffs:", d2[:3])

print("\n=== C12 ===")
for s in SEEDS:
    v3, bl = b4("V3", s), b4("baseline", s)
    for key in ("initial_parameters", "initial_test"):
        print(f"s{s} {key} equal {v3[key] == bl[key]}")
    n, d = compare([{k: v for k, v in e.items() if k != 'channels'} for e in v3["epochs"][:2]],
                   [{k: v for k, v in e.items() if k != 'channels'} for e in bl["epochs"][:2]])
    print(f"s{s} epochs 1-2 leaves {n} diffs {len(d)}")
    g3, gb = v3["growth"][0], bl["growth"][0]
    same, diff = [], []
    for k in sorted(set(g3) | set(gb)):
        if k in TIMING:
            continue
        (same if g3.get(k) == gb.get(k) else diff).append(k)
    print(f"s{s} growth[0] identical keys: {same}")
    print(f"s{s} growth[0] differing keys: {diff}")
    l3, lb = g3["line_search_all"], gb["line_search_all"]
    lsame = [k for k in l3 if k not in TIMING and l3[k] == lb.get(k)]
    ldiff = [k for k in l3 if k not in TIMING and l3[k] != lb.get(k)]
    print(f"   line_search_all same {lsame}; diff {ldiff}")
    rel = max(abs(a - b) / abs(b) for ca, cb in zip(l3["curves"], lb["curves"]) for a, b in zip(ca, cb))
    print(f"   eval curves max rel diff {rel:.3g} (mode {l3['mode']}/{lb['mode']})")
    print(f"   loss_best_eval max abs diff {max(abs(a - b) for a, b in zip(l3['loss_best_eval'], lb['loss_best_eval'])):.3g}")
    print(f"   loss_best_train_installed max abs diff {max(abs(a - b) for a, b in zip(l3['loss_best_train_installed'], lb['loss_best_train_installed'])):.4f}")
    print(f"   loss_best_train max abs diff {max(abs(a - b) for a, b in zip(l3['loss_best_train'], lb['loss_best_train'])):.4f}")
    print(f"   install gain_new V3 {g3['channels_installed']['gain_new']:.4f} baseline {gb['channels_installed']['gain_new']:.4f}")
    first_div = next(e for e in range(1, 51) if epoch(v3, e)["train_loss"] != epoch(bl, e)["train_loss"])
    print(f"   first epoch with different train loss: {first_div}; ep3 V3 {epoch(v3, 3)['train_loss']:.6f} bl {epoch(bl, 3)['train_loss']:.6f}")
