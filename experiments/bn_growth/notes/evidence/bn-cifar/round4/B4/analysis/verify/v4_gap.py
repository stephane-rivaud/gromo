"""Verify mechanism-Q1-placement, Q5-opening, Q5-course."""
from __future__ import annotations

from collections import Counter, defaultdict

from vcommon import NAMES, SEEDS, STAGE0, b4, epoch, mean_sd, sgd05, stage0_events

runs = {(v, s): b4(v, s) for v in ("V3", "baseline") for s in SEEDS}

print("=== Q1 placement ===")
per_channel = defaultdict(set)
for (v, s), r in runs.items():
    prev = None
    for k, g in enumerate(r["growth"]):
        before = epoch(r, g["epoch"])["parameters"] if prev is None else prev
        before = epoch(r, g["epoch"])["parameters"]
        per_channel[NAMES[g["layer_index"]]].add((g["parameters"] - before) / g["added_neurons"])
        prev = g["parameters"]
print("params per channel by layer (from parameter increments):", {k: sorted(v) for k, v in per_channel.items()})
ppc = {k: next(iter(v)) for k, v in per_channel.items()}
chan = {}
for (v, s), r in runs.items():
    c = Counter()
    for g in r["growth"]:
        c[NAMES[g["layer_index"]]] += g["added_neurons"]
    chan[(v, s)] = c
    print(f"{v:8s} s{s}: channels {dict(c)} total {sum(c.values())} final params {r['final_parameters']}"
          f" added set {set(g['added_neurons'] for g in r['growth'])}")
for s in SEEDS:
    a, b = chan[("V3", s)], chan[("baseline", s)]
    shift = {k: a[k] - b[k] for k in set(a) | set(b) if a[k] != b[k]}
    pred = sum(n * ppc[k] for k, n in shift.items())
    actual = runs[("V3", s)]["final_parameters"] - runs[("baseline", s)]["final_parameters"]
    ratio = runs[("V3", s)]["final_parameters"] / runs[("baseline", s)]["final_parameters"]
    print(f"s{s}: shift {shift} predicted {pred:+.0f} actual {actual:+d} ratio {ratio:.4f};"
          f" stage-0 events V3 {len(stage0_events(runs[('V3', s)]))} baseline {len(stage0_events(runs[('baseline', s)]))}")


def gap(s, e, key):
    """V3 - baseline at epoch e."""
    return epoch(runs[("V3", s)], e)[key] - epoch(runs[("baseline", s)], e)[key]


print("\n=== Q5 opening ===")
for s in SEEDS:
    g3, gb = runs[("V3", s)]["growth"][0], runs[("baseline", s)]["growth"][0]
    print(f"s{s}: layer {NAMES[g3['layer_index']]}/{NAMES[gb['layer_index']]} amp {g3['amplitude']}/{gb['amplitude']}"
          f" added {g3['added_neurons']}/{gb['added_neurons']}; event-1 epoch {runs[('V3', s)]['growth'][1]['epoch']}")
    print(f"   test acc after {g3['test_accuracy_after']}/{gb['test_accuracy_after']}; installed eval loss"
          f" {g3['loss_installed_eval']!r}/{gb['loss_installed_eval']!r} diff {g3['loss_installed_eval'] - gb['loss_installed_eval']:.2e};"
          f" test_loss_after diff {g3['test_loss_after'] - gb['test_loss_after']:.2e}")
    ci3, cib = g3["channels_installed"], gb["channels_installed"]
    print(f"   gain {ci3['gain_new']:.4f}/{cib['gain_new']:.4f} fan-out {ci3['fan_out_new']:.4f}/{cib['fan_out_new']:.4f}"
          f" equal {ci3['fan_out_new'] == cib['fan_out_new']}; bias {ci3['bias_new']:.2e}/{cib['bias_new']:.2e};"
          f" eval_gain {ci3['eval_gain_new']:.4f}/{cib['eval_gain_new']:.4f}")
    print(f"   train install V3 {g3['loss_before_train']:.4f}->{g3['loss_installed_train']:.4f}; baseline"
          f" {gb['loss_before_train']:.4f}->{gb['loss_installed_train']:.4f}")
    gl = {e: gap(s, e, "train_loss") for e in (1, 2, 3, 4)}
    ga = {e: 100 * gap(s, e, "test_accuracy") for e in (1, 2, 3, 4)}
    print(f"   train-loss gap ep1..4 {[f'{gl[e]:+.4f}' for e in gl]} change 3->4 {gl[4] - gl[3]:+.4f};"
          f" test-acc gap ep1..4 {[f'{ga[e]:+.2f}' for e in ga]}")
    same_arch = [NAMES[x["layer_index"]] for x in (g3, gb)]
    print(f"   params after ev0 {g3['parameters']}/{gb['parameters']}; ep3/ep4 params V3 {epoch(runs[('V3', s)], 3)['parameters']}"
          f" {epoch(runs[('V3', s)], 4)['parameters']} bl {epoch(runs[('baseline', s)], 3)['parameters']} {epoch(runs[('baseline', s)], 4)['parameters']}")

print("\n=== Q5 course ===")
win_means = defaultdict(list)
for s in SEEDS:
    v3 = runs[("V3", s)]
    exit_k = next(k for k, g in enumerate(v3["growth"]) if g["layer_index"] not in STAGE0)
    exit_ep = v3["growth"][exit_k]["epoch"]
    gl = {e: gap(s, e, "train_loss") for e in range(1, 51)}
    peak = max(gl, key=gl.get)
    # rate definitions
    rate_detour_endpoints = (gl[exit_ep] - gl[4]) / (exit_ep - 4)
    rate_detour_ep5 = (gl[exit_ep] - gl[5]) / (exit_ep - 5)
    rate_after = (gl[20] - gl[exit_ep]) / (20 - exit_ep)
    rate_21_40 = (gl[40] - gl[20]) / 20
    rate_21_40b = (gl[40] - gl[21]) / 19
    rate_41_50 = (gl[50] - gl[40]) / 10
    print(f"s{s}: exit event {exit_k} at end of epoch {exit_ep}; peak train-loss gap {gl[peak]:+.4f} at epoch {peak};"
          f" gap at exit epoch {gl[exit_ep]:+.4f}")
    print(f"   rate (exit-ep4)/(n) {rate_detour_endpoints:+.4f}; (exit-ep5) {rate_detour_ep5:+.4f}; exit->20 {rate_after:+.4f};"
          f" 20->40 {rate_21_40:+.4f} (21->40 {rate_21_40b:+.4f}); 40->50 {rate_41_50:+.4f}")
    e50v, e50b = epoch(v3, 50), epoch(runs[("baseline", s)], 50)
    print(f"   ep50 train-loss gap {gl[50]:+.4f} (V3 {e50v['train_loss']:.4f} bl {e50b['train_loss']:.4f});"
          f" train-acc gap {100 * (e50v['train_accuracy'] - e50b['train_accuracy']):+.2f}; test gap {100 * (e50v['test_accuracy'] - e50b['test_accuracy']):+.2f}")
    ta = {e: 100 * gap(s, e, "test_accuracy") for e in range(1, 51)}
    low = min(ta, key=ta.get)
    from_ep = next(e for e in range(1, 51) if all(ta[x] <= -2 for x in range(e, 51)))
    print(f"   lowest test gap {ta[low]:+.2f} at epoch {low}; test gap <= -2 at every epoch from {from_ep}")
    for lo, hi in ((7, 10), (11, 14), (21, 30), (31, 40), (46, 50)):
        win_means[(lo, hi)].extend(ta[e] for e in range(lo, hi + 1))
    print("   train-loss gap by epoch:", " ".join(f"{e}:{gl[e]:+.3f}" for e in range(3, 21)))
for (lo, hi), vals in win_means.items():
    print(f"mean test gap epochs {lo}-{hi} over seeds: {sum(vals) / len(vals):+.2f}")

print("\nlr 0.05 (round-3 V3 vs round-2 baseline)")
for s in SEEDS:
    a, b = sgd05("V3", s), sgd05("baseline", s)
    gl = [ea["train_loss"] - eb["train_loss"] for ea, eb in zip(a["epochs"], b["epochs"])]
    print(f"s{s}: n epochs {len(gl)} max train-loss gap {max(gl):+.4f} at ep{gl.index(max(gl)) + 1}; final {gl[-1]:+.4f};"
          f" final test gap {100 * (a['final_test']['accuracy'] - b['final_test']['accuracy']):+.2f};"
          f" baseline final train loss {b['epochs'][-1]['train_loss']:.4f}; B4 baseline {epoch(runs[('baseline', s)], 50)['train_loss']:.4f}")
