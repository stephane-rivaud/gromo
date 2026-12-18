"""Verify rule-C1..C5: pre-registered rule, finals, sequences, references, lr effect."""
from __future__ import annotations

from collections import Counter

from vcommon import NAMES, SEEDS, adam, b4, mean_sd, seq, sgd05, stage0_events

print("=== C1/C2: B4 runs ===")
runs = {(v, s): b4(v, s) for v in ("V3", "baseline") for s in SEEDS}
for (v, s), r in runs.items():
    g = r["growth"]
    rej = sum(1 for e in g if e.get("rejected"))
    forced = sum(1 for e in g if e.get("forced"))
    eq = all(e["layer_index"] == e["free_choice_index"] for e in g)
    last = r["epochs"][-1]
    print(f"{v:8s} s{s}: status={r['status']} sha={r['environment']['gromo_sha'][:8]} idx={r['config']['followup_index']}"
          f" n_events={len(g)} rejected={rej} rejected_events={r['rejected_events']} forced={forced} li==free:{eq}"
          f" final_acc={r['final_test']['accuracy']} ep50_acc={last['test_accuracy']} epoch={last['epoch']}"
          f" params={r['final_parameters']} ep50_params={last['parameters']}"
          f" lr={r['config']['sgd_lr']} wd={r['config']['weight_decay']} epochs={r['config']['epochs']}"
          f" added={sorted(set(e['added_neurons'] for e in g))}")

print("\nstage-0 events, gap and verdicts")
gaps = []
for s in SEEDS:
    v3, bl = runs[("V3", s)], runs[("baseline", s)]
    e3, eb = stage0_events(v3), stage0_events(bl)
    gap = 100 * (v3["final_test"]["accuracy"] - bl["final_test"]["accuracy"])
    gaps.append(gap)
    place = len(e3) >= 6 and len(eb) <= 3
    accok = gap <= -1.5
    print(f"s{s}: V3 {len(e3)} {e3} | baseline {len(eb)} {eb} | V3>=6 {len(e3) >= 6} bl<=3 {len(eb) <= 3}"
          f" placement {place} | gap {gap:+.4f} acc-half {accok} | both {place and accok}")
m, sd = mean_sd(gaps)
print(f"mean gap {m:+.4f} sd {sd:.4f}")
for v in ("V3", "baseline"):
    accs = [100 * runs[(v, s)]["final_test"]["accuracy"] for s in SEEDS]
    print(v, [f"{a:.2f}" for a in accs], "mean %.4f sd %.4f" % mean_sd(accs))

print("\n=== C3: sequences ===")
for (v, s), r in runs.items():
    sq = seq(r)
    c = Counter(int(ch) for ch in sq)
    print(f"{v:8s} s{s}: {sq} counts {{{', '.join(f'{NAMES[k]}:{n}' for k, n in sorted(c.items()))}}}")
for s in SEEDS:
    a, b = seq(runs[("V3", s)]), seq(runs[("baseline", s)])
    same = sum(1 for x, y in zip(a, b) if x == y)
    first_diff = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    e3 = stage0_events(runs[("V3", s)])
    s2b1 = a.index("6")
    print(f"s{s}: same layer at {same}/20 events, first diff event {first_diff}, last stage-0 V3 event {max(e3)},"
          f" V3 first S2B1 event {s2b1}, baseline first S2B1 event {b.index('6')}")
    # check "V3 seq = baseline with extra stage-0 regrowths inserted before S2B1"
    stripped = a.replace("0", "").replace("4", "")
    base_stripped = b.replace("0", "").replace("4", "")
    print(f"   V3 without stage0: {stripped} (len {len(stripped)}); baseline without stage0: {base_stripped}")

print("\n=== C4: references ===")
for label, fn in (("SGD lr0.05", sgd05), ("Adam", adam)):
    gl = []
    for s in SEEDS:
        v3, bl = fn("V3", s), fn("baseline", s)
        gap = 100 * (v3["final_test"]["accuracy"] - bl["final_test"]["accuracy"])
        gl.append(gap)
        print(f"{label} s{s}: V3 idx {v3['config'].get('followup_index')} lr {v3['config'].get('sgd_lr')}/{v3['config'].get('adam_lr')}"
              f" status {v3['status']} seq {seq(v3)} stage0 {len(stage0_events(v3))} final {v3['final_test']['accuracy']}"
              f" | baseline idx {bl['config'].get('followup_index')} status {bl['status']} seq {seq(bl)} stage0 {len(stage0_events(bl))}"
              f" final {bl['final_test']['accuracy']} | gap {gap:+.4f}"
              f" | rej V3 {sum(1 for e in v3['growth'] if e.get('rejected'))} bl {sum(1 for e in bl['growth'] if e.get('rejected'))}"
              f" forced V3 {sum(1 for e in v3['growth'] if e.get('forced'))} bl {sum(1 for e in bl['growth'] if e.get('forced'))}")
    print(f"{label} mean gap %.4f sd %.4f" % mean_sd(gl))

print("\n=== C5: B4 - lr0.05 same arm/seed ===")
for v in ("V3", "baseline"):
    diffs = []
    for s in SEEDS:
        a = 100 * runs[(v, s)]["final_test"]["accuracy"]
        b = 100 * sgd05(v, s)["final_test"]["accuracy"]
        diffs.append(a - b)
        print(f"{v} s{s}: B4 {a:.2f} lr0.05 {b:.2f} diff {a - b:+.4f}")
    print(f"{v} mean diff %.4f" % mean_sd(diffs)[0])
