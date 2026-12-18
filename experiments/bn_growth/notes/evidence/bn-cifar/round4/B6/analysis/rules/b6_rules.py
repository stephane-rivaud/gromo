"""B6: apply the fixed rules (stage 0, accuracy, capacity) to the 12 drop-selected runs.

Run as: python3 b6_rules.py > b6_rules.txt

Runs:
- B6: round4/B6/runs/resnet18_adam_{V3,baseline}_eval_seed{0,1,2}_lsall_seldrop-{train,eval}.json
- partners (score selection): followup/results/resnet18_adam_{V3,baseline}_eval_seed{s}.json
- gain-1 score-selected reference: round3/results/resnet18_adam_V3_eval_seed{s}_gf1.json

Stage-0 event: an event (0-19) whose grown layer_index is 0 or 4. Rejected events are
counted separately (there are none if the data-quality line says so).
"""

from __future__ import annotations

from b6_common import (
    COST, LAYER_SHORT, MODES, SEEDS, STAGE0, VARIANTS, accuracy, b6_path, channels_per_layer,
    channels_per_stage, gf1_path, load, mean_sd, parameters_per_stage, partner_path, stage0_count,
)


def describe(run: dict) -> str:
    """Layer sequence of a run, e.g. 'S3B0 S2B1 ...', with R for rejected events."""
    return " ".join(
        LAYER_SHORT[r["layer_index"]] + ("(R)" if r["rejected"] else "") for r in run["growth"]
    )


def check_parameters(run: dict, label: str) -> list[str]:
    """Check initial + sum(channels x cost) == final, and every event's increment."""
    problems = []
    previous = None
    epochs = {e["epoch"]: e for e in run["epochs"]}
    for event, record in enumerate(run["growth"]):
        before = epochs[record["epoch"]]["parameters"]
        expected = 0 if record["rejected"] else COST[record["layer_index"]] * int(record["added_neurons"])
        if record["parameters"] - before != expected:
            problems.append(f"{label} event {event}: increment {record['parameters'] - before} != {expected}")
        previous = record["parameters"]
    total = run["initial_parameters"] + sum(
        c * COST[i] for i, c in enumerate(channels_per_layer(run))
    )
    if total != run["final_parameters"]:
        problems.append(f"{label}: initial + channels x cost = {total} != final {run['final_parameters']}")
    if previous is not None and previous != run["final_parameters"]:
        problems.append(f"{label}: last growth parameters {previous} != final {run['final_parameters']}")
    return problems


def main() -> None:
    """Print every table and verdict."""
    b6 = {(v, s, m): load(b6_path(v, s, m)) for v in VARIANTS for s in SEEDS for m in MODES}
    partner = {(v, s): load(partner_path(v, s)) for v in VARIANTS for s in SEEDS}
    gf1 = {s: load(gf1_path(s)) for s in SEEDS}

    print("B6 rules: stage 0, accuracy, capacity")
    print("=" * 100)

    # ------------------------------------------------------------- parameter accounting
    problems = []
    for key, run in b6.items():
        problems += check_parameters(run, f"B6 {key}")
    for key, run in partner.items():
        problems += check_parameters(run, f"partner {key}")
    for key, run in gf1.items():
        problems += check_parameters(run, f"gf1 seed {key}")
    print(f"Parameter accounting (21 runs; per-event increment = cost x channels, final = initial + sum): "
          f"{'OK' if not problems else problems}")
    initial = {run["initial_parameters"] for run in list(b6.values()) + list(partner.values()) + list(gf1.values())}
    print(f"initial_parameters over the 21 runs: {sorted(initial)}")

    # ------------------------------------------------------------- (1) stage 0
    print("\n(1) STAGE 0: counts over events 0-19 and 4-19 (layer_index in {0,4}), stage-0 channels, event-0 choice")
    print("-" * 100)
    header = f"{'run':44s} {'idx':>4s} {'st0 0-19':>8s} {'st0 4-19':>8s} {'st0 ch':>6s} {'rej':>3s} {'ev0':>5s} {'ev0 TINY':>8s}"
    print(header)

    def row(label: str, run: dict) -> None:
        g0 = run["growth"][0]
        print(f"{label:44s} {run['config']['followup_index']:>4d} {stage0_count(run):>8d} "
              f"{stage0_count(run, 4, 19):>8d} {channels_per_stage(run)[0]:>6d} "
              f"{sum(r['rejected'] for r in run['growth']):>3d} {LAYER_SHORT[g0['layer_index']]:>5s} "
              f"{LAYER_SHORT[g0['free_choice_index']]:>8s}")

    for m in MODES:
        for v in VARIANTS:
            for s in SEEDS:
                row(f"{v}-by-drop-{m} seed {s}", b6[(v, s, m)])
    for v in VARIANTS:
        for s in SEEDS:
            row(f"{v} (score partner) seed {s}", partner[(v, s)])
    for s in SEEDS:
        row(f"gf1 (score, gain 1) seed {s}", gf1[s])

    print("\nLayer sequences (events 0-19):")
    for m in MODES:
        for v in VARIANTS:
            for s in SEEDS:
                print(f"  {v:8s} drop-{m:5s} seed {s}: {describe(b6[(v, s, m)])}")
    for v in VARIANTS:
        for s in SEEDS:
            print(f"  {v:8s} score      seed {s}: {describe(partner[(v, s)])}")
    for s in SEEDS:
        print(f"  gf1      score      seed {s}: {describe(gf1[s])}")

    print("\nPlan rule (part 1): V3-by-drop grows stage 0 at <= 3 events (0-19) in each seed -> 'lock-in is a selection artefact'")
    for m in MODES:
        counts = [stage0_count(b6[("V3", s, m)]) for s in SEEDS]
        passed = [c <= 3 for c in counts]
        verdict = "HOLDS" if all(passed) else "DOES NOT HOLD"
        print(f"  drop-{m}: V3-by-drop stage-0 counts {counts}; <= 3 in {sum(passed)} of 3 seeds -> {verdict}")

    print("\nComparator reading (governs), events 0-19, per seed:")
    print("  artefact-seed: V3d <= Bd + 2; survives-seed: V3d >= 6 and V3d >= Bd + 4")
    for first, label in ((0, "events 0-19 (governing)"), (4, "events 4-19 (reported only)")):
        print(f"  -- {label}")
        for m in MODES:
            parts = []
            artefact = survives = 0
            for s in SEEDS:
                v3d = stage0_count(b6[("V3", s, m)], first, 19)
                bd = stage0_count(b6[("baseline", s, m)], first, 19)
                a = v3d <= bd + 2
                u = v3d >= 6 and v3d >= bd + 4
                artefact += a
                survives += u
                parts.append(f"seed {s}: V3d {v3d}, Bd {bd}, V3d-Bd {v3d - bd:+d} "
                             f"({'artefact' if a else ('survives' if u else 'neither')})")
            if artefact == 3:
                verdict = "SELECTION ARTEFACT"
            elif survives == 3:
                verdict = "LOCK-IN SURVIVES DROP SELECTION"
            else:
                verdict = "PARTIAL"
            print(f"    drop-{m}: " + "; ".join(parts) + f" -> artefact {artefact}/3, survives {survives}/3 -> {verdict}")

    # ------------------------------------------------------------- (2) accuracy
    print("\n(2) ACCURACY: final test accuracy (%) and contrasts (pt); mean +- sample SD over seeds 0-2")
    print("-" * 100)
    for m in MODES:
        for v in VARIANTS:
            values = [accuracy(b6[(v, s, m)]) for s in SEEDS]
            print(f"  {v:8s}-by-drop-{m:5s}: " + " / ".join(f"{x:.2f}" for x in values))
    for v in VARIANTS:
        values = [accuracy(partner[(v, s)]) for s in SEEDS]
        print(f"  {v:8s} score partner : " + " / ".join(f"{x:.2f}" for x in values))
    print("  gf1 score (idx 60-62)  : " + " / ".join(f"{accuracy(gf1[s]):.2f}" for s in SEEDS))

    def contrast(label: str, values: list[float]) -> None:
        mean, sd = mean_sd(values)
        signs = {(x > 0) - (x < 0) for x in values}
        print(f"  {label:52s} " + " / ".join(f"{x:+.2f}" for x in values)
              + f"  mean {mean:+.2f} +- {sd:.2f}  same sign: {len(signs) == 1 and 0 not in signs}")

    print()
    for m in MODES:
        contrast(f"baseline-by-drop-{m} - baseline (score)",
                 [accuracy(b6[("baseline", s, m)]) - accuracy(partner[("baseline", s)]) for s in SEEDS])
        contrast(f"V3-by-drop-{m} - V3 (score)",
                 [accuracy(b6[("V3", s, m)]) - accuracy(partner[("V3", s)]) for s in SEEDS])
        contrast(f"V3-by-drop-{m} - baseline-by-drop-{m}",
                 [accuracy(b6[("V3", s, m)]) - accuracy(b6[("baseline", s, m)]) for s in SEEDS])
        contrast(f"V3-by-drop-{m} - gf1 (score)",
                 [accuracy(b6[("V3", s, m)]) - accuracy(gf1[s]) for s in SEEDS])
        contrast(f"baseline-by-drop-{m} - gf1 (score)",
                 [accuracy(b6[("baseline", s, m)]) - accuracy(gf1[s]) for s in SEEDS])
        contrast(f"(V3d-Bd)[{m}] - (V3-B)[score]",
                 [(accuracy(b6[("V3", s, m)]) - accuracy(b6[("baseline", s, m)]))
                  - (accuracy(partner[("V3", s)]) - accuracy(partner[("baseline", s)])) for s in SEEDS])
        print()
    contrast("V3 - baseline (score partners)",
             [accuracy(partner[("V3", s)]) - accuracy(partner[("baseline", s)]) for s in SEEDS])
    contrast("gf1 - baseline (score)", [accuracy(gf1[s]) - accuracy(partner[("baseline", s)]) for s in SEEDS])
    contrast("gf1 - V3 (score)", [accuracy(gf1[s]) - accuracy(partner[("V3", s)]) for s in SEEDS])
    contrast("drop-train - drop-eval, V3", [accuracy(b6[("V3", s, "train")]) - accuracy(b6[("V3", s, "eval")]) for s in SEEDS])
    contrast("drop-train - drop-eval, baseline",
             [accuracy(b6[("baseline", s, "train")]) - accuracy(b6[("baseline", s, "eval")]) for s in SEEDS])

    print("\nPlan rule (part 2): selection matters on the default path if |mean(baseline-by-drop - baseline)| >= 1 pt "
          "with the same sign in 3 of 3 seeds")
    for m in MODES:
        values = [accuracy(b6[("baseline", s, m)]) - accuracy(partner[("baseline", s)]) for s in SEEDS]
        mean, _ = mean_sd(values)
        signs = {(x > 0) - (x < 0) for x in values}
        same = len(signs) == 1 and 0 not in signs
        verdict = "HOLDS" if abs(mean) >= 1 and same else "DOES NOT HOLD"
        print(f"  drop-{m}: mean {mean:+.2f} pt, same sign {same} -> {verdict}")

    # ------------------------------------------------------------- (3) capacity
    print("\n(3) CAPACITY: final parameters against the score partner; 15% rule per contrast")
    print("-" * 100)
    for m in MODES:
        for v in VARIANTS:
            ratios = []
            for s in SEEDS:
                run, ref = b6[(v, s, m)], partner[(v, s)]
                ratio = run["final_parameters"] / ref["final_parameters"] - 1
                ratios.append(ratio)
                print(f"  {v:8s}-by-drop-{m:5s} seed {s}: {run['final_parameters']:>9,d} vs partner "
                      f"{ref['final_parameters']:>9,d}  ({100 * ratio:+.1f}%)")
            over = [abs(r) > 0.15 for r in ratios]
            label = "SELECTION CHANGES CAPACITY" if any(over) else "selection quality (within 15%)"
            print(f"    -> contrast {v}-by-drop-{m} vs {v}: >15% in {sum(over)} of 3 seeds -> {label}")
    print("\n  Same-mode V3-by-drop against baseline-by-drop (not a partner contrast; for reading V3d - Bd):")
    for m in MODES:
        for s in SEEDS:
            a, b = b6[("V3", s, m)]["final_parameters"], b6[("baseline", s, m)]["final_parameters"]
            print(f"    drop-{m} seed {s}: V3d {a:,d} vs Bd {b:,d} ({100 * (a / b - 1):+.1f}%)")
    print("  Score partners V3 against baseline and gf1 against baseline:")
    for s in SEEDS:
        a, b, c = partner[("V3", s)]["final_parameters"], partner[("baseline", s)]["final_parameters"], gf1[s]["final_parameters"]
        print(f"    seed {s}: V3 {a:,d}, baseline {b:,d}, gf1 {c:,d}; V3/B {100 * (a / b - 1):+.1f}%, gf1/B {100 * (c / b - 1):+.1f}%")

    print("\n  Channels and added parameters per stage (S0, S1, S2, S3), non-rejected events:")
    print(f"  {'run':40s} {'ch S0':>6s} {'ch S1':>6s} {'ch S2':>6s} {'ch S3':>6s} {'tot ch':>6s} "
          f"{'par S0':>9s} {'par S1':>9s} {'par S2':>9s} {'par S3':>9s} {'final':>10s}")

    def cap_row(label: str, run: dict) -> None:
        ch = channels_per_stage(run)
        par = parameters_per_stage(run)
        print(f"  {label:40s} " + " ".join(f"{c:>6d}" for c in ch) + f" {sum(ch):>6d} "
              + " ".join(f"{p:>9,d}" for p in par) + f" {run['final_parameters']:>10,d}")

    for s in SEEDS:
        for v in VARIANTS:
            for m in MODES:
                cap_row(f"{v}-by-drop-{m} seed {s}", b6[(v, s, m)])
            cap_row(f"{v} score seed {s}", partner[(v, s)])
        cap_row(f"gf1 score seed {s}", gf1[s])
    print("\n  Channels per layer (S0B0 S1B0 S2B0 S3B0 S0B1 S1B1 S2B1 S3B1):")
    for s in SEEDS:
        for v in VARIANTS:
            for m in MODES:
                print(f"  {v + '-by-drop-' + m + ' seed ' + str(s):40s} {channels_per_layer(b6[(v, s, m)])}")
            print(f"  {v + ' score seed ' + str(s):40s} {channels_per_layer(partner[(v, s)])}")


if __name__ == "__main__":
    main()
