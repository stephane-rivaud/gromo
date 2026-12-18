"""B6 data quality: completion, rejections, selection records, prechecks, partners, run times.

Run as: python3 b6_quality.py > b6_quality.txt

1. Every B6 run: status, epochs, events, rejected, selected_by, config, commit, GPU, host, time.
2. The selection rule re-applied from line_search_all at every event (drops recomputed,
   eligibility = best_amplitude > 0, argmax with ties to the lowest index).
3. GPU prechecks (seed 0, stop after epoch 2) against the seed-0 full runs: epochs 1-2,
   growth event 0, initial state; ignoring 'seconds' at any depth.
4. Each B6 run against its score partner: epochs 1-2 and event 0 up to the choice (scores,
   losses before growth, TINY's choice); then the first divergence point.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter

from b6_common import (
    LAYER_SHORT, MEMORY_KEYS, MODES, SEEDS, TIMING_KEYS, VARIANTS, b6_path, diff_paths, load,
    partner_path, precheck_path,
)

NEW_GROWTH_KEYS = {"line_search_all", "selection", "channels_after_growth", "gain_floor"}
PRE_CHOICE_GROWTH_KEYS = (
    "first_order_improvements", "parameter_update_decreases", "new_neuron_improvements",
    "loss_before_eval", "loss_before_train",
)


def recompute_selection(record: dict) -> tuple[int | None, list, list]:
    """Re-apply the B6 choice rule to one event's all-candidate search."""
    search = record["line_search_all"]
    mode = record["selection"]["mode"]
    after = search["loss_best_train_installed"] if mode == "train" else search["loss_best_eval"]
    before = search[f"loss_before_{mode}"]
    drops = [None if x is None or not math.isfinite(x) else before - x for x in after]
    eligible = [i for i, (a, d) in enumerate(zip(search["best_amplitude"], drops)) if a > 0 and d is not None]
    if not eligible:
        return None, drops, eligible
    best = max(drops[i] for i in eligible)
    return min(i for i in eligible if drops[i] == best), drops, eligible


def main() -> None:
    """Print every data-quality check."""
    b6 = {(v, s, m): load(b6_path(v, s, m)) for v in VARIANTS for s in SEEDS for m in MODES}
    partner = {(v, s): load(partner_path(v, s)) for v in VARIANTS for s in SEEDS}

    print("B6 data quality")
    print("=" * 110)
    print("\n1. Runs")
    print(f"{'run':50s} {'idx':>4s} {'status':>7s} {'ep':>3s} {'ev':>3s} {'rej':>3s} {'sel_by':>16s} "
          f"{'sha':>8s} {'gpu':>22s} {'host':>10s} {'min':>6s} {'peakGiB':>7s}")
    minutes = []
    selected = Counter()
    for m in MODES:
        for v in VARIANTS:
            for s in SEEDS:
                run = b6[(v, s, m)]
                env, cfg = run["environment"], run["config"]
                growth = run["growth"]
                rej = sum(r["rejected"] for r in growth)
                by = Counter(r["selection"]["selected_by"] for r in growth)
                selected.update(by)
                epochs_ok = [e["epoch"] for e in run["epochs"]] == list(range(1, 51))
                growth_ok = [r["epoch"] for r in growth] == list(range(2, 41, 2))
                cfg_ok = (cfg["select_by"] == f"drop-{m}" and cfg["held_out_search"] and cfg["line_search_all"]
                          and cfg["variant"] == v and cfg["seed"] == s and cfg["optimizer"] == "adam"
                          and cfg["scoring"] == "eval" and cfg["force_layers"] is None
                          and cfg["force_from_run"] is None and cfg["epochs"] == 50
                          and cfg["identity_gain_floor"] is None and not cfg["keep_optimizer_state"])
                peak = max([r["peak_memory_gib"] for r in growth] + [e["peak_memory_gib"] for e in run["epochs"]])
                minutes.append(run["seconds"] / 60)
                print(f"{run['run']:50s} {cfg['followup_index']:>4d} {run['status']:>7s} {len(run['epochs']):>3d} "
                      f"{len(growth):>3d} {rej:>3d} {','.join(f'{k}:{n}' for k, n in by.items()):>16s} "
                      f"{env['gromo_sha'][:8]:>8s} {env['gpu']:>22s} {env['host']:>10s} {run['seconds'] / 60:>6.1f} "
                      f"{peak:>7.2f}  epochs1-50 {epochs_ok} growth@2..40 {growth_ok} config {cfg_ok} "
                      f"rejected_events={run['rejected_events']}")
    print(f"selected_by over the 240 events: {dict(selected)}")
    print(f"run time: {min(minutes):.1f}-{max(minutes):.1f} min, median {statistics.median(minutes):.1f}, "
          f"total {sum(minutes) / 60:.2f} GPU-hours")
    for m in MODES:
        mm = [b6[(v, s, m)]["seconds"] / 60 for v in VARIANTS for s in SEEDS]
        print(f"  drop-{m}: {min(mm):.1f}-{max(mm):.1f} min, total {sum(mm) / 60:.2f} GPU-hours")
    pm = [partner[(v, s)]["seconds"] / 60 for v in VARIANTS for s in SEEDS]
    print(f"  partners (no all-candidate search): {min(pm):.1f}-{max(pm):.1f} min; "
          f"GPUs {sorted({partner[k]['environment']['gpu'] for k in partner})}")
    search_s = [r["line_search_all"]["seconds"] for run in b6.values() for r in run["growth"]]
    growth_s = [r["seconds"] for run in b6.values() for r in run["growth"]]
    print(f"  per event: all-candidate search {statistics.median(search_s):.1f} s median "
          f"(max {max(search_s):.1f}), whole growth event {statistics.median(growth_s):.1f} s median "
          f"(max {max(growth_s):.1f})")

    # ------------------------------------------------------------- 2. selection rule
    print("\n2. Selection rule re-applied at every event (240 events)")
    bad = []
    drops_mismatch = 0
    elig_mismatch = 0
    ineligible_events = 0
    negative_chosen = 0
    agree_free = Counter()
    max_gap = {"eval": 0.0, "train": 0.0}
    for (v, s, m), run in b6.items():
        for event, record in enumerate(run["growth"]):
            chosen, drops, eligible = recompute_selection(record)
            sel = record["selection"]
            if any(not (a == b) for a, b in zip(drops, sel["drops"])):
                drops_mismatch += 1
            if eligible != sel["eligible"]:
                elig_mismatch += 1
            if len(eligible) < 8:
                ineligible_events += 1
            if chosen != record["layer_index"] or record["forced"]:
                bad.append((v, s, m, event, chosen, record["layer_index"], record["forced"]))
            if sel["drops"][record["layer_index"]] < 0:
                negative_chosen += 1
            agree_free[(v, m)] += record["layer_index"] == record["free_choice_index"]
            for mode in ("eval", "train"):
                gap = record["line_search_all"][f"chosen_installed_minus_search_{mode}"]
                max_gap[mode] = max(max_gap[mode], abs(gap))
    print(f"  chosen != recomputed rule, or forced: {len(bad)} {bad}")
    print(f"  recorded drops != recomputed drops (exact): {drops_mismatch}; recorded eligible != recomputed: {elig_mismatch}")
    print(f"  events with at least one candidate at s* = 0 (ineligible): {ineligible_events}")
    print(f"  events whose chosen drop (own mode) is negative: {negative_chosen}")
    print(f"  max |installed - search| of the chosen layer: eval {max_gap['eval']:.2e}, train {max_gap['train']:.2e}")
    print("  events where the drop choice equals TINY's free choice (of 60 per variant and mode): "
          + ", ".join(f"{v} drop-{m}: {n}" for (v, m), n in sorted(agree_free.items())))

    # ------------------------------------------------------------- 3. prechecks
    print("\n3. GPU prechecks (stop after epoch 2) against the seed-0 full runs")
    for v in VARIANTS:
        for m in MODES:
            check = load(precheck_path(v, m))
            full = b6[(v, 0, m)]
            diffs = []
            diffs += diff_paths(check["epochs"][:2], full["epochs"][:2], "epochs[0:2]", TIMING_KEYS)
            diffs += diff_paths(check["growth"][:1], full["growth"][:1], "growth[0:1]", TIMING_KEYS)
            for key in ("initial_parameters", "initial_test", "force_source", "forced_layers"):
                diffs += diff_paths(check[key], full[key], key)
            memory = [d for d in diffs if any(k in d for k in MEMORY_KEYS)]
            other = [d for d in diffs if d not in memory]
            cfg = diff_paths(check["config"], full["config"], "config")
            env = diff_paths(check["environment"], full["environment"], "environment")
            print(f"  {check['run']}: {len(check['epochs'])} epochs, {len(check['growth'])} event(s), "
                  f"status {check['status']}, sha {check['environment']['gromo_sha'][:8]} vs full "
                  f"{full['environment']['gromo_sha'][:8]}, gpu {check['environment']['gpu']}")
            print(f"    differences in epochs 1-2 + event 0 + initial state, ignoring 'seconds': "
                  f"{len(other)} non-memory {other[:5]}, {len(memory)} memory {memory[:4]}")
            print(f"    config differences: {cfg}")
            print(f"    environment differences: {env}")
            g0 = full["growth"][0]
            print(f"    event 0: grew {LAYER_SHORT[g0['layer_index']]}, TINY {LAYER_SHORT[g0['free_choice_index']]}")

    # ------------------------------------------------------------- 4. partners
    print("\n4. B6 runs against their score partners (partners: commit "
          f"{sorted({p['environment']['gromo_sha'][:8] for p in partner.values()})}, no all-candidate search)")
    skip_epoch = TIMING_KEYS | MEMORY_KEYS
    for m in MODES:
        for v in VARIANTS:
            for s in SEEDS:
                run, ref = b6[(v, s, m)], partner[(v, s)]
                # epochs 1-2 on their common keys, except the choice-dependent parameters_after_growth
                epoch_diffs = []
                for index in (0, 1):
                    a = {k: x for k, x in run["epochs"][index].items() if k in ref["epochs"][index]}
                    b = {k: x for k, x in ref["epochs"][index].items() if k in run["epochs"][index]}
                    epoch_diffs += diff_paths(a, b, f"epoch{index + 1}", skip_epoch | {"parameters_after_growth"}, True)
                mem = []
                for index in (0, 1):
                    for key in sorted(MEMORY_KEYS):
                        if run["epochs"][index][key] != ref["epochs"][index][key]:
                            mem.append(f"epoch{index + 1}.{key}")
                g, gr = run["growth"][0], ref["growth"][0]
                pre = []
                for key in PRE_CHOICE_GROWTH_KEYS:
                    pre += diff_paths(g[key], gr[key], f"growth0.{key}")
                tiny_same = g["free_choice_index"] == gr["layer_index"] == gr["free_choice_index"]
                same_choice = g["layer_index"] == gr["layer_index"]
                # first divergence, walking epochs and events in order on common keys
                first = None
                events = 0
                for index in range(50):
                    ea, eb = run["epochs"][index], ref["epochs"][index]
                    a = {k: x for k, x in ea.items() if k in eb}
                    b = {k: x for k, x in eb.items() if k in ea}
                    d = diff_paths(a, b, f"epoch{index + 1}", skip_epoch | {"parameters_after_growth"}, True)
                    if d:
                        first = d[0]
                        break
                    growth_here = [r for r in run["growth"] if r["epoch"] == index + 1]
                    if growth_here:
                        ga = growth_here[0]
                        gb = [r for r in ref["growth"] if r["epoch"] == index + 1][0]
                        a = {k: x for k, x in ga.items() if k in gb and k not in NEW_GROWTH_KEYS}
                        b = {k: x for k, x in gb.items() if k in ga and k not in NEW_GROWTH_KEYS}
                        d = diff_paths(a, b, f"growth{events}", skip_epoch, True)
                        if d:
                            layer = [x for x in d if ".layer_index" in x]
                            first = layer[0] if layer else d[0]
                            pre_div = []
                            for key in PRE_CHOICE_GROWTH_KEYS + ("free_choice_index",):
                                pre_div += diff_paths(ga[key], gb[key], f"growth{events}.{key}")
                            first += f" (pre-choice diffs at that event: {len(pre_div)} {pre_div[:3]})"
                            break
                        events += 1
                    d = diff_paths(ea.get("parameters_after_growth"), eb.get("parameters_after_growth"),
                                   f"epoch{index + 1}.parameters_after_growth")
                    if d:
                        first = d[0]
                        break
                print(f"  {v:8s} drop-{m:5s} seed {s}: epochs 1-2 diffs {len(epoch_diffs)} {epoch_diffs[:3]}; "
                      f"memory keys differing {mem}; event-0 pre-choice diffs {len(pre)} {pre[:3]}; "
                      f"TINY choice = partner's ({LAYER_SHORT[gr['layer_index']]}): {tiny_same}; "
                      f"same event-0 layer as partner: {same_choice} "
                      f"({LAYER_SHORT[g['layer_index']]} vs {LAYER_SHORT[gr['layer_index']]}); "
                      f"identical events before first divergence: {events}; first divergence: {first}")


if __name__ == "__main__":
    main()
