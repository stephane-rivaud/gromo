"""Independent verification of round-4 question 2 (kill mechanism), probes A3.

Reads only the JSON files. Prints every number a verdict rests on, with its
run and event. Written without reading the analyst's q2.py.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

EVIDENCE = Path("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar")
STAGE_A = EVIDENCE / "round4" / "stageA"
ROUND3 = EVIDENCE / "round3" / "results"
SEEDS = (0, 1, 2)
DEAD_THRESHOLD = 0.5


def load(path: Path) -> dict[str, Any] | None:
    """Load a run JSON, or None when it is missing."""
    if not path.exists():
        print(f"MISSING: {path}")
        return None
    with path.open() as handle:
        return json.load(handle)


def arms() -> list[tuple[str, str, int, str, str]]:
    """(arm, kind, seed, run name, twin name or '') for the 12 probes."""
    rows = []
    for seed in SEEDS:
        rows.append(("adam_keep", "ctrl", seed, f"resnet18_adam_V3_eval_seed{seed}_keepopt_forced_lsall_stop8",
                     f"resnet18_adam_V3_eval_seed{seed}_keepopt_replay-V3"))
        rows.append(("adam_keep", "prot", seed, f"resnet18_adam_V3_eval_seed{seed}_keepopt_prot0.05_forced_lsall_stop8", ""))
        rows.append(("sgd", "ctrl", seed, f"resnet18_sgd_V3_eval_seed{seed}_forced_lsall_stop8",
                     f"resnet18_sgd_V3_eval_seed{seed}_replay-adam-V3"))
        rows.append(("sgd", "prot", seed, f"resnet18_sgd_V3_eval_seed{seed}_prot0.05_forced_lsall_stop8", ""))
    return rows


def epoch_record(run: dict[str, Any], epoch: int) -> dict[str, Any] | None:
    """The end-of-epoch record of ``epoch`` (1-based)."""
    matches = [record for record in run["epochs"] if record["epoch"] == epoch]
    return matches[0] if len(matches) == 1 else None


def channel_entry(entries: list[dict[str, Any]], event: int) -> dict[str, Any] | None:
    """The tracked-channel entry of ``event``."""
    matches = [entry for entry in entries if entry.get("event") == event]
    return matches[0] if len(matches) == 1 else None


def deep_equal(a: Any, b: Any, path: str, differences: list[str], only_common: bool = True) -> None:
    """Record differences between two JSON values (keys present in both only)."""
    if isinstance(a, dict) and isinstance(b, dict):
        keys = set(a) & set(b) if only_common else set(a) | set(b)
        for key in sorted(keys):
            if key in ("seconds", "peak_memory_gib", "peak_memory_train_gib"):
                continue
            deep_equal(a.get(key), b.get(key), f"{path}.{key}", differences, only_common)
        return
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            differences.append(f"{path}: length {len(a)} vs {len(b)}")
            return
        for index, (x, y) in enumerate(zip(a, b)):
            deep_equal(x, y, f"{path}[{index}]", differences, only_common)
        return
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return
    if a != b:
        differences.append(f"{path}: {a!r} vs {b!r}")


def main() -> None:
    """Recompute every question-2 number."""
    runs: dict[str, dict[str, Any]] = {}
    twins: dict[str, dict[str, Any]] = {}
    table = []
    for arm, kind, seed, name, twin_name in arms():
        run = load(STAGE_A / f"{name}.json")
        if run is None:
            continue
        runs[name] = run
        if twin_name:
            twin = load(ROUND3 / f"{twin_name}.json")
            if twin is not None:
                twins[name] = twin
        config = run["config"]
        assert config["seed"] == seed, (name, config["seed"])
        assert config["force_layers"] == "0,0,0,0", name
        assert config["stop_after_epoch"] == 8, name
        expected_prot = 0.05 if kind == "prot" else None
        assert config["protect_regrowth_fanout"] == expected_prot, name
        assert config["keep_optimizer_state"] == (arm == "adam_keep"), name
        assert config["optimizer"] == ("adam" if arm == "adam_keep" else "sgd"), name
        print(f"\n=== {arm} {kind} seed {seed}: {name} status={run['status']} epochs={[e['epoch'] for e in run['epochs']]} growth events={len(run['growth'])}")
        for k, growth in enumerate(run["growth"]):
            print(f"  growth[{k}] epoch={growth['epoch']} layer={growth['layer_index']} added={growth['added_neurons']} "
                  f"range={growth.get('channel_range')} s*={growth['amplitude']} rejected={growth['rejected']} identity_init={growth['identity_init']}")
        row: dict[str, Any] = {"arm": arm, "kind": kind, "seed": seed, "name": name}
        points = {
            "ep6": channel_entry(epoch_record(run, 6)["channels"], 1),
            "g2": channel_entry(run["growth"][2]["channels_after_growth"], 1),
            "ep7": channel_entry(epoch_record(run, 7)["channels"], 1),
            "ep8": channel_entry(epoch_record(run, 8)["channels"], 1),
            "g3": channel_entry(run["growth"][3]["channels_after_growth"], 1),
        }
        for point, entry in points.items():
            row[point] = entry
            print(f"  event1 @{point}: range=[{entry['start']},{entry['end']}) width={entry['width']} gain={entry['gain_new']:.6g} "
                  f"eval_gain={entry['eval_gain_new']:.6g} fan_out={entry['fan_out_new']:.6g} dead={entry['dead_fraction_new']:.4f} "
                  f"beta/|g|={entry['bias_over_gain_new']:.4g}")
        # Event 1 range should be the same in all points and equal growth[1].channel_range
        ranges = {(entry["start"], entry["end"]) for entry in points.values()}
        assert ranges == {tuple(run["growth"][1]["channel_range"])}, (name, ranges, run["growth"][1]["channel_range"])
        growth2 = run["growth"][2]
        growth3 = run["growth"][3]
        row["s2"] = growth2["amplitude"]
        row["s3"] = growth3["amplitude"]
        row["growth"] = run["growth"]
        row["epochs"] = {record["epoch"]: record for record in run["epochs"]}
        table.append(row)

    print("\n\n##### (a) fan-out jump at event 2, controls (record epoch 6 -> right after event 2) #####")
    a_count = 0
    for row in table:
        if row["kind"] != "ctrl":
            continue
        before = row["ep6"]["fan_out_new"]
        after = row["g2"]["fan_out_new"]
        jump = after / before
        gain = row["ep6"]["gain_new"]
        scale = row["s2"] ** 2 / gain
        a_count += jump >= 5
        print(f"{row['arm']:9s} seed {row['seed']}: fan_out ep6={before:.5g} -> g2={after:.5g} jump=x{jump:.4g} s*={row['s2']} "
              f"|g|ep6={gain:.5g} s*^2/|g|={scale:.4g} jump/(s*^2/|g|)={jump / scale:.4g} after/s*^2={after / row['s2'] ** 2:.4g}")
    print(f"(a) controls with jump >= x5: {a_count} of 6 -> {'HOLDS' if a_count >= 5 else 'FAILS'}")

    print("\n##### protected arms: event-2 state before the restore (channels_before_protection) #####")
    for row in table:
        if row["kind"] != "prot":
            continue
        protection = row["growth"][2]["protection"]
        before = channel_entry(protection["channels_before_protection"], 1)
        control = next(r for r in table if r["kind"] == "ctrl" and r["arm"] == row["arm"] and r["seed"] == row["seed"])
        same = before == control["g2"]
        print(f"{row['arm']:9s} seed {row['seed']}: before-restore fan_out={before['fan_out_new']:.5g} "
              f"(control g2 {control['g2']['fan_out_new']:.5g}; identical dict: {same}) jump x{before['fan_out_new'] / row['ep6']['fan_out_new']:.4g} "
              f"column_change_ratio median={protection['column_change_ratio_median']:.4g} max={protection['column_change_ratio_max']:.4g}")

    print("\n##### dead fractions of event 1 (dead = dead_fraction_new >= 0.5) #####")
    dead_ep8 = {"ctrl": 0, "prot": 0}
    for row in table:
        fractions = {point: row[point]["dead_fraction_new"] for point in ("ep6", "g2", "ep7", "ep8", "g3")}
        dead_ep8[row["kind"]] += fractions["ep8"] >= DEAD_THRESHOLD
        print(f"{row['arm']:9s} {row['kind']} seed {row['seed']}: " + " ".join(f"{k}={v:.4f}" for k, v in fractions.items()))
    print(f"dead at epoch 8: controls {dead_ep8['ctrl']} of 6, protected {dead_ep8['prot']} of 6")
    control_fractions = sorted(row["ep8"]["dead_fraction_new"] for row in table if row["kind"] == "ctrl")
    prot_fractions = sorted(row["ep8"]["dead_fraction_new"] for row in table if row["kind"] == "prot")
    print(f"control ep8 fractions sorted: {control_fractions}; protected: {prot_fractions}")
    verdict_b = "HOLDS" if dead_ep8["prot"] <= 1 else ("PARTIAL" if dead_ep8["prot"] <= 4 else "FAILS")
    print(f"(b) protected dead at epoch 8: {dead_ep8['prot']} -> {verdict_b}")

    print("\n##### twins: controls vs round-3 twins, epochs 1-8 and growth 0-3, common keys #####")
    for row in table:
        if row["kind"] != "ctrl":
            continue
        twin = twins.get(row["name"])
        if twin is None:
            print(f"{row['name']}: twin MISSING")
            continue
        run = runs[row["name"]]
        differences: list[str] = []
        for epoch in range(1, 9):
            deep_equal(epoch_record(run, epoch), epoch_record(twin, epoch), f"epoch{epoch}", differences)
        for k in range(4):
            g_run = {key: value for key, value in run["growth"][k].items() if key != "channels_after_growth"}
            deep_equal(g_run, twin["growth"][k], f"growth{k}", differences)
        twin_ep8 = channel_entry(epoch_record(twin, 8)["channels"], 1)
        twin_ep7 = channel_entry(epoch_record(twin, 7)["channels"], 1)
        twin_ep6 = channel_entry(epoch_record(twin, 6)["channels"], 1)
        print(f"{row['name']}: {len(differences)} differences {differences[:5]}; twin event1 dead ep8={twin_ep8['dead_fraction_new']:.4f} "
              f"twin ep7/ep6 fan-out = x{twin_ep7['fan_out_new'] / twin_ep6['fan_out_new']:.4g}")

    print("\n##### protected vs control equality through epoch 6 and event-2 search #####")
    for row in table:
        if row["kind"] != "prot":
            continue
        control_name = next(r["name"] for r in table if r["kind"] == "ctrl" and r["arm"] == row["arm"] and r["seed"] == row["seed"])
        prot_run, control_run = runs[row["name"]], runs[control_name]
        differences: list[str] = []
        for epoch in range(1, 7):
            deep_equal(epoch_record(prot_run, epoch), epoch_record(control_run, epoch), f"epoch{epoch}", differences)
        for k in range(2):
            deep_equal(prot_run["growth"][k], control_run["growth"][k], f"growth{k}", differences)
        g2p, g2c = prot_run["growth"][2], control_run["growth"][2]
        for key in ("first_order_improvements", "line_search", "amplitude", "loss_before_eval", "loss_before_train",
                    "loss_scored_eval", "loss_scored_train", "added_neurons", "line_search_all"):
            deep_equal(g2p[key], g2c[key], f"growth2.{key}", differences)
        diff_inst = {m: g2p[f"loss_installed_{m}"] - g2c[f"loss_installed_{m}"] for m in ("eval", "train")}
        unprot_vs_ctrl = {m: g2p["protection"][f"loss_unprotected_{m}"] - g2c[f"loss_installed_{m}"] for m in ("eval", "train")}
        print(f"{row['name']} vs control: {len(differences)} differences {differences[:4]}; "
              f"growth[1].protection={prot_run['growth'][1].get('protection')}; "
              f"loss_unprotected - control installed: {unprot_vs_ctrl}")

    print("\n##### protection records and loss given up (events 2 and 3) #####")
    for row in table:
        if row["kind"] != "prot":
            continue
        for k in (1, 2, 3):
            growth = row["growth"][k]
            protection = growth.get("protection")
            if protection is None:
                print(f"{row['arm']} seed {row['seed']} event {k}: no protection record")
                continue
            text = f"{row['arm']:9s} seed {row['seed']} event {k}: s*={growth['amplitude']} added={growth['added_neurons']} protected={protection['protected_channels']} events={protection['protected_events']}"
            if "loss_unprotected_eval" in protection:
                for mode in ("eval", "train"):
                    given_up = growth[f"loss_installed_{mode}"] - protection[f"loss_unprotected_{mode}"]
                    scored = growth[f"loss_before_{mode}"] - growth[f"loss_scored_{mode}"]
                    unprot_drop = growth[f"loss_before_{mode}"] - protection[f"loss_unprotected_{mode}"]
                    ratio = given_up / scored if scored != 0 else float("nan")
                    flag = " >HALF" if ratio > 0.5 else ""
                    text += (f"\n     {mode}: before={growth[f'loss_before_{mode}']:.6f} scored={growth[f'loss_scored_{mode}']:.6f} "
                             f"unprot={protection[f'loss_unprotected_{mode}']:.6f} installed={growth[f'loss_installed_{mode}']:.6f} "
                             f"given_up={given_up:.5f} scored_drop={scored:.5f} unprot_drop={unprot_drop:.5f} "
                             f"unprot-scored={protection[f'loss_unprotected_{mode}'] - growth[f'loss_scored_{mode}']:.3g} "
                             f"ratio={ratio:.4f}{flag}")
                for entry in protection.get("channels_before_protection", []):
                    text += f"\n     before-restore event {entry['event']}: range [{entry['start']},{entry['end']}) gain={entry['gain_new']:.4g} fan_out={entry['fan_out_new']:.4g}"
                text += f"\n     column_change_ratio median={protection.get('column_change_ratio_median')} max={protection.get('column_change_ratio_max')}"
            print(text)

    print("\n##### event-3 s*, test accuracy right after event 2, controls #####")
    for row in table:
        g2 = row["growth"][2]
        g3 = row["growth"][3]
        print(f"{row['arm']:9s} {row['kind']} seed {row['seed']}: s*2={g2['amplitude']} s*3={g3['amplitude']} added3={g3['added_neurons']} "
              f"test_acc before/after g2={g2['test_accuracy_before']:.4f}/{g2['test_accuracy_after']:.4f} "
              f"g2 gap eval/train={g2['gap_eval']:.3g}/{g2['gap_train']:.3g}")
    for arm in ("adam_keep", "sgd"):
        for seed in SEEDS:
            control = next(r for r in table if r["arm"] == arm and r["seed"] == seed and r["kind"] == "ctrl")
            prot = next(r for r in table if r["arm"] == arm and r["seed"] == seed and r["kind"] == "prot")
            d_after = (prot["growth"][2]["test_accuracy_after"] - control["growth"][2]["test_accuracy_after"]) * 100
            print(f"{arm} seed {seed}: prot - ctrl test acc right after event 2 = {d_after:+.2f} pt")

    print("\n##### epoch 7 and 8: protected vs control #####")
    for arm in ("adam_keep", "sgd"):
        for seed in SEEDS:
            control = next(r for r in table if r["arm"] == arm and r["seed"] == seed and r["kind"] == "ctrl")
            prot = next(r for r in table if r["arm"] == arm and r["seed"] == seed and r["kind"] == "prot")
            for epoch in (7, 8):
                c, p = control["epochs"][epoch], prot["epochs"][epoch]
                print(f"{arm} seed {seed} epoch {epoch}: train_loss ctrl={c['train_loss']:.4f} prot={p['train_loss']:.4f} diff={p['train_loss'] - c['train_loss']:+.4f}; "
                      f"test_acc ctrl={c['test_accuracy'] * 100:.2f} prot={p['test_accuracy'] * 100:.2f} diff={(p['test_accuracy'] - c['test_accuracy']) * 100:+.2f}; "
                      f"test_loss ctrl={c['test_loss']:.4f} prot={p['test_loss']:.4f}")
            gain_ratio_c = control["ep8"]["gain_new"] / control["ep6"]["gain_new"]
            gain_ratio_p = prot["ep8"]["gain_new"] / prot["ep6"]["gain_new"]
            fan_ratio_p = prot["ep8"]["fan_out_new"] / prot["ep6"]["fan_out_new"]
            print(f"   event-1 gain ep8/ep6: ctrl {gain_ratio_c:.3f} ({control['ep6']['gain_new']:.4g}->{control['ep8']['gain_new']:.4g}); "
                  f"prot {gain_ratio_p:.3f} ({prot['ep6']['gain_new']:.4g}->{prot['ep7']['gain_new']:.4g}->{prot['ep8']['gain_new']:.4g}); "
                  f"prot fan-out ep8/ep6 x{fan_ratio_p:.3f}; prot ep8 beta/|g|={prot['ep8']['bias_over_gain_new']:.3f}; "
                  f"prot eval_gain ep6->ep8 {prot['ep6']['eval_gain_new']:.4g}->{prot['ep8']['eval_gain_new']:.4g}")


if __name__ == "__main__":
    main()


def extra_checks() -> None:
    """Event-3 update on event-1 and event-2 channels (protected arms) and eval-mode gains."""
    print("\n##### extra: event-3 update before the restore, protected arms (events 1 and 2) #####")
    for seed in SEEDS:
        for arm, name in (("adam_keep", f"resnet18_adam_V3_eval_seed{seed}_keepopt_prot0.05_forced_lsall_stop8"),
                          ("sgd", f"resnet18_sgd_V3_eval_seed{seed}_prot0.05_forced_lsall_stop8")):
            run = load(STAGE_A / f"{name}.json")
            growth3 = run["growth"][3]
            amplitude = growth3["amplitude"]
            before = {entry["event"]: entry for entry in growth3["protection"]["channels_before_protection"]}
            ep8 = epoch_record(run, 8)["channels"]
            ep6 = epoch_record(run, 6)["channels"]
            for event in (1, 2):
                state = channel_entry(ep8, event)
                print(f"{arm:9s} seed {seed} event {event}: ep8 gain={state['gain_new']:.4g} fan_out={state['fan_out_new']:.4g} "
                      f"-> before restore {before[event]['fan_out_new']:.4g} (x{before[event]['fan_out_new'] / state['fan_out_new']:.1f}); "
                      f"/s*^2={before[event]['fan_out_new'] / amplitude ** 2:.3f}; s*3={amplitude}")
            e6, e8 = channel_entry(ep6, 1), channel_entry(ep8, 1)
            print(f"   event-1 eval_gain ep6={e6['eval_gain_new']:.4g} ep8={e8['eval_gain_new']:.4g} ratio={e8['eval_gain_new'] / e6['eval_gain_new']:.3f}; "
                  f"|gamma| ratio={e8['gain_new'] / e6['gain_new']:.3f}")


extra_checks()
