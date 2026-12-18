"""Round 4, question 2: the kill mechanism, from the A3 probes and their controls.

Reads only the JSON files of round 4 stage A and of the round-3 twins. Prints
every number a verdict rests on, with the run and the event it comes from.

Probes (seeds 0-2), all forced to grow Stage0Block0 (layer 0) at events 0-3:
  Adam, kept state:  control   resnet18_adam_V3_eval_seed{s}_keepopt_forced_lsall_stop8
                     protected resnet18_adam_V3_eval_seed{s}_keepopt_prot0.05_forced_lsall_stop8
  SGD:               control   resnet18_sgd_V3_eval_seed{s}_forced_lsall_stop8 (A1)
                     protected resnet18_sgd_V3_eval_seed{s}_prot0.05_forced_lsall_stop8
Round-3 twins of the controls:
  resnet18_adam_V3_eval_seed{s}_keepopt_replay-V3, resnet18_sgd_V3_eval_seed{s}_replay-adam-V3

Event 1 = the first regrowth of Stage0Block0 (installed at epoch 4). Its channel
state is read at:
  ep6   epochs[epoch 6].channels   (end of epoch 6, just before event 2)
  g2    growth[2].channels_after_growth (right after event 2, after protection)
  ep7   epochs[epoch 7].channels
  ep8   epochs[epoch 8].channels   (just before event 3)
  g3    growth[3].channels_after_growth (right after event 3, after protection)
plus, in the protected arms, growth[k].protection.channels_before_protection
(after apply_change, before the restore: the state without protection).

All channel quantities are medians over the event's channels (channel_state in
cifar_growth.py), except dead_fraction_new, the fraction of the event's
channels with beta/|gamma| < -3. apply_change does not touch the norm's
existing entries, so dead_fraction and gain are unchanged by a growth; only the
fan-out moves at growth time.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

STAGE_A = Path(
    "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/"
    "evidence/bn-cifar/round4/stageA"
)
ROUND3 = Path(
    "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/"
    "evidence/bn-cifar/round3/results"
)
SEEDS = (0, 1, 2)
DEAD_THRESHOLD = 0.5  # an event's channels count as dead when dead_fraction_new >= this
JUMP_THRESHOLD = 5.0  # rule (a): fan-out jump at least x5
TAU = 0.05


def arms(seed: int) -> dict[str, dict[str, str]]:
    """Run names of the four A3 arms of one seed, with their round-3 twins."""
    return {
        "adam-keep": {
            "control": f"resnet18_adam_V3_eval_seed{seed}_keepopt_forced_lsall_stop8",
            "protected": f"resnet18_adam_V3_eval_seed{seed}_keepopt_prot0.05_forced_lsall_stop8",
            "twin": f"resnet18_adam_V3_eval_seed{seed}_keepopt_replay-V3",
        },
        "sgd": {
            "control": f"resnet18_sgd_V3_eval_seed{seed}_forced_lsall_stop8",
            "protected": f"resnet18_sgd_V3_eval_seed{seed}_prot0.05_forced_lsall_stop8",
            "twin": f"resnet18_sgd_V3_eval_seed{seed}_replay-adam-V3",
        },
    }


def load(directory: Path, name: str) -> dict[str, Any] | None:
    """The run's JSON, or None when the file is missing."""
    path = directory / f"{name}.json"
    if not path.exists():
        print(f"MISSING: {path}")
        return None
    with path.open() as handle:
        return json.load(handle)


def epoch_record(run: dict[str, Any], epoch: int) -> dict[str, Any]:
    """The epoch record with the given 1-based epoch number."""
    matches = [record for record in run["epochs"] if record["epoch"] == epoch]
    if len(matches) != 1:
        raise KeyError(f"{run['run']}: {len(matches)} records for epoch {epoch}")
    return matches[0]


def event_entry(entries: list[dict[str, Any]], event: int) -> dict[str, Any] | None:
    """The channel-state entry of one tracked event, or None."""
    matches = [entry for entry in entries if entry.get("event") == event]
    return matches[0] if matches else None


def fmt(value: float | None, digits: int = 4) -> str:
    """Compact number formatting; '-' for None."""
    if value is None:
        return "-"
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return str(value)
    magnitude = abs(value)
    if magnitude != 0 and (magnitude < 1e-3 or magnitude >= 1e4):
        return f"{value:.{digits - 1}e}"
    return f"{value:.{digits}g}"


def check_run(run: dict[str, Any], optimizer: str, keep: bool, protect: float | None) -> list[str]:
    """Configuration and integrity checks of a stage-A probe; returns problems."""
    problems = []
    config = run["config"]
    if run["status"] != "stopped":
        problems.append(f"status {run['status']}")
    if config["optimizer"] != optimizer:
        problems.append(f"optimizer {config['optimizer']}")
    if bool(config["keep_optimizer_state"]) != keep:
        problems.append(f"keep {config['keep_optimizer_state']}")
    if config["protect_regrowth_fanout"] != protect:
        problems.append(f"protect {config['protect_regrowth_fanout']}")
    if config["identity_gain_floor"] is not None:
        problems.append(f"floor {config['identity_gain_floor']}")
    if [record["epoch"] for record in run["epochs"]] != list(range(1, 9)):
        problems.append("epochs are not 1..8")
    if len(run["growth"]) != 4:
        problems.append(f"{len(run['growth'])} growth events")
    for index, growth in enumerate(run["growth"]):
        if growth["epoch"] != 2 * (index + 1):
            problems.append(f"event {index} at epoch {growth['epoch']}")
        if growth["layer_index"] != 0 or not growth["forced"] or growth["rejected"]:
            problems.append(f"event {index}: layer {growth['layer_index']} forced {growth['forced']} "
                            f"rejected {growth['rejected']}")
        if not growth["identity_init"]:
            problems.append(f"event {index}: identity init off")
    return problems


CHANNEL_KEYS = ("gain_new", "fan_out_new", "eval_gain_new", "bias_new",
                "bias_over_gain_new", "dead_fraction_new")


def same_prefix(first: dict[str, Any], second: dict[str, Any], last_epoch: int,
                growth_events: int) -> list[str]:
    """Exact comparison of the fields this analysis uses, through an epoch.

    Compares epoch records 1..last_epoch (losses, accuracy, every tracked
    event's channel medians) and growth events 0..growth_events-1 (s*, line
    search, scored/before/installed losses, channels_installed).
    """
    differences = []
    for epoch in range(1, last_epoch + 1):
        a, b = epoch_record(first, epoch), epoch_record(second, epoch)
        for key in ("train_loss", "train_accuracy", "test_loss", "test_accuracy", "parameters"):
            if a[key] != b[key]:
                differences.append(f"epoch {epoch} {key}: {a[key]} vs {b[key]}")
        if len(a["channels"]) != len(b["channels"]):
            differences.append(f"epoch {epoch}: tracked events {len(a['channels'])} vs {len(b['channels'])}")
        for ca, cb in zip(a["channels"], b["channels"]):
            for key in ("event", "start", "end", "width") + CHANNEL_KEYS:
                if key in ca and key in cb and ca[key] != cb[key]:
                    differences.append(f"epoch {epoch} event {ca['event']} {key}: {ca[key]} vs {cb[key]}")
    for index in range(growth_events):
        a, b = first["growth"][index], second["growth"][index]
        for key in ("layer_index", "amplitude", "line_search", "added_neurons", "loss_before_eval",
                    "loss_before_train", "loss_scored_eval", "loss_scored_train",
                    "loss_installed_eval", "loss_installed_train", "channel_range"):
            if a.get(key) != b.get(key):
                differences.append(f"growth {index} {key}")
        ia, ib = a.get("channels_installed") or {}, b.get("channels_installed") or {}
        for key in CHANNEL_KEYS:
            if key in ia and key in ib and ia[key] != ib[key]:
                differences.append(f"growth {index} channels_installed {key}")
    return differences


def main() -> None:
    """Load the probes, apply the plan's question-2 rules, print everything."""
    print("Round 4, question 2: kill mechanism (A3 probes and controls)")
    print(f"dead: dead_fraction_new >= {DEAD_THRESHOLD} (dead_fraction_new = share of the event's channels"
          " with beta/|gamma| < -3)")
    print()

    runs: dict[tuple[str, str, int], dict[str, Any]] = {}
    missing = []
    for seed in SEEDS:
        for setting, names in arms(seed).items():
            for role, name in names.items():
                directory = ROUND3 if role == "twin" else STAGE_A
                run = load(directory, name)
                if run is None:
                    missing.append(name)
                    continue
                runs[(setting, role, seed)] = run

    # ------------------------------------------------------------------ checks
    print("=" * 100)
    print("0. Checks")
    print("=" * 100)
    for seed in SEEDS:
        for setting in ("adam-keep", "sgd"):
            optimizer = "adam" if setting == "adam-keep" else "sgd"
            keep = setting == "adam-keep"
            for role, protect in (("control", None), ("protected", TAU)):
                run = runs.get((setting, role, seed))
                if run is None:
                    continue
                problems = check_run(run, optimizer, keep, protect)
                print(f"config {run['run']}: {'ok' if not problems else problems}")
    print()
    print("Control vs round-3 twin, exact equality of the fields used here, epochs 1-8, growth 0-3:")
    for seed in SEEDS:
        for setting in ("adam-keep", "sgd"):
            control, twin = runs.get((setting, "control", seed)), runs.get((setting, "twin", seed))
            if control is None or twin is None:
                print(f"  {setting} seed {seed}: cannot compare (missing)")
                continue
            differences = same_prefix(control, twin, 8, 4)
            print(f"  {control['run']} vs {twin['run']}: "
                  f"{'SAME' if not differences else 'DIFFER ' + '; '.join(differences[:5])}")
    print()
    print("Protected vs control, exact equality, epochs 1-6, growth 0-1, and event 2's search (before apply_change):")
    for seed in SEEDS:
        for setting in ("adam-keep", "sgd"):
            control, protected = runs.get((setting, "control", seed)), runs.get((setting, "protected", seed))
            if control is None or protected is None:
                continue
            differences = same_prefix(protected, control, 6, 2)
            for key in ("amplitude", "line_search", "loss_before_eval", "loss_before_train",
                        "loss_scored_eval", "loss_scored_train", "first_order_improvements"):
                if protected["growth"][2][key] != control["growth"][2][key]:
                    differences.append(f"growth 2 {key}")
            # The protected arm's state before the restore must be the control's state after growth.
            before = event_entry(protected["growth"][2]["protection"]["channels_before_protection"], 1)
            after = event_entry(control["growth"][2]["channels_after_growth"], 1)
            for key in CHANNEL_KEYS:
                if before.get(key) != after.get(key):
                    differences.append(f"before-protection {key} {before.get(key)} vs control after {after.get(key)}")
            print(f"  {setting} seed {seed}: {'SAME' if not differences else 'DIFFER ' + '; '.join(differences[:6])}"
                  " (incl. protected channels_before_protection[event 1] == control channels_after_growth[event 1])")
    if missing:
        print(f"MISSING RUNS: {missing}")
    print()

    # ------------------------------------------------------- event-1 trajectory
    print("=" * 100)
    print("1. Event 1's channels (first regrowth of Stage0Block0): state at each point")
    print("=" * 100)
    points = ("inst", "ep6", "g2", "ep7", "ep8", "g3")
    print("points: inst = growth[1].channels_installed (epoch 4, right after install); ep6/ep7/ep8 = epoch records;")
    print("        g2/g3 = growth[2|3].channels_after_growth; pre2/pre3 = protection.channels_before_protection")
    print("        (protected arms only: after apply_change, before the restore)")
    trajectories: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = {}
    for setting in ("adam-keep", "sgd"):
        for role in ("control", "protected", "twin"):
            for seed in SEEDS:
                run = runs.get((setting, role, seed))
                if run is None:
                    continue
                states: dict[str, dict[str, Any]] = {}
                states["inst"] = run["growth"][1]["channels_installed"]
                states["ep6"] = event_entry(epoch_record(run, 6)["channels"], 1)
                states["ep7"] = event_entry(epoch_record(run, 7)["channels"], 1)
                states["ep8"] = event_entry(epoch_record(run, 8)["channels"], 1)
                if role != "twin":
                    states["g2"] = event_entry(run["growth"][2]["channels_after_growth"], 1)
                    states["g3"] = event_entry(run["growth"][3]["channels_after_growth"], 1)
                if role == "protected":
                    for k in (2, 3):
                        protection = run["growth"][k]["protection"]
                        entry = event_entry(protection.get("channels_before_protection", []), 1)
                        if entry is not None:
                            states[f"pre{k}"] = entry
                trajectories[(setting, role, seed)] = states
                print()
                print(f"{run['run']}  [{setting} {role} seed {seed}]"
                      f"  event-1 channels {run['growth'][1]['channel_range']}")
                header = f"  {'point':6s} {'gain':>10s} {'fan_out':>10s} {'eval_gain':>10s} {'beta/|g|':>10s} {'dead_frac':>9s}"
                print(header)
                for point in ("inst", "ep6", "pre2", "g2", "ep7", "ep8", "pre3", "g3"):
                    state = states.get(point)
                    if state is None:
                        continue
                    print(f"  {point:6s} {fmt(state['gain_new']):>10s} {fmt(state['fan_out_new']):>10s} "
                          f"{fmt(state['eval_gain_new']):>10s} {fmt(state['bias_over_gain_new']):>10s} "
                          f"{fmt(state['dead_fraction_new']):>9s}")
    print()

    # ------------------------------------------------------------- event 2's s*
    print("=" * 100)
    print("2. Event 2 (epoch 6) and event 3 (epoch 8): s*, s*^2/|gamma| of event 1, fan-out jump")
    print("=" * 100)
    print("jump2 = fan_out(event 1) after event 2 / at ep6 (controls: g2; protected: pre2, the unprotected state)")
    print("jump3 = fan_out(event 1) after event 3 / at ep8 (controls: g3; protected: pre3)")
    print("|gamma| = event 1's median gain at ep6 (ep8 for event 3); "
          "col_change = protection.column_change_ratio_median (||dW_c||/||W_c||, protected channels)")
    print(f"{'run':62s} {'s*2':>5s} {'|g|ep6':>8s} {'s*2^2/|g|':>9s} {'jump2':>7s} {'jump2/(s^2/|g|)':>15s} "
          f"{'col_ch2':>7s} {'s*3':>5s} {'s*3^2/|g|':>9s} {'jump3':>7s} {'col_ch3':>7s}")
    jumps: dict[tuple[str, str, int], float] = {}
    absolute_rows = []
    for setting in ("adam-keep", "sgd"):
        for role in ("control", "protected"):
            for seed in SEEDS:
                run = runs.get((setting, role, seed))
                if run is None:
                    continue
                states = trajectories[(setting, role, seed)]
                s2, s3 = run["growth"][2]["amplitude"], run["growth"][3]["amplitude"]
                gain6, gain8 = states["ep6"]["gain_new"], states["ep8"]["gain_new"]
                after2 = states["g2"] if role == "control" else states.get("pre2")
                after3 = states["g3"] if role == "control" else states.get("pre3")
                jump2 = after2["fan_out_new"] / states["ep6"]["fan_out_new"] if after2 else None
                jump3 = after3["fan_out_new"] / states["ep8"]["fan_out_new"] if after3 else None
                jumps[(setting, role, seed)] = jump2
                predictor2 = s2 ** 2 / gain6
                predictor3 = s3 ** 2 / gain8
                col2 = run["growth"][2].get("protection", {}).get("column_change_ratio_median")
                col3 = run["growth"][3].get("protection", {}).get("column_change_ratio_median")
                print(f"{run['run']:62s} {fmt(s2):>5s} {fmt(gain6):>8s} {fmt(predictor2):>9s} {fmt(jump2):>7s} "
                      f"{fmt(jump2 / predictor2 if jump2 else None):>15s} {fmt(col2):>7s} {fmt(s3):>5s} "
                      f"{fmt(predictor3):>9s} {fmt(jump3):>7s} {fmt(col3):>7s}")
                absolute_rows.append((run["run"], s2, after2["fan_out_new"], predictor2, s3,
                                      after3["fan_out_new"] if after3 else None, predictor3))
    print()
    print("Absolute fan-out of event 1 right after the growth (unprotected state), against s*^2 and s*^2/|gamma|:")
    print(f"  {'run':62s} {'s*2':>4s} {'fo_after2':>9s} {'fo/s*^2':>8s} {'fo/(s^2/|g|)':>12s} {'s*3':>4s} {'fo_after3':>9s} {'fo/s*^2':>8s} {'fo/(s^2/|g|)':>12s}")
    for name, s2, fo2, pred2, s3, fo3, pred3 in absolute_rows:
        print(f"  {name:62s} {fmt(s2):>4s} {fmt(fo2):>9s} {fmt(fo2 / s2 ** 2):>8s} {fmt(fo2 / pred2):>12s} {fmt(s3):>4s} "
              f"{fmt(fo3):>9s} {fmt(fo3 / s3 ** 2 if fo3 else None):>8s} {fmt(fo3 / pred3 if fo3 else None):>12s}")
    print("  (controls' event 3 at s*=0.25 hits already-dead channels; fo_after3 there is mostly the old fan-out)")
    print()
    print("Twins (round 3), event 1 between the epoch-6 and epoch-7 / epoch-8 records (the plan's x17-19 / x128-155):")
    for setting in ("adam-keep", "sgd"):
        for seed in SEEDS:
            states = trajectories.get((setting, "twin", seed))
            if states is None:
                continue
            twin = runs[(setting, "twin", seed)]
            print(f"  {twin['run']:55s} s*2={fmt(twin['growth'][2]['amplitude'])} gain ep6={fmt(states['ep6']['gain_new'])} "
                  f"fan_out ep7/ep6={fmt(states['ep7']['fan_out_new'] / states['ep6']['fan_out_new'])} "
                  f"ep8/ep6={fmt(states['ep8']['fan_out_new'] / states['ep6']['fan_out_new'])} "
                  f"dead_frac ep7={fmt(states['ep7']['dead_fraction_new'])} "
                  f"dead_frac ep8={fmt(states['ep8']['dead_fraction_new'])}")
    print()

    # ------------------------------------------------------------------ rule (a)
    print("=" * 100)
    print(f"3. Rule (a): fan-out jump at event 2 >= x{JUMP_THRESHOLD:g} in at least 5 of the 6 controls")
    print("=" * 100)
    control_jumps = [(setting, seed, jumps[(setting, "control", seed)])
                     for setting in ("adam-keep", "sgd") for seed in SEEDS
                     if (setting, "control", seed) in jumps]
    count_a = sum(1 for _s, _seed, jump in control_jumps if jump is not None and jump >= JUMP_THRESHOLD)
    for setting, seed, jump in control_jumps:
        print(f"  {setting:9s} seed {seed}: jump {fmt(jump)} -> {'>= x5' if jump >= JUMP_THRESHOLD else '< x5'}")
    print(f"  controls with jump >= x{JUMP_THRESHOLD:g}: {count_a} of {len(control_jumps)}")
    verdict_a = "HOLDS" if count_a >= 5 and len(control_jumps) == 6 else (
        "FAILS" if len(control_jumps) == 6 else "INCOMPLETE")
    print(f"  rule (a): {verdict_a}")
    print("  (the protected arms' unprotected state pre2 gives the same jump: they equal the controls through event 2's apply_change)")
    print()

    # ------------------------------------------------------- controls all dead
    print("=" * 100)
    print("4. Condition: the controls reproduce their twins, with all 6 first regrowths dead")
    print("=" * 100)
    print(f"{'run':55s} {'dead ep6':>8s} {'dead ep7':>8s} {'dead ep8':>8s} {'dead g3':>8s} {'twin ep8':>8s}")
    control_dead = 0
    twin_dead = 0
    for setting in ("adam-keep", "sgd"):
        for seed in SEEDS:
            states = trajectories.get((setting, "control", seed))
            twin_states = trajectories.get((setting, "twin", seed))
            if states is None:
                continue
            dead8 = states["ep8"]["dead_fraction_new"]
            control_dead += dead8 >= DEAD_THRESHOLD
            twin8 = twin_states["ep8"]["dead_fraction_new"] if twin_states else None
            if twin8 is not None:
                twin_dead += twin8 >= DEAD_THRESHOLD
            print(f"{runs[(setting, 'control', seed)]['run']:55s} {fmt(states['ep6']['dead_fraction_new']):>8s} "
                  f"{fmt(states['ep7']['dead_fraction_new']):>8s} {fmt(dead8):>8s} "
                  f"{fmt(states['g3']['dead_fraction_new']):>8s} {fmt(twin8):>8s}")
    print(f"  controls dead at epoch 8: {control_dead} of 6; twins dead at epoch 8: {twin_dead} of 6")
    print()

    # ------------------------------------------------------------------ rule (b)
    print("=" * 100)
    print("5. Rule (b): protected arms, first regrowth dead at epoch 8 in at most 1 of 6 (2-4 partial)")
    print("=" * 100)
    print(f"{'run':62s} {'prot2':>5s} {'prot3':>5s} {'dead ep6':>8s} {'dead ep7':>8s} {'dead ep8':>8s} {'dead g3':>8s}"
          f" {'gain ep8/ep6':>12s} {'ctrl gain ep8/ep6':>17s}")
    protected_dead = 0
    for setting in ("adam-keep", "sgd"):
        for seed in SEEDS:
            states = trajectories.get((setting, "protected", seed))
            control_states = trajectories.get((setting, "control", seed))
            if states is None:
                continue
            run = runs[(setting, "protected", seed)]
            dead8 = states["ep8"]["dead_fraction_new"]
            protected_dead += dead8 >= DEAD_THRESHOLD
            print(f"{run['run']:62s} {run['growth'][2]['protection']['protected_channels']:>5d} "
                  f"{run['growth'][3]['protection']['protected_channels']:>5d} "
                  f"{fmt(states['ep6']['dead_fraction_new']):>8s} {fmt(states['ep7']['dead_fraction_new']):>8s} "
                  f"{fmt(dead8):>8s} {fmt(states['g3']['dead_fraction_new']):>8s} "
                  f"{fmt(states['ep8']['gain_new'] / states['ep6']['gain_new']):>12s} "
                  f"{fmt(control_states['ep8']['gain_new'] / control_states['ep6']['gain_new']):>17s}")
    if protected_dead <= 1:
        verdict_b = "HOLDS (at most 1 of 6 dead)"
    elif protected_dead <= 4:
        verdict_b = "PARTIAL (2-4 of 6 dead)"
    else:
        verdict_b = "FAILS (5-6 of 6 dead)"
    print(f"  protected first regrowths dead at epoch 8: {protected_dead} of 6 -> rule (b): {verdict_b}")
    print("  Sensitivity: dead count at epoch 8 for other thresholds on dead_fraction_new:")
    for threshold in (0.25, 0.5, 0.75, 0.9):
        counts = {}
        for role in ("control", "protected"):
            counts[role] = sum(
                trajectories[(setting, role, seed)]["ep8"]["dead_fraction_new"] >= threshold
                for setting in ("adam-keep", "sgd") for seed in SEEDS
                if (setting, role, seed) in trajectories
            )
        print(f"    >= {threshold:4.2f}: controls {counts['control']} of 6, protected {counts['protected']} of 6")
    print()

    # --------------------------------------------------- protection records
    print("=" * 100)
    print("6. Protection records, events 2 and 3 (protected arms)")
    print("=" * 100)
    for setting in ("adam-keep", "sgd"):
        for seed in SEEDS:
            run = runs.get((setting, "protected", seed))
            if run is None:
                continue
            print(run["run"])
            for k in range(4):
                growth = run["growth"][k]
                protection = growth.get("protection")
                if protection is None:
                    print(f"  event {k}: no protection record")
                    continue
                ranges = {entry["event"]: (entry["start"], entry["end"])
                          for entry in growth["channels_after_growth"]}
                line = (f"  event {k} (epoch {growth['epoch']}, s*={fmt(growth['amplitude'])}): tau={protection['tau']} "
                        f"protected_channels={protection['protected_channels']} "
                        f"protected_events={protection['protected_events']}")
                if protection["protected_events"]:
                    sizes = [ranges[e][1] - ranges[e][0] for e in protection["protected_events"]]
                    line += (f" (event sizes {sizes}, {sum(sizes)} channels in those events)"
                             f" column_change_ratio median={fmt(protection['column_change_ratio_median'])}"
                             f" max={fmt(protection['column_change_ratio_max'])}")
                print(line)
                for entry in protection.get("channels_before_protection", []):
                    print(f"      before restore, event {entry['event']} [{entry['start']},{entry['end']}): "
                          f"gain {fmt(entry['gain_new'])} fan_out {fmt(entry['fan_out_new'])} "
                          f"dead_frac {fmt(entry['dead_fraction_new'])}")
    print()

    # ------------------------------------------------------- loss given up
    print("=" * 100)
    print("7. Check: does protection give up more than half the scored loss drop? (events 2 and 3, both modes)")
    print("=" * 100)
    print("given_up = loss_installed (with protection) - protection.loss_unprotected; "
          "scored_drop = loss_before - loss_scored;")
    print("unprot_drop = loss_before - loss_unprotected (the drop the unprotected install delivers)")
    print(f"{'run':62s} {'ev':>2s} {'mode':>5s} {'before':>8s} {'scored':>8s} {'unprot':>8s} {'installed':>9s} "
          f"{'scored_drop':>11s} {'given_up':>10s} {'given/scored':>12s} {'unprot_drop':>11s} {'given/unprot':>12s}")
    over_half = []
    unprotected_vs_scored = []
    for setting in ("adam-keep", "sgd"):
        for seed in SEEDS:
            run = runs.get((setting, "protected", seed))
            if run is None:
                continue
            for k in (2, 3):
                growth = run["growth"][k]
                protection = growth["protection"]
                for mode in ("eval", "train"):
                    unprotected = protection.get(f"loss_unprotected_{mode}")
                    before = growth[f"loss_before_{mode}"]
                    scored = growth[f"loss_scored_{mode}"]
                    installed = growth[f"loss_installed_{mode}"]
                    if unprotected is None:
                        print(f"{run['run']:62s} {k:>2d} {mode:>5s}  no unprotected loss (nothing protected)")
                        continue
                    scored_drop = before - scored
                    unprotected_vs_scored.append(abs(unprotected - scored))
                    given_up = installed - unprotected
                    unprot_drop = before - unprotected
                    ratio = given_up / scored_drop if scored_drop > 0 else None
                    ratio_unprot = given_up / unprot_drop if unprot_drop > 0 else None
                    if ratio is None or ratio > 0.5:
                        over_half.append((run["run"], k, mode, ratio))
                    print(f"{run['run']:62s} {k:>2d} {mode:>5s} {before:8.5f} {scored:8.5f} {unprotected:8.5f} "
                          f"{installed:9.5f} {scored_drop:11.5f} {given_up:10.5f} {fmt(ratio):>12s} "
                          f"{unprot_drop:11.5f} {fmt(ratio_unprot):>12s}")
    print(f"  max |loss_unprotected - loss_scored| over the 24 cases: {max(unprotected_vs_scored):.3e}"
          " (the unprotected V3 install is exact in both modes, so given/unprot equals given/scored)")
    print(f"  cases with given_up > half the scored drop (or scored drop <= 0): {len(over_half)} of 24")
    for case in over_half:
        print(f"    {case}")
    over_half_event2 = [case for case in over_half if case[1] == 2]
    print(f"  at event 2 (the growth before the epoch-8 death test): {len(over_half_event2)} of 12")
    print("  at event 3 the protected arms grow at a different s* than the controls (see section 9), so event 3 is not paired")
    print()

    # ------------------------------------------- protected vs control, epoch 8
    print("=" * 100)
    print("8. Protected vs control at epoch 8 (epoch-8 record, before event 3) and after event 3")
    print("=" * 100)
    print(f"{'setting':9s} {'seed':>4s} {'ctrl train_loss':>15s} {'prot train_loss':>15s} {'diff':>8s} "
          f"{'ctrl test_acc':>13s} {'prot test_acc':>13s} {'diff(pt)':>8s} {'ctrl test_loss':>14s} {'prot test_loss':>14s}"
          f" {'ctrl acc g3':>11s} {'prot acc g3':>11s}")
    for setting in ("adam-keep", "sgd"):
        for seed in SEEDS:
            control, protected = runs.get((setting, "control", seed)), runs.get((setting, "protected", seed))
            if control is None or protected is None:
                continue
            c8, p8 = epoch_record(control, 8), epoch_record(protected, 8)
            print(f"{setting:9s} {seed:>4d} {c8['train_loss']:15.5f} {p8['train_loss']:15.5f} "
                  f"{p8['train_loss'] - c8['train_loss']:+8.5f} {c8['test_accuracy']:13.4f} {p8['test_accuracy']:13.4f} "
                  f"{100 * (p8['test_accuracy'] - c8['test_accuracy']):+8.2f} {c8['test_loss']:14.5f} {p8['test_loss']:14.5f}"
                  f" {control['growth'][3]['test_accuracy_after']:11.4f} {protected['growth'][3]['test_accuracy_after']:11.4f}")
    print()
    print("Epoch 7 as well (one epoch after event 2):")
    for setting in ("adam-keep", "sgd"):
        for seed in SEEDS:
            control, protected = runs.get((setting, "control", seed)), runs.get((setting, "protected", seed))
            if control is None or protected is None:
                continue
            c7, p7 = epoch_record(control, 7), epoch_record(protected, 7)
            print(f"  {setting:9s} seed {seed}: train_loss ctrl {c7['train_loss']:.5f} prot {p7['train_loss']:.5f} "
                  f"({p7['train_loss'] - c7['train_loss']:+.5f}); test_acc ctrl {c7['test_accuracy']:.4f} "
                  f"prot {p7['test_accuracy']:.4f} ({100 * (p7['test_accuracy'] - c7['test_accuracy']):+.2f} pt)")
    print()
    print("Event 2's growth, test accuracy right after it (identical networks before it):")
    for setting in ("adam-keep", "sgd"):
        for seed in SEEDS:
            control, protected = runs.get((setting, "control", seed)), runs.get((setting, "protected", seed))
            if control is None or protected is None:
                continue
            gc, gp = control["growth"][2], protected["growth"][2]
            print(f"  {setting:9s} seed {seed}: before {gc['test_accuracy_before']:.4f}; after ctrl "
                  f"{gc['test_accuracy_after']:.4f}, prot {gp['test_accuracy_after']:.4f}")
    print()

    # ------------------------------------------------- event 2's own channels
    print("=" * 100)
    print("9. Context: event 3's s*, the first install's (event 0) and event 2's channels at epoch 8 and after event 3")
    print("=" * 100)
    for setting in ("adam-keep", "sgd"):
        for seed in SEEDS:
            control, protected = runs.get((setting, "control", seed)), runs.get((setting, "protected", seed))
            if control is None or protected is None:
                continue
            gc, gp = control["growth"][3], protected["growth"][3]
            print(f"  {setting:9s} seed {seed}: event 3 s* ctrl {fmt(gc['amplitude'])} (added {gc['added_neurons']}), "
                  f"prot {fmt(gp['amplitude'])} (added {gp['added_neurons']})")
    print("  event 0 (first install, never protected) at ep6 -> ep8:")
    for setting in ("adam-keep", "sgd"):
        for role in ("control", "protected"):
            for seed in SEEDS:
                run = runs.get((setting, role, seed))
                if run is None:
                    continue
                e6 = event_entry(epoch_record(run, 6)["channels"], 0)
                e8 = event_entry(epoch_record(run, 8)["channels"], 0)
                print(f"    {run['run']:62s} gain {fmt(e6['gain_new'])} -> {fmt(e8['gain_new'])}, fan_out "
                      f"{fmt(e6['fan_out_new'])} -> {fmt(e8['fan_out_new'])}, dead {fmt(e6['dead_fraction_new'])} -> "
                      f"{fmt(e8['dead_fraction_new'])}")
    print("  event 2's channels:")
    for setting in ("adam-keep", "sgd"):
        for role in ("control", "protected"):
            for seed in SEEDS:
                run = runs.get((setting, role, seed))
                if run is None:
                    continue
                e8 = event_entry(epoch_record(run, 8)["channels"], 2)
                g3 = event_entry(run["growth"][3]["channels_after_growth"], 2)
                inst = run["growth"][2]["channels_installed"]
                print(f"  {run['run']:62s} install gain {fmt(inst['gain_new'])} fan_out {fmt(inst['fan_out_new'])}; "
                      f"ep8 gain {fmt(e8['gain_new'])} fan_out {fmt(e8['fan_out_new'])} dead {fmt(e8['dead_fraction_new'])}; "
                      f"g3 fan_out {fmt(g3['fan_out_new'])} dead {fmt(g3['dead_fraction_new'])}; s*3={fmt(run['growth'][3]['amplitude'])}")
    print()

    # --------------------------------------------------------------- summary
    print("=" * 100)
    print("10. Summary")
    print("=" * 100)
    print(f"  rule (a) fan-out jump >= x5 at event 2: {count_a} of {len(control_jumps)} controls -> {verdict_a}")
    print(f"  condition: controls dead at epoch 8: {control_dead} of 6; twins dead at epoch 8: {twin_dead} of 6")
    print(f"  rule (b) protected first regrowths dead at epoch 8: {protected_dead} of 6 -> {verdict_b}")
    print(f"  loss-given-up check: {len(over_half)} of 24 (run, event, mode) cases above half the scored drop;"
          f" {len(over_half_event2)} of 12 at event 2")
    print("  A3 is read as ambiguous if (a) fails, (b) is partial or fails, or the controls are not 6 of 6 dead;")
    print("  the loss-given-up cases are reported as caveats (the plan says 'say so', not 'ambiguous').")
    ambiguous = not (verdict_a == "HOLDS" and protected_dead <= 1 and control_dead == 6)
    print(f"  A3 ambiguous: {ambiguous}")
    print()

    # ------------------------------------------------------ markdown tables
    print("=" * 100)
    print("11. Markdown tables (same numbers as above)")
    print("=" * 100)
    short = {"adam-keep": "Adam keep", "sgd": "SGD"}
    print("Event 1's channels (medians; dead = fraction with beta/|gamma| < -3). ep = epoch record, "
          "g2/g3 = right after event 2/3 (after protection).")
    print()
    print("| arm | seed | gain ep6 | gain g2 | gain ep8 | gain g3 | fan-out ep6 | fan-out g2 | fan-out ep8 | fan-out g3 "
          "| dead ep6 | dead g2 | dead ep7 | dead ep8 | dead g3 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for setting in ("adam-keep", "sgd"):
        for role in ("control", "protected"):
            for seed in SEEDS:
                states = trajectories.get((setting, role, seed))
                if states is None:
                    continue
                cells = [f"{short[setting]} {'ctrl' if role == 'control' else 'prot'}", str(seed)]
                cells += [fmt(states[point]["gain_new"], 3) for point in ("ep6", "g2", "ep8", "g3")]
                cells += [fmt(states[point]["fan_out_new"], 3) for point in ("ep6", "g2", "ep8", "g3")]
                cells += [fmt(states[point]["dead_fraction_new"], 3) for point in ("ep6", "g2", "ep7", "ep8", "g3")]
                print("| " + " | ".join(cells) + " |")
    print()
    print("| arm | seed | s* ev2 | s*^2/gain | jump ev2 | jump/(s*^2/gain) | s* ev3 | prot ch ev2 | prot ch ev3 "
          "| given/scored ev2 eval | ev2 train | ev3 eval | ev3 train |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for setting in ("adam-keep", "sgd"):
        for role in ("control", "protected"):
            for seed in SEEDS:
                run = runs.get((setting, role, seed))
                if run is None:
                    continue
                states = trajectories[(setting, role, seed)]
                s2, s3 = run["growth"][2]["amplitude"], run["growth"][3]["amplitude"]
                predictor = s2 ** 2 / states["ep6"]["gain_new"]
                jump = jumps[(setting, role, seed)]
                cells = [f"{short[setting]} {'ctrl' if role == 'control' else 'prot'}", str(seed), fmt(s2, 3),
                         fmt(predictor, 3), fmt(jump, 3), fmt(jump / predictor, 3), fmt(s3, 3)]
                if role == "protected":
                    cells += [str(run["growth"][k]["protection"]["protected_channels"]) for k in (2, 3)]
                    for k in (2, 3):
                        for mode in ("eval", "train"):
                            growth = run["growth"][k]
                            given = growth[f"loss_installed_{mode}"] - growth["protection"][f"loss_unprotected_{mode}"]
                            drop = growth[f"loss_before_{mode}"] - growth[f"loss_scored_{mode}"]
                            cells.append(fmt(given / drop, 2) if drop > 0 else "n/a")
                else:
                    cells += ["-"] * 6
                print("| " + " | ".join(cells) + " |")
    print()
    print("| arm | seed | train_loss ep8 ctrl | prot | diff | test_acc ep8 ctrl | prot | diff (pt) "
          "| gain ep8/ep6 ctrl | prot |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for setting in ("adam-keep", "sgd"):
        for seed in SEEDS:
            control, protected = runs.get((setting, "control", seed)), runs.get((setting, "protected", seed))
            if control is None or protected is None:
                continue
            c8, p8 = epoch_record(control, 8), epoch_record(protected, 8)
            cs, ps = trajectories[(setting, "control", seed)], trajectories[(setting, "protected", seed)]
            print(f"| {short[setting]} | {seed} | {c8['train_loss']:.4f} | {p8['train_loss']:.4f} | "
                  f"{p8['train_loss'] - c8['train_loss']:+.4f} | {100 * c8['test_accuracy']:.2f} | "
                  f"{100 * p8['test_accuracy']:.2f} | {100 * (p8['test_accuracy'] - c8['test_accuracy']):+.2f} | "
                  f"{cs['ep8']['gain_new'] / cs['ep6']['gain_new']:.2f} | {ps['ep8']['gain_new'] / ps['ep6']['gain_new']:.2f} |")


if __name__ == "__main__":
    main()
