"""Round 4, question 3 from the B2 full runs: first install against regrowths.

Completes the 2x2 at floor 1 on Adam V3's layer sequence:

    V3      tiny first install, tiny regrowths   (round 2, the source run itself)
    rgf1    tiny first install, regrowths at 1   (round 4, B2)
    first1  first install at 1, tiny regrowths   (round 4, B2; scope "first", run name fgf1)
    gf1     both at 1                            (round 3)

plus the Adam baseline replaying the same sequence (round 2). Reads only the
JSON files; writes nothing (the caller redirects stdout to q3b.txt).

Conventions:
* layer order 0 S0B0, 1 S1B0, 2 S2B0, 3 S3B0, 4 S0B1, 5 S1B1, 6 S2B1, 7 S3B1;
  stage 0 = layers {0, 4};
* score lead = max first_order_improvements over stage 0 / max over the other six;
* realised lead = the same ratio of drops (loss_before - loss_best) from
  line_search_all; eval mode uses loss_best_eval, train mode
  loss_best_train_installed (only the round-4 runs have line_search_all);
* growth k happens at the end of epoch 2(k + 1); epochs[j] is the record of epoch
  j + 1, taken before that epoch's growth;
* a regrowth is an install whose channel range does not start at 0; a first
  install opens a block (range starts at 0);
* dead: per-channel beta/|gamma| < -3 for at least half the event's channels
  (dead_fraction_new >= 0.5) where logged (rounds 3 and 4); in round-2 runs
  (V3, baseline) the proxy median beta / median |gamma| < -3 (labelled "proxy");
* accuracy in percent, differences in points (pt); mean +- sample SD (ddof 1)
  over seeds 0-2.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

EVIDENCE = Path(
    "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar"
)
ROUND2 = EVIDENCE / "followup" / "results"
ROUND3 = EVIDENCE / "round3" / "results"
STAGE_A = EVIDENCE / "round4" / "stageA"
STAGE_B = EVIDENCE / "round4" / "stageB"

SEEDS = (0, 1, 2)
STAGE0 = (0, 4)
OTHERS = (1, 2, 3, 5, 6, 7)
LAYER_NAMES = ["S0B0", "S1B0", "S2B0", "S3B0", "S0B1", "S1B1", "S2B1", "S3B1"]

ARMS = ("V3", "rgf1", "first1", "gf1", "baseline")
ARM_PATHS = {
    "V3": lambda s: ROUND2 / f"resnet18_adam_V3_eval_seed{s}.json",
    "rgf1": lambda s: STAGE_B / f"resnet18_adam_V3_eval_seed{s}_rgf1_replay-V3_lsall.json",
    "first1": lambda s: STAGE_B / f"resnet18_adam_V3_eval_seed{s}_fgf1_replay-V3_lsall.json",
    "gf1": lambda s: ROUND3 / f"resnet18_adam_V3_eval_seed{s}_gf1_replay-V3.json",
    "baseline": lambda s: ROUND2 / f"resnet18_adam_baseline_eval_seed{s}_replay-V3.json",
}
PROBE_PATHS = {  # stage-A probes, events 0-3 forced to layer 0, stopped after epoch 8
    "V3": lambda s: STAGE_A / f"resnet18_adam_V3_eval_seed{s}_forced_lsall_stop8.json",
    "rgf1": lambda s: STAGE_A / f"resnet18_adam_V3_eval_seed{s}_rgf1_forced_lsall_stop8.json",
    "first1": lambda s: STAGE_A / f"resnet18_adam_V3_eval_seed{s}_fgf1_forced_lsall_stop8.json",
    "gf1": lambda s: STAGE_A / f"resnet18_adam_V3_eval_seed{s}_gf1_forced_lsall_stop8.json",
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def load(path: Path) -> dict[str, Any] | None:
    """Return the parsed JSON file, or None when it does not exist."""
    if not path.exists():
        return None
    with path.open() as handle:
        return json.load(handle)


def score_lead(growth: dict[str, Any]) -> float:
    """Best stage-0 first-order improvement over the best one outside stage 0."""
    improvements = growth["first_order_improvements"]
    numerator = max(improvements[i] for i in STAGE0)
    denominator = max(improvements[i] for i in OTHERS)
    return numerator / denominator if denominator > 0 else math.inf


def realised_lead(growth: dict[str, Any], mode: str) -> float | None:
    """Best stage-0 drop over the best drop outside stage 0, None if undefined."""
    search = growth.get("line_search_all")
    if search is None:
        return None
    before = search[f"loss_before_{mode}"]
    best = search["loss_best_eval"] if mode == "eval" else search["loss_best_train_installed"]
    if any(value is None for value in best):
        return None
    drops = [before - value for value in best]
    numerator = max(drops[i] for i in STAGE0)
    denominator = max(drops[i] for i in OTHERS)
    if denominator <= 0:
        return None
    return numerator / denominator


def mean_sd(values: list[float]) -> tuple[float, float]:
    """Mean and sample standard deviation (ddof 1)."""
    array = np.asarray(values, dtype=float)
    return float(array.mean()), float(array.std(ddof=1)) if len(array) > 1 else float("nan")


def fmt_ms(values: list[float], digits: int = 2, sign: bool = True) -> str:
    """'a / b / c (mean +- sd)' with a fixed number of digits."""
    mean, sd = mean_sd(values)
    template = f"{{:+.{digits}f}}" if sign else f"{{:.{digits}f}}"
    per_seed = " / ".join(template.format(v) for v in values)
    return f"{per_seed}  (mean {template.format(mean)} +- {sd:.{digits}f})"


def num(value: float | None, digits: int = 4) -> str:
    """Compact number: fixed below 1e-2 switches to scientific."""
    if value is None:
        return "-"
    if isinstance(value, float) and (math.isinf(value) or math.isnan(value)):
        return str(value)
    if value != 0 and abs(value) < 10 ** (-(digits - 2)):
        return f"{value:.2e}"
    return f"{value:.{digits}f}"


def channel_record(run: dict[str, Any], epoch: int, event: int) -> dict[str, Any] | None:
    """Channel state of ``event`` in the record of ``epoch`` (1-based), or None."""
    if not 1 <= epoch <= len(run["epochs"]):
        return None
    for entry in run["epochs"][epoch - 1]["channels"]:
        if entry.get("event") == event:
            return entry
    return None


def after_growth_record(run: dict[str, Any], growth_index: int, event: int) -> dict[str, Any] | None:
    """Channel state of ``event`` right after growth ``growth_index`` (round 4 only)."""
    if not 0 <= growth_index < len(run["growth"]):
        return None
    for entry in run["growth"][growth_index].get("channels_after_growth") or []:
        if entry.get("event") == event:
            return entry
    return None


def is_dead(entry: dict[str, Any] | None) -> tuple[bool | None, str]:
    """Dead flag of a channel-state entry and the method used."""
    if entry is None or entry.get("gain_new") is None:
        return None, "-"
    if entry.get("dead_fraction_new") is not None:
        return entry["dead_fraction_new"] >= 0.5, "per-channel"
    bias, gain = entry.get("bias_new"), entry.get("gain_new")
    if bias is None or not gain:
        return None, "-"
    return bias / gain < -3, "proxy"


def dead_fraction(entry: dict[str, Any] | None) -> float | None:
    """Per-channel dead fraction when logged."""
    if entry is None:
        return None
    return entry.get("dead_fraction_new")


def table(headers: list[str], rows: list[list[Any]], indent: str = "  ") -> str:
    """Plain-text right-aligned table."""
    cells = [[str(c) for c in row] for row in rows]
    widths = [max(len(h), *(len(r[i]) for r in cells)) if cells else len(h) for i, h in enumerate(headers)]
    lines = [indent + "  ".join(h.rjust(w) for h, w in zip(headers, widths))]
    lines.append(indent + "  ".join("-" * w for w in widths))
    for row in cells:
        lines.append(indent + "  ".join(c.rjust(w) for c, w in zip(row, widths)))
    return "\n".join(lines)


def section(title: str) -> None:
    """Print a section header."""
    print()
    print(title)
    print("=" * len(title))


# ---------------------------------------------------------------------------
# load
# ---------------------------------------------------------------------------

runs: dict[str, dict[int, dict[str, Any] | None]] = {
    arm: {s: load(ARM_PATHS[arm](s)) for s in SEEDS} for arm in ARMS
}
probes: dict[str, dict[int, dict[str, Any] | None]] = {
    arm: {s: load(PROBE_PATHS[arm](s)) for s in SEEDS} for arm in PROBE_PATHS
}

print("Round 4, question 3 (B2 full runs): first install against regrowths, 2x2 at floor 1")
print("on Adam V3's layer sequence, with the Adam baseline on the same sequence")
print("=" * 88)
missing = [ARM_PATHS[a](s).name for a in ARMS for s in SEEDS if runs[a][s] is None]
missing += [PROBE_PATHS[a](s).name for a in PROBE_PATHS for s in SEEDS if probes[a][s] is None]
print("files:")
for arm in ARMS:
    for s in SEEDS:
        print(f"  {arm:8s} seed {s}: {ARM_PATHS[arm](s)}")
print(f"missing: {', '.join(missing) if missing else 'none'}")
if missing:
    raise SystemExit("a needed run is missing; nothing is estimated")

# ---------------------------------------------------------------------------
# 0. data checks
# ---------------------------------------------------------------------------

section("0. Data checks")
sequences = {s: [g["layer_index"] for g in runs["V3"][s]["growth"]] for s in SEEDS}
for s in SEEDS:
    seq = sequences[s]
    stage0 = sum(1 for layer in seq if layer in STAGE0)
    print(f"  V3 sequence, seed {s}: {seq}  (stage 0 at {stage0} of 20 events; "
          f"stage-0 events among 1-19: {sum(1 for layer in seq[1:] if layer in STAGE0)})")
problems: list[str] = []
for arm in ARMS:
    for s in SEEDS:
        run = runs[arm][s]
        name = run["run"] if isinstance(run.get("run"), str) else ARM_PATHS[arm](s).stem
        if run["status"] != "done":
            problems.append(f"{name}: status {run['status']}")
        if len(run["epochs"]) != 50 or len(run["growth"]) != 20:
            problems.append(f"{name}: {len(run['epochs'])} epochs, {len(run['growth'])} events")
        if [g["layer_index"] for g in run["growth"]] != sequences[s]:
            problems.append(f"{name}: layer sequence differs from V3's")
        if any(g["rejected"] for g in run["growth"]):
            problems.append(f"{name}: rejected events")
        if [g["epoch"] for g in run["growth"]] != [2 * (k + 1) for k in range(20)]:
            problems.append(f"{name}: growth epochs differ from 2, 4, ..., 40")
        identity = [g["identity_init"] for g in run["growth"]]
        expected_identity = arm != "baseline"
        if any(flag != expected_identity for flag in identity):
            problems.append(f"{name}: identity_init not {expected_identity} at every event")
        gpu = (run.get("environment") or {}).get("gpu")
        if gpu != "NVIDIA GeForce RTX 2080 Ti":
            problems.append(f"{name}: GPU {gpu}")
        if arm != "V3" and (run.get("force_source") or {}).get("run") != f"resnet18_adam_V3_eval_seed{s}":
            problems.append(f"{name}: force source {(run.get('force_source') or {}).get('run')}")
        if arm != "V3" and not all(g["forced"] for g in run["growth"]):
            problems.append(f"{name}: not every event forced")
        for k, g in enumerate(run["growth"]):
            first = g["channel_range"][0] == 0
            floor = g.get("gain_floor")
            raised = 0 if floor is None else floor.get("raised", 0)
            if arm == "first1":
                want = first
            elif arm == "rgf1":
                want = not first
            elif arm == "gf1":
                want = True
            else:
                want = False
            if want and not raised:
                problems.append(f"{name}: event {k} should be floored, raised {raised}")
            if not want and raised:
                problems.append(f"{name}: event {k} floored but should not be")
            if want and g["channels_installed"]["gain_new"] < 1.0 - 1e-6:
                problems.append(f"{name}: event {k} median installed gain {g['channels_installed']['gain_new']}")
        if arm in ("rgf1", "first1"):
            ablation = run.get("final_ablation", {})
            if "error" in ablation or ablation.get("check") is None:
                problems.append(f"{name}: final ablation missing or failed")
            elif (ablation["check"]["accuracy"] != run["final_test"]["accuracy"]
                  or ablation["check"]["loss"] != run["final_test"]["loss"]):
                problems.append(f"{name}: final ablation check differs from final_test")
            if not all("line_search_all" in g for g in run["growth"]):
                problems.append(f"{name}: line_search_all missing at some event")
print("  all 15 runs on an RTX 2080 Ti; every replay's force source is resnet18_adam_V3_eval_seed{s};")
print("  status done, 50 epochs, 20 events at epochs 2..40, none rejected, every replay event forced,")
print("  layer sequence equal to V3's, identity init at every V3-family event, floor raised exactly")
print("  where the arm specifies (first1: block-opening installs; rgf1: regrowths; gf1: all) with")
print("  median installed gain 1 there, final ablation check == final_test (B2 runs):")
print("  " + ("all pass" if not problems else "PROBLEMS:\n    " + "\n    ".join(problems)))

# Floors per arm: which events were raised and by how much
print()
print("  Floor factors (median per event) where raised; first installs marked *")
for arm in ("first1", "rgf1"):
    for s in SEEDS:
        run = runs[arm][s]
        parts = []
        for k, g in enumerate(run["growth"]):
            floor = g.get("gain_floor") or {}
            if floor.get("raised", 0):
                star = "*" if g["channel_range"][0] == 0 else ""
                parts.append(f"{k}{star}:{floor['factor_median']:.1f}({floor['raised']}/{g['added_neurons']})")
        print(f"    {arm:6s} seed {s}: " + ", ".join(parts))

# B2 runs against their A2 probes through epoch 8 (twins), and V3 / gf1 against A1
print()
print("  Prefix check, full run against its stage-A probe (events 0-3 first_order_improvements and")
print("  amplitude; epochs 1-8 train_loss and test_accuracy; bit equality):")
for arm in ("V3", "rgf1", "first1", "gf1"):
    flags = []
    for s in SEEDS:
        full, probe = runs[arm][s], probes[arm][s]
        same = all(
            full["growth"][k]["first_order_improvements"] == probe["growth"][k]["first_order_improvements"]
            and full["growth"][k]["amplitude"] == probe["growth"][k]["amplitude"]
            for k in range(4)
        ) and all(
            full["epochs"][j]["train_loss"] == probe["epochs"][j]["train_loss"]
            and full["epochs"][j]["test_accuracy"] == probe["epochs"][j]["test_accuracy"]
            for j in range(8)
        )
        flags.append(f"seed {s} {'equal' if same else 'DIFFERENT'}")
    print(f"    {arm:6s}: " + ", ".join(flags))
print("  Shared prefixes in the 2x2 (event-1 scores bit-equal):")
for s in SEEDS:
    pairs = (("rgf1", "V3"), ("first1", "gf1"))
    text = []
    for a, b in pairs:
        equal = runs[a][s]["growth"][1]["first_order_improvements"] == runs[b][s]["growth"][1]["first_order_improvements"]
        text.append(f"{a} == {b} at event 1: {equal}")
    print(f"    seed {s}: " + "; ".join(text))

# ---------------------------------------------------------------------------
# 1. score leads
# ---------------------------------------------------------------------------

section("1. Score lead (max stage-0 score / max score outside stage 0), events 0-19")
leads = {arm: {s: [score_lead(g) for g in runs[arm][s]["growth"]] for s in SEEDS} for arm in ARMS}
counts = {arm: {s: sum(1 for value in leads[arm][s][1:] if value > 1) for s in SEEDS} for arm in ARMS}
for s in SEEDS:
    print(f"\n  seed {s}; sequence {''.join(str(x) for x in sequences[s])} (grown layer per event 0..19)")
    headers = ["arm"] + [f"e{k}" for k in range(20)] + ["#>1 (1-19)"]
    rows = []
    for arm in ARMS:
        rows.append([arm] + [f"{v:.2f}" for v in leads[arm][s]] + [counts[arm][s]])
    print(table(headers, rows, indent="  "))

print("\n  Count of events 1-19 with a score lead above 1 (seeds 0 / 1 / 2), and the events")
rows = []
for arm in ARMS:
    events_above = {s: [k for k in range(1, 20) if leads[arm][s][k] > 1] for s in SEEDS}
    last_above = [max(events_above[s]) if events_above[s] else None for s in SEEDS]
    first_below = []
    for s in SEEDS:
        below = [k for k in range(1, 20) if leads[arm][s][k] <= 1]
        first_below.append(min(below) if below else None)
    rows.append([
        arm, " / ".join(str(counts[arm][s]) for s in SEEDS),
        " / ".join("-" if v is None else str(v) for v in first_below),
        " / ".join("-" if v is None else str(v) for v in last_above),
        "; ".join(",".join(str(k) for k in events_above[s]) or "none" for s in SEEDS),
    ])
print(table(["arm", "#>1", "first event <=1", "last event >1", "events with lead > 1 (seed 0; 1; 2)"], rows))

# free choice cross-check
print("\n  Cross-check: events 1-19 where TINY's free choice (free_choice_index) is in stage 0")
for arm in ARMS:
    text = []
    for s in SEEDS:
        free = sum(1 for g in runs[arm][s]["growth"][1:] if g["free_choice_index"] in STAGE0)
        text.append(str(free))
    print(f"    {arm:8s} {' / '.join(text)}  (score-lead count {' / '.join(str(counts[arm][s]) for s in SEEDS)})")

# lead > 1 split by whether the event itself grows stage 0
print("\n  Lead > 1 among events 1-19 that grow stage 0 / that grow elsewhere (seeds 0 / 1 / 2)")
for arm in ARMS:
    text = []
    for s in SEEDS:
        in0 = [k for k in range(1, 20) if sequences[s][k] in STAGE0]
        out0 = [k for k in range(1, 20) if sequences[s][k] not in STAGE0]
        a = sum(1 for k in in0 if leads[arm][s][k] > 1)
        b = sum(1 for k in out0 if leads[arm][s][k] > 1)
        text.append(f"{a}/{len(in0)} | {b}/{len(out0)}")
    print(f"    {arm:8s} " + "   ".join(text))

# rule
print("\n  Plan's rule (events 1-19, score lead > 1):")
c_first = [counts["first1"][s] for s in SEEDS]
c_rgf = [counts["rgf1"][s] for s in SEEDS]
first_decides = all(c <= 2 for c in c_first) and all(c >= 9 for c in c_rgf)
regrowths_decide = all(c <= 2 for c in c_rgf)
regrowths_recreate = all(c >= 5 for c in c_first) and all(c >= 5 for c in c_rgf)
print(f"    first1 counts {c_first}; rgf1 counts {c_rgf}")
print(f"    'The first install decides' (first1 <= 2 every seed AND rgf1 >= 9 every seed): {first_decides}"
      f"  [first1 <= 2: {[c <= 2 for c in c_first]}; rgf1 >= 9: {[c >= 9 for c in c_rgf]}]")
print(f"    'Regrowths decide' (rgf1 <= 2, every seed): {regrowths_decide}  [per seed {[c <= 2 for c in c_rgf]}]")
print(f"    'Tiny regrowths re-create the lead' (first1 >= 5 and rgf1 >= 5, every seed): {regrowths_recreate}"
      f"  [first1 >= 5: {[c >= 5 for c in c_first]}; rgf1 >= 5: {[c >= 5 for c in c_rgf]}]")

# 2x2 on log2 leads, mean over events
print("\n  2x2 on log2(score lead): first-install effect = mean of log2(V3/first1) and log2(rgf1/gf1);")
print("  regrowth effect = mean of log2(V3/rgf1) and log2(first1/gf1); interaction = log2(V3/first1) -")
print("  log2(rgf1/gf1). Averaged over the events in each window, per seed.")
windows = {"events 1-3": range(1, 4), "events 4-19": range(4, 20), "events 1-19": range(1, 20)}
rows = []
for label, window in windows.items():
    for s in SEEDS:
        lv = {arm: np.log2(np.asarray([leads[arm][s][k] for k in window])) for arm in ("V3", "rgf1", "first1", "gf1")}
        fi = float(np.mean(0.5 * ((lv["V3"] - lv["first1"]) + (lv["rgf1"] - lv["gf1"]))))
        rg = float(np.mean(0.5 * ((lv["V3"] - lv["rgf1"]) + (lv["first1"] - lv["gf1"]))))
        inter = float(np.mean((lv["V3"] - lv["first1"]) - (lv["rgf1"] - lv["gf1"])))
        means = " ".join(f"{float(np.mean(2 ** lv[a])):.2f}" for a in ("V3", "rgf1", "first1", "gf1"))
        rows.append([label, s, f"{fi:+.2f}", f"{rg:+.2f}", f"{inter:+.2f}", means])
print(table(["window", "seed", "FI effect", "RG effect", "interaction", "mean lead V3 rgf1 first1 gf1"], rows))

# where the change sits: numerator and denominator, mean over events 4-19
print("\n  Numerator (max stage-0 score) and denominator (max outside), geometric mean over events 4-19")
rows = []
for s in SEEDS:
    for arm in ARMS:
        imps = [runs[arm][s]["growth"][k]["first_order_improvements"] for k in range(4, 20)]
        numerator = np.exp(np.mean([np.log(max(v[i] for i in STAGE0)) for v in imps]))
        denominator = np.exp(np.mean([np.log(max(v[i] for i in OTHERS)) for v in imps]))
        rows.append([s, arm, f"{numerator:.4g}", f"{denominator:.4g}", f"{numerator / denominator:.3f}"])
print(table(["seed", "arm", "stage-0 max", "outside max", "ratio"], rows))

# realised leads, B2 runs
print("\n  Supplementary: realised leads in the B2 runs (line_search_all), events 1-19:")
print("  count above 1 in eval / train mode, and events with score lead > 1 whose realised lead is <= 1")
rows = []
for arm in ("rgf1", "first1"):
    for s in SEEDS:
        growth = runs[arm][s]["growth"]
        ev = [realised_lead(g, "eval") for g in growth]
        tr = [realised_lead(g, "train") for g in growth]
        above_e = sum(1 for k in range(1, 20) if ev[k] is not None and ev[k] > 1)
        above_t = sum(1 for k in range(1, 20) if tr[k] is not None and tr[k] > 1)
        undefined = sum(1 for k in range(1, 20) if ev[k] is None) , sum(1 for k in range(1, 20) if tr[k] is None)
        score_above = [k for k in range(1, 20) if leads[arm][s][k] > 1]
        contradicted_e = sum(1 for k in score_above if ev[k] is not None and ev[k] <= 1)
        contradicted_t = sum(1 for k in score_above if tr[k] is not None and tr[k] <= 1)
        rows.append([arm, s, counts[arm][s], f"{above_e} | {above_t}", f"{undefined[0]} | {undefined[1]}",
                     f"{contradicted_e}/{len(score_above)} | {contradicted_t}/{len(score_above)}",
                     f"{ev[0]:.2f} | {tr[0]:.2f}" if ev[0] is not None and tr[0] is not None else "-"])
print(table(["arm", "seed", "#score>1", "#realised>1 eval|train", "undefined eval|train",
             "score>1 but realised<=1 eval|train", "event-0 realised eval|train"], rows))
for arm in ("rgf1", "first1"):
    for s in SEEDS:
        growth = runs[arm][s]["growth"]
        ev = [realised_lead(g, "eval") for g in growth]
        tr = [realised_lead(g, "train") for g in growth]
        print(f"    {arm:6s} seed {s} realised eval : " + " ".join(num(v, 2) if v is not None else "-" for v in ev))
        print(f"    {arm:6s} seed {s} realised train: " + " ".join(num(v, 2) if v is not None else "-" for v in tr))

print("\n  Largest score lead over events 4-19 (event), per seed")
for arm in ARMS:
    text = []
    for s in SEEDS:
        values = leads[arm][s][4:20]
        k = int(np.argmax(values)) + 4
        text.append(f"{max(values):.2f} (e{k})")
    print(f"    {arm:8s} " + " / ".join(text))

print("\n  Indication for B6 only (question 1 owns the trigger): in the B2 runs, events 0-19, how often the")
print("  top layer by score differs from the top layer by realised drop, and how often the stage call")
print("  (stage 0 on top or not) differs; drop = loss_before - loss_best_eval (eval) or")
print("  loss_before_train - loss_best_train_installed (train)")
rows = []
for arm in ("rgf1", "first1"):
    for s in SEEDS:
        top_e = top_t = stage_e = stage_t = 0
        for g in runs[arm][s]["growth"]:
            search = g["line_search_all"]
            imp = g["first_order_improvements"]
            top_score = int(np.argmax(imp))
            drops_e = [search["loss_before_eval"] - v for v in search["loss_best_eval"]]
            drops_t = [search["loss_before_train"] - v for v in search["loss_best_train_installed"]]
            top_e += int(np.argmax(drops_e)) != top_score
            top_t += int(np.argmax(drops_t)) != top_score
            score_stage0 = top_score in STAGE0
            stage_e += (int(np.argmax(drops_e)) in STAGE0) != score_stage0
            stage_t += (int(np.argmax(drops_t)) in STAGE0) != score_stage0
        rows.append([arm, s, f"{top_e}/20", f"{top_t}/20", f"{stage_e}/20", f"{stage_t}/20"])
print(table(["arm", "seed", "top layer differs eval", "train", "stage call differs eval", "train"], rows))

# ---------------------------------------------------------------------------
# 2. accuracy
# ---------------------------------------------------------------------------

section("2. Final test accuracy (final_test, %) and the 2x2 contrasts (pt)")
accuracy = {arm: [100 * runs[arm][s]["final_test"]["accuracy"] for s in SEEDS] for arm in ARMS}
rows = []
for arm in ARMS:
    m, sd = mean_sd(accuracy[arm])
    params = [runs[arm][s]["final_parameters"] for s in SEEDS]
    train_loss = [runs[arm][s]["epochs"][-1]["train_loss"] for s in SEEDS]
    train_acc = [100 * runs[arm][s]["epochs"][-1]["train_accuracy"] for s in SEEDS]
    rows.append([arm, " / ".join(f"{v:.2f}" for v in accuracy[arm]), f"{m:.2f} +- {sd:.2f}",
                 " / ".join(f"{p / 1e6:.3f}" for p in params),
                 " / ".join(f"{v:.4f}" for v in train_loss),
                 " / ".join(f"{v:.2f}" for v in train_acc)])
print(table(["arm", "test acc s0/s1/s2", "mean +- sd", "final params (M)", "epoch-50 train loss",
             "epoch-50 train acc %"], rows))


def diff(a: str, b: str) -> list[float]:
    """Per-seed accuracy difference a - b in points."""
    return [accuracy[a][i] - accuracy[b][i] for i in range(3)]


contrasts = {
    "first1 - gf1  (cost of tiny regrowths, first install at 1)": diff("first1", "gf1"),
    "rgf1 - gf1    (cost of a tiny first install, regrowths at 1)": diff("rgf1", "gf1"),
    "V3 - first1   (cost of a tiny first install, regrowths tiny)": diff("V3", "first1"),
    "V3 - rgf1     (cost of tiny regrowths, first install tiny)": diff("V3", "rgf1"),
    "gf1 - baseline": diff("gf1", "baseline"),
    "V3 - gf1      (both tiny against both at 1)": diff("V3", "gf1"),
    "V3 - baseline": diff("V3", "baseline"),
    "first1 - baseline": diff("first1", "baseline"),
    "rgf1 - baseline": diff("rgf1", "baseline"),
}
print()
for label, values in contrasts.items():
    print(f"  {label:62s} {fmt_ms(values)}")
cost_rg = diff("first1", "gf1")
cost_fi = diff("rgf1", "gf1")
total = diff("V3", "gf1")
summed = [cost_rg[i] + cost_fi[i] for i in range(3)]
interaction = [total[i] - summed[i] for i in range(3)]
print()
print("  Additivity: V3 - gf1 against (first1 - gf1) + (rgf1 - gf1)")
print(f"    V3 - gf1                         {fmt_ms(total)}")
print(f"    sum of the two single costs      {fmt_ms(summed)}")
print(f"    interaction = V3 - first1 - rgf1 + gf1  {fmt_ms(interaction)}")
print("    share of V3 - gf1 carried by each single cost (per seed):")
print("      tiny regrowths alone (first1 - gf1)/(V3 - gf1): "
      + " / ".join(f"{cost_rg[i] / total[i]:.2f}" for i in range(3)))
print("      tiny first install alone (rgf1 - gf1)/(V3 - gf1): "
      + " / ".join(f"{cost_fi[i] / total[i]:.2f}" for i in range(3)))
print("    sum of the single costs over V3 - gf1 (1 = additive): "
      + " / ".join(f"{summed[i] / total[i]:.2f}" for i in range(3)))
print("    tiny first install in each context: with gain-1 regrowths (rgf1 - gf1) "
      + fmt_ms(cost_fi) + "; with tiny regrowths (V3 - first1) " + fmt_ms(diff("V3", "first1")))
print("    tiny regrowths in each context: with a gain-1 first install (first1 - gf1) "
      + fmt_ms(cost_rg) + "; with a tiny first install (V3 - rgf1) " + fmt_ms(diff("V3", "rgf1")))
print("    main effects (average over the other factor's two levels):")
fi_main = [0.5 * ((accuracy["V3"][i] - accuracy["first1"][i]) + (accuracy["rgf1"][i] - accuracy["gf1"][i])) for i in range(3)]
rg_main = [0.5 * ((accuracy["V3"][i] - accuracy["rgf1"][i]) + (accuracy["first1"][i] - accuracy["gf1"][i])) for i in range(3)]
print(f"      tiny first install: {fmt_ms(fi_main)}")
print(f"      tiny regrowths:     {fmt_ms(rg_main)}")

print("\n  Test accuracy at a few epochs (%), seeds 0 / 1 / 2 (one-epoch snapshots, noisy)")
rows = []
for epoch in (8, 16, 24, 32, 40, 50):
    row = [epoch]
    for arm in ARMS:
        row.append(" / ".join(f"{100 * runs[arm][s]['epochs'][epoch - 1]['test_accuracy']:.2f}" for s in SEEDS))
    rows.append(row)
print(table(["epoch"] + list(ARMS), rows))
print("\n  Train loss at a few epochs, seeds 0 / 1 / 2")
rows = []
for epoch in (8, 16, 24, 32, 40, 50):
    row = [epoch]
    for arm in ARMS:
        row.append(" / ".join(f"{runs[arm][s]['epochs'][epoch - 1]['train_loss']:.4f}" for s in SEEDS))
    rows.append(row)
print(table(["epoch"] + list(ARMS), rows))

# ---------------------------------------------------------------------------
# 3. mechanism
# ---------------------------------------------------------------------------

section("3. Mechanism: channel gains (median |gamma| of an event's channels)")

print("3a. First install of Stage 0 Block 0 (event 0, channels 0-31): median |gamma| at install")
print("    (growth[0].channels_installed, after any floor) and in the epoch records (before that epoch's growth)")
EPOCHS_A = (3, 4, 6, 8, 10, 12, 16, 20, 24, 30, 40, 50)
for s in SEEDS:
    rows = []
    for arm in ARMS:
        run = runs[arm][s]
        row = [arm, num(run["growth"][0]["channels_installed"]["gain_new"])]
        for epoch in EPOCHS_A:
            entry = channel_record(run, epoch, 0)
            row.append(num(None if entry is None else entry["gain_new"], 3))
        rows.append(row)
    print(f"\n  seed {s}")
    print(table(["arm", "install"] + [f"ep{e}" for e in EPOCHS_A], rows))

print("\n  Event-0 channels at epoch 50: median |gamma|, fan-out, eval gain, dead fraction (per-channel where logged)")
rows = []
for arm in ARMS:
    for s in SEEDS:
        entry = channel_record(runs[arm][s], 50, 0)
        dead, method = is_dead(entry)
        rows.append([arm, s, num(entry["gain_new"]), num(entry["fan_out_new"]), num(entry.get("eval_gain_new")),
                     num(dead_fraction(entry), 2) if dead_fraction(entry) is not None else f"dead={dead} ({method})"])
print(table(["arm", "seed", "gain", "fan-out", "eval gain", "dead fraction"], rows))

print("\n  Event-0 gain growth factor ep4/install and ep8/install, and ep50/install")
rows = []
for arm in ARMS:
    text = []
    for s in SEEDS:
        run = runs[arm][s]
        g0 = run["growth"][0]["channels_installed"]["gain_new"]
        g4 = channel_record(run, 4, 0)["gain_new"]
        g8 = channel_record(run, 8, 0)["gain_new"]
        g50 = channel_record(run, 50, 0)["gain_new"]
        text.append(f"x{g4 / g0:.2f} x{g8 / g0:.2f} x{g50 / g0:.2f}")
    rows.append([arm] + text)
print(table(["arm", "seed 0", "seed 1", "seed 2"], rows))

print("\n  Other first installs (blocks opened after event 0): median |gamma| at install, +2 epochs, epoch 50")
rows = []
for arm in ARMS:
    for s in SEEDS:
        run = runs[arm][s]
        for k, g in enumerate(run["growth"]):
            if k == 0 or g["channel_range"][0] != 0:
                continue
            e = 2 * (k + 1)
            plus2 = channel_record(run, e + 2, k)
            end = channel_record(run, 50, k)
            dead, method = is_dead(end)
            rows.append([arm, s, k, LAYER_NAMES[g["layer_index"]], num(g["amplitude"], 3),
                         num(g["channels_installed"]["gain_new"]), num(plus2["gain_new"] if plus2 else None),
                         num(end["gain_new"] if end else None), f"{dead} ({method})"])
print(table(["arm", "seed", "event", "layer", "s*", "gain@install", "gain +2", "gain ep50", "dead ep50"], rows))


def regrowth_rows(arm: str, s: int) -> list[dict[str, Any]]:
    """One record per regrowth event of a run: gains, fan-outs and dead flags over time."""
    run = runs[arm][s]
    out = []
    for k, g in enumerate(run["growth"]):
        if g["channel_range"][0] == 0:
            continue
        e = 2 * (k + 1)
        installed = g["channels_installed"]
        plus1 = channel_record(run, e + 1, k)
        plus2 = channel_record(run, e + 2, k)
        end = channel_record(run, 50, k)
        next_same = k + 1 < 20 and run["growth"][k + 1]["layer_index"] == g["layer_index"]
        after_next = after_growth_record(run, k + 1, k) if k + 1 < 20 else None
        floor = g.get("gain_floor") or {}
        out.append({
            "event": k, "layer": g["layer_index"], "s": g["amplitude"], "added": g["added_neurons"],
            "factor": floor.get("factor_median") if floor.get("raised", 0) else None,
            "gain_install": installed["gain_new"], "fan_install": installed["fan_out_new"],
            "gain_p1": None if plus1 is None else plus1["gain_new"],
            "gain_p2": None if plus2 is None else plus2["gain_new"],
            "fan_p2": None if plus2 is None else plus2["fan_out_new"],
            "gain_end": None if end is None else end["gain_new"],
            "fan_end": None if end is None else end["fan_out_new"],
            "dead_p1": is_dead(plus1), "dead_p2": is_dead(plus2), "dead_end": is_dead(end),
            "next_same": next_same,
            "next_s": run["growth"][k + 1]["amplitude"] if k + 1 < 20 else None,
            "fan_after_next": None if after_next is None else after_next["fan_out_new"],
            "gain_after_next": None if after_next is None else after_next["gain_new"],
            "dead_after_next": is_dead(after_next),
        })
    return out


regrowths = {arm: {s: regrowth_rows(arm, s) for s in SEEDS} for arm in ARMS}

print("\n3b. Regrowths per arm and seed: median over the run's regrowths of the median |gamma| at install,")
print("    at +1 and +2 epochs (+2 = record just before the next growth), and at epoch 50; dead counts")
print("    (half or more of the channels with beta/|gamma| < -3; 'proxy' in round-2 runs) and collapse")
print("    (gain at +2 below half the install gain)")
rows = []
for arm in ARMS:
    for s in SEEDS:
        rr = regrowths[arm][s]
        n = len(rr)
        med = lambda key: float(np.median([r[key] for r in rr if r[key] is not None]))  # noqa: E731
        dead_p1 = sum(1 for r in rr if r["dead_p1"][0])
        dead_p2 = sum(1 for r in rr if r["dead_p2"][0])
        dead_end = sum(1 for r in rr if r["dead_end"][0])
        method = rr[0]["dead_end"][1]
        collapse = sum(1 for r in rr if r["gain_p2"] is not None and r["gain_p2"] < 0.5 * r["gain_install"])
        rows.append([arm, s, n, num(med("gain_install")), num(med("gain_p1")), num(med("gain_p2")),
                     num(med("gain_end")), f"{dead_p1}/{n}", f"{dead_p2}/{n}", f"{dead_end}/{n}", method,
                     f"{collapse}/{n}"])
print(table(["arm", "seed", "n", "gain@install", "gain +1", "gain +2", "gain ep50", "dead +1", "dead +2",
             "dead ep50", "dead method", "collapse"], rows))


def proxy_dead(entry: dict[str, Any] | None) -> bool | None:
    """Round-2 proxy: median beta / median |gamma| < -3."""
    if entry is None or not entry.get("gain_new") or entry.get("bias_new") is None:
        return None
    return entry["bias_new"] / entry["gain_new"] < -3


print("\n  Same dead counts with the round-2 proxy (median beta / median |gamma| < -3) for every arm, so V3 and")
print("  the baseline compare like for like: dead at +1, +2, epoch 50")
rows = []
totals = {}
for arm in ARMS:
    text = []
    pooled = [0, 0]
    for s in SEEDS:
        run = runs[arm][s]
        n = 0
        flags = [0, 0, 0]
        for k, g in enumerate(run["growth"]):
            if g["channel_range"][0] == 0:
                continue
            n += 1
            e = 2 * (k + 1)
            for i, epoch in enumerate((e + 1, e + 2, 50)):
                if proxy_dead(channel_record(run, epoch, k)):
                    flags[i] += 1
        pooled[0] += flags[2]
        pooled[1] += n
        text.append(f"{flags[0]}/{n}, {flags[1]}/{n}, {flags[2]}/{n}")
    totals[arm] = pooled
    rows.append([arm] + text)
print(table(["arm", "seed 0", "seed 1", "seed 2"], rows))
print("  proxy-dead at epoch 50, pooled over seeds: " + ", ".join(f"{a} {d}/{n}" for a, (d, n) in totals.items()))

print("\n  Same, split by block (stage-0 regrowths, i.e. layers 0/4, against regrowths elsewhere): dead at ep50 and")
print("  median gain at ep50")
rows = []
for arm in ARMS:
    for s in SEEDS:
        rr = regrowths[arm][s]
        in0 = [r for r in rr if r["layer"] in STAGE0]
        out0 = [r for r in rr if r["layer"] not in STAGE0]
        def summary(group: list[dict[str, Any]]) -> str:
            if not group:
                return "none"
            dead = sum(1 for r in group if r["dead_end"][0])
            gain = float(np.median([r["gain_end"] for r in group]))
            return f"{dead}/{len(group)} dead, gain {num(gain)}"
        rows.append([arm, s, summary(in0), summary(out0)])
print(table(["arm", "seed", "stage-0 regrowths", "other regrowths"], rows))

print("\n  Per-regrowth detail for first1 and rgf1 (and V3 for comparison): s*, floor factor, gains, dead flags.")
print("  'next' = the next event grows the same block (s* of that next event); 'fan x' = fan-out right after")
print("  the next growth over the fan-out at +2 (round-4 runs only)")
for arm in ("V3", "first1", "rgf1"):
    for s in SEEDS:
        rows = []
        for r in regrowths[arm][s]:
            fan_jump = ((r["fan_after_next"] / r["fan_p2"])
                        if (r["next_same"] and r["fan_after_next"] is not None and r["fan_p2"]) else None)
            rows.append([
                r["event"], LAYER_NAMES[r["layer"]], r["added"], num(r["s"], 3),
                "-" if r["factor"] is None else f"{r['factor']:.1f}",
                num(r["gain_install"]), num(r["gain_p1"]), num(r["gain_p2"]), num(r["gain_end"]),
                {True: "D", False: ".", None: "-"}[r["dead_p2"][0]],
                {True: "D", False: ".", None: "-"}[r["dead_end"][0]],
                (f"yes s*={num(r['next_s'], 3)}" if r["next_same"] else "no"),
                "-" if fan_jump is None else f"x{fan_jump:.2f}",
                {True: "D", False: ".", None: "-"}[r["dead_after_next"][0]],
            ])
        print(f"\n  {arm} seed {s}")
        print(table(["ev", "layer", "n", "s*", "factor", "g@inst", "g+1", "g+2", "g ep50", "dead+2", "dead50",
                     "next same block", "fan x", "dead after next"], rows))

print("\n3c. Kill at the block's next growth (round-4 runs): regrowths followed by a growth of the same block,")
print("    split by the next growth's s*; dead at +2 (before the next growth) and at the next record")
print("    (+1 after the next growth, = this regrowth's +3), per arm")
for arm in ("first1", "rgf1"):
    rows = []
    for s in SEEDS:
        rr = regrowths[arm][s]
        run = runs[arm][s]
        for threshold_label, test in (("next s* >= 1", lambda x: x >= 1), ("next s* < 1", lambda x: x < 1)):
            group = [r for r in rr if r["next_same"] and test(r["next_s"])]
            if not group:
                rows.append([s, threshold_label, 0, "-", "-", "-"])
                continue
            dead_before = sum(1 for r in group if r["dead_p2"][0])
            dead_after = 0
            for r in group:
                e = 2 * (r["event"] + 1)
                entry = channel_record(run, e + 3, r["event"])
                if is_dead(entry)[0]:
                    dead_after += 1
            jumps = [r["fan_after_next"] / r["fan_p2"] for r in group if r["fan_after_next"] and r["fan_p2"]]
            rows.append([s, threshold_label, len(group), f"{dead_before}/{len(group)}", f"{dead_after}/{len(group)}",
                         f"x{np.median(jumps):.3f} (x{min(jumps):.3f}-x{max(jumps):.3f})" if jumps else "-"])
    print(f"\n  {arm}")
    print(table(["seed", "group", "n", "dead before next", "dead at next record", "fan-out jump at next growth"], rows))

print("\n3d. Final ablation (B2 runs): accuracy cost of zeroing a group's conv2 fan-out (pt = reference -")
print("    ablated), raw running statistics and after recalibrating BatchNorm on 50 training batches")
rows = []
for arm in ("first1", "rgf1"):
    for s in SEEDS:
        ablation = runs[arm][s]["final_ablation"]
        reference = ablation["reference"]
        for group, result in ablation["groups"].items():
            if "same_as" in result and result["same_as"]:
                resolved = ablation["groups"][result["same_as"]]
                label = f"(= {result['same_as']})"
            else:
                resolved, label = result, ""
            raw = 100 * (reference["accuracy"] - resolved["accuracy"])
            recal = 100 * (reference["recalibrated_accuracy"] - resolved["recalibrated_accuracy"])
            rows.append([arm, s, group + label, len(result["events"]), resolved["channels"],
                         f"{100 * reference['accuracy']:.2f}", f"{100 * reference['recalibrated_accuracy']:.2f}",
                         f"{raw:+.2f}", f"{recal:+.2f}"])
print(table(["arm", "seed", "group", "events", "channels", "ref acc", "ref recal acc", "cost raw pt",
             "cost recal pt"], rows))
print("\n  Event 0 alone (first install of S0B0): cost raw | recalibrated (pt)")
for arm in ("first1", "rgf1"):
    text = []
    for s in SEEDS:
        ablation = runs[arm][s]["final_ablation"]
        reference = ablation["reference"]
        entry = next(e for e in ablation["events"] if e["events"] == [0])
        text.append(f"{100 * (reference['accuracy'] - entry['accuracy']):+.2f} | "
                    f"{100 * (reference['recalibrated_accuracy'] - entry['recalibrated_accuracy']):+.2f}")
    print(f"    {arm:6s} " + "   ".join(f"seed {s}: {t}" for s, t in zip(SEEDS, text)))
print("\n  Regrowths alone, the largest single-event cost (raw pt) and how many single regrowths cost >= 0.1 pt raw")
for arm in ("first1", "rgf1"):
    text = []
    for s in SEEDS:
        ablation = runs[arm][s]["final_ablation"]
        reference = ablation["reference"]
        firsts = set(ablation["groups"]["first_installs"]["events"])
        costs = [(100 * (reference["accuracy"] - e["accuracy"]), e["events"][0]) for e in ablation["events"]
                 if e["events"][0] not in firsts]
        big = sum(1 for c, _ in costs if c >= 0.1)
        top = max(costs)
        text.append(f"seed {s}: max {top[0]:+.2f} (event {top[1]}), >= 0.1 pt: {big}/{len(costs)}")
    print(f"    {arm:6s} " + "; ".join(text))

# ---------------------------------------------------------------------------
# 4. stage A's early look against the full runs
# ---------------------------------------------------------------------------

section("4. Stage A's early look (events 1-3) against the full runs (events 1-19)")
print("  The B2 runs equal their A2 probes through epoch 8 (section 0), so events 0-3 are the same numbers.")
rows = []
for arm in ("V3", "rgf1", "first1", "gf1", "baseline"):
    early = [sum(1 for k in range(1, 4) if leads[arm][s][k] > 1) for s in SEEDS]
    late = [sum(1 for k in range(4, 20) if leads[arm][s][k] > 1) for s in SEEDS]
    full = [counts[arm][s] for s in SEEDS]
    mean_early = [float(np.exp(np.mean(np.log(leads[arm][s][1:4])))) for s in SEEDS]
    mean_late = [float(np.exp(np.mean(np.log(leads[arm][s][4:20])))) for s in SEEDS]
    rows.append([arm, " / ".join(map(str, early)), " / ".join(map(str, late)), " / ".join(map(str, full)),
                 " / ".join(f"{v:.2f}" for v in mean_early), " / ".join(f"{v:.2f}" for v in mean_late)])
print(table(["arm", "#>1 ev1-3", "#>1 ev4-19", "#>1 ev1-19", "geo-mean lead ev1-3", "geo-mean lead ev4-19"], rows))

print("\n  Ranking of the arms by geometric-mean score lead, per seed: events 1-3 against events 4-19")
for s in SEEDS:
    early = sorted(ARMS, key=lambda a: -float(np.mean(np.log(leads[a][s][1:4]))))
    late = sorted(ARMS, key=lambda a: -float(np.mean(np.log(leads[a][s][4:20]))))
    print(f"    seed {s}: ev1-3 {' > '.join(early)};  ev4-19 {' > '.join(late)}")

print("\n  Event-3 lead against the mean lead over events 4-19 (does the last early lead carry on?)")
rows = []
for arm in ARMS:
    rows.append([arm] + [f"{leads[arm][s][3]:.2f} -> {float(np.mean(leads[arm][s][4:20])):.2f}" for s in SEEDS])
print(table(["arm", "seed 0", "seed 1", "seed 2"], rows))

print("\n  Epoch-8 snapshot (= A2/A1 probes) against the final result: test accuracy % and train loss")
rows = []
for arm in ARMS:
    acc8 = [100 * runs[arm][s]["epochs"][7]["test_accuracy"] for s in SEEDS]
    loss8 = [runs[arm][s]["epochs"][7]["train_loss"] for s in SEEDS]
    rows.append([arm, " / ".join(f"{v:.2f}" for v in acc8), " / ".join(f"{v:.4f}" for v in loss8),
                 " / ".join(f"{v:.2f}" for v in accuracy[arm])])
print(table(["arm", "test acc ep8", "train loss ep8", "final test acc"], rows))
print("\n  2x2 on epoch-8 train loss (positive = the floor lowers it) against the 2x2 on final accuracy")
for s in SEEDS:
    i = s
    l8 = {a: runs[a][s]["epochs"][7]["train_loss"] for a in ("V3", "rgf1", "first1", "gf1")}
    fi8 = 0.5 * ((l8["V3"] - l8["first1"]) + (l8["rgf1"] - l8["gf1"]))
    rg8 = 0.5 * ((l8["V3"] - l8["rgf1"]) + (l8["first1"] - l8["gf1"]))
    print(f"    seed {s}: ep8 train loss, first-install effect {fi8:+.4f}, regrowth effect {rg8:+.4f}; "
          f"final acc main effects: tiny first install {fi_main[i]:+.2f} pt, tiny regrowths {rg_main[i]:+.2f} pt")

# ---------------------------------------------------------------------------
# M. markdown
# ---------------------------------------------------------------------------

section("M. Markdown summary")
print("\n| arm | first install | regrowths | #lead>1, ev 1-19 (s0/s1/s2) | #lead>1, ev 1-3 | final acc % (s0/s1/s2) | mean +- sd |")
print("|---|---|---|---|---|---|---|")
cells = {"V3": ("tiny", "tiny"), "rgf1": ("tiny", "1"), "first1": ("1", "tiny"), "gf1": ("1", "1"),
         "baseline": ("baseline", "baseline")}
for arm in ARMS:
    m, sd = mean_sd(accuracy[arm])
    early = [sum(1 for k in range(1, 4) if leads[arm][s][k] > 1) for s in SEEDS]
    print(f"| {arm} | {cells[arm][0]} | {cells[arm][1]} | {' / '.join(str(counts[arm][s]) for s in SEEDS)} | "
          f"{' / '.join(map(str, early))} | {' / '.join(f'{v:.2f}' for v in accuracy[arm])} | {m:.2f} +- {sd:.2f} |")
print("\n| contrast (pt) | s0 / s1 / s2 | mean +- sd |")
print("|---|---|---|")
for label, values in list(contrasts.items()) + [("sum (first1-gf1)+(rgf1-gf1)", summed),
                                                  ("interaction V3-first1-rgf1+gf1", interaction)]:
    m, sd = mean_sd(values)
    print(f"| {label.split('(')[0].strip() if '(' in label and not label.startswith('sum') and not label.startswith('interaction') else label} | "
          f"{' / '.join(f'{v:+.2f}' for v in values)} | {m:+.2f} +- {sd:.2f} |")
