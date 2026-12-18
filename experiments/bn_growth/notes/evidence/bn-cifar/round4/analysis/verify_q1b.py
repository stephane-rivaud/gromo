"""Independent verification of question 1 (score against realised drop) on the 9 stage-B runs.

Reads only the JSON files. Writes nothing but stdout (redirect to verify_q1b.txt).

Definitions (from the round-4 plan and the task text):
- score lead S = max(FO[0], FO[4]) / max(FO[1,2,3,5,6,7]);
- drop_eval[i] = loss_before_eval - loss_best_eval[i];
- drop_train[i] = loss_before_train - loss_best_train_installed[i];
- realised lead R = max(drop[0], drop[4]) / max(drop[others]).
- layer agreement: argmax sets of FO and of drop intersect (ties within 1e-12 relative).
- stage agreement, binary reading: (best FO in stage 0) == (best drop in stage 0).
- stage agreement, 4-way reading: stage of best FO == stage of best drop.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np

ROOT = Path("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar")
STAGE_B = ROOT / "round4" / "stageB"
STAGE_A = ROOT / "round4" / "stageA"
ROUND2 = ROOT / "followup" / "results"
ROUND3 = ROOT / "round3" / "results"

ARMS = {
    "first1": "resnet18_adam_V3_eval_seed{s}_fgf1_replay-V3_lsall",
    "rgf1": "resnet18_adam_V3_eval_seed{s}_rgf1_replay-V3_lsall",
    "SGD gf1": "resnet18_sgd_V3_eval_seed{s}_gf1_replay-adam-V3_lsall",
}
STAGE0 = (0, 4)
OTHERS = (1, 2, 3, 5, 6, 7)
STAGE_OF = {0: 0, 1: 1, 2: 2, 3: 3, 4: 0, 5: 1, 6: 2, 7: 3}
DEPTH_OF = {0: 0, 4: 1, 1: 2, 5: 3, 2: 4, 6: 5, 3: 6, 7: 7}
NAME = {0: "S0B0", 1: "S1B0", 2: "S2B0", 3: "S3B0", 4: "S0B1", 5: "S1B1", 6: "S2B1", 7: "S3B1"}


def argmax_set(values: list[float]) -> set[int]:
    """Indices equal to the maximum (exact equality; the 0/4 tie is bitwise)."""
    best = max(values)
    return {index for index, value in enumerate(values) if value == best}


def lead(values: list[float]) -> tuple[float | None, float, float]:
    """Return (ratio or None when the denominator is not positive, numerator, denominator)."""
    numerator = max(values[i] for i in STAGE0)
    denominator = max(values[i] for i in OTHERS)
    ratio = numerator / denominator if denominator > 0 else None
    return ratio, numerator, denominator


def above_one(numerator: float, denominator: float) -> bool:
    """Stage 0 strictly ahead: numerator > denominator (equivalent to ratio > 1 when den > 0)."""
    return numerator > denominator


def load(name: str, directory: Path = STAGE_B) -> dict | None:
    path = directory / f"{name}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def event_rows(run: dict) -> list[dict]:
    rows = []
    for k, growth in enumerate(run["growth"]):
        search = growth.get("line_search_all")
        fo = growth["first_order_improvements"]
        row = {"k": k, "fo": fo, "layer": growth["layer_index"], "free": growth["free_choice_index"],
               "forced": growth["forced"], "rejected": growth["rejected"], "epoch": growth.get("epoch")}
        if search is None:
            row["missing"] = True
            rows.append(row)
            continue
        drops = {
            "eval": [search["loss_before_eval"] - v for v in search["loss_best_eval"]],
            "train": [search["loss_before_train"] - v for v in search["loss_best_train_installed"]],
        }
        row["drops"] = drops
        row["search"] = search
        row["S"] = lead(fo)
        row["R"] = {mode: lead(d) for mode, d in drops.items()}
        score_set = argmax_set(fo)
        row["score_set"] = score_set
        row["drop_set"] = {mode: argmax_set(d) for mode, d in drops.items()}
        row["layer_agree"] = {mode: bool(score_set & row["drop_set"][mode]) for mode in drops}
        s_stage0 = above_one(row["S"][1], row["S"][2])
        row["S_stage0"] = s_stage0
        row["R_stage0"] = {mode: above_one(row["R"][mode][1], row["R"][mode][2]) for mode in drops}
        row["stage_agree"] = {mode: s_stage0 == row["R_stage0"][mode] for mode in drops}
        score_stages = {STAGE_OF[i] for i in score_set}
        row["stage4_agree"] = {mode: bool(score_stages & {STAGE_OF[i] for i in row["drop_set"][mode]})
                               for mode in drops}
        rows.append(row)
    return rows


def fmt_ratio(r):
    return "n/a" if r is None else f"{r:.3f}"


def main() -> None:
    runs: dict[tuple[str, int], dict] = {}
    for arm, pattern in ARMS.items():
        for seed in range(3):
            name = pattern.format(s=seed)
            data = load(name)
            if data is None:
                print(f"MISSING {name}")
                continue
            assert data["config"]["seed"] == seed, (name, data["config"]["seed"])
            runs[(arm, seed)] = data

    print("== data checks ==")
    rows_by_run: dict[tuple[str, int], list[dict]] = {}
    for (arm, seed), data in runs.items():
        rows = event_rows(data)
        rows_by_run[(arm, seed)] = rows
        n_events = len(rows)
        missing = sum(1 for r in rows if r.get("missing"))
        n_forced = sum(1 for r in rows if r["forced"])
        n_rej = sum(1 for r in rows if r["rejected"])
        free_ok = all(r["free"] in argmax_set(r["fo"]) for r in rows)
        # round-2 V3 sequence
        source = load(f"resnet18_adam_V3_eval_seed{seed}", ROUND2)
        src_seq = [g["layer_index"] for g in source["growth"]] if source else None
        seq = [r["layer"] for r in rows]
        print(f"{arm:8s} s{seed}: status={data['status']} cfg_seed={data['config']['seed']} opt={data['config']['optimizer']} "
              f"floor={data['config']['identity_gain_floor']} scope={data['config']['gain_floor_scope']} events={n_events} "
              f"missing_lsall={missing} forced={n_forced} rejected={n_rej} free=argmaxFO:{free_ok} seq==r2V3:{seq == src_seq} "
              f"floor_raised_events={sum(1 for g in data['growth'] if g.get('gain_floor') and g['gain_floor']['raised'] > 0)}")
        # amplitudes start at 0, curve[0] == loss_before_eval, chosen curve == main line search
        for r, g in zip(rows, data["growth"]):
            s = r["search"]
            assert s["amplitudes"][0] == 0.0
            for i in range(8):
                if s["curves"][i][0] != s["loss_before_eval"]:
                    print(f"  curve[0] != loss_before_eval: {arm} s{seed} e{r['k']} layer {i}: {s['curves'][i][0]} vs {s['loss_before_eval']}")
            if s["curves"][r["layer"]] != g["line_search"]:
                print(f"  chosen curve != line_search {arm} s{seed} e{r['k']}")
            if s["best_amplitude"][r["layer"]] != g["amplitude"]:
                print(f"  chosen s* differs {arm} s{seed} e{r['k']}")
            if s["loss_before_eval"] != g["loss_before_eval"] or s["loss_before_train"] != g["loss_before_train"]:
                print(f"  loss_before differs {arm} s{seed} e{r['k']}")
            if s["loss_best_train_installed"] != s["loss_best_train"]:
                print(f"  installed != loss_best_train {arm} s{seed} e{r['k']}")
            if s["mode"] != "eval":
                print(f"  search mode {s['mode']}")

    all_keys = [(arm, seed) for arm in ARMS for seed in range(3) if (arm, seed) in rows_by_run]

    def windows(rows, w):
        return [r for r in rows if (w == "e0-19" or r["k"] >= 1)]

    print("\n== per-event table ==")
    for key in all_keys:
        arm, seed = key
        for r in rows_by_run[key]:
            rs = r["R"]
            print(f"{arm:8s} s{seed} e{r['k']:2d} grown={NAME[r['layer']]} bestFO={'/'.join(NAME[i] for i in sorted(r['score_set']))} "
                  f"S={fmt_ratio(r['S'][0])} Re={fmt_ratio(rs['eval'][0])} Rt={fmt_ratio(rs['train'][0])} "
                  f"bestE={'/'.join(NAME[i] for i in sorted(r['drop_set']['eval']))} bestT={'/'.join(NAME[i] for i in sorted(r['drop_set']['train']))} "
                  f"Lagree e/t={int(r['layer_agree']['eval'])}/{int(r['layer_agree']['train'])} "
                  f"Sagree e/t={int(r['stage_agree']['eval'])}/{int(r['stage_agree']['train'])} "
                  f"S4agree e/t={int(r['stage4_agree']['eval'])}/{int(r['stage4_agree']['train'])}")

    print("\n== disagreement counts ==")
    for w in ("e0-19", "e1-19"):
        for kind in ("layer_agree", "stage_agree", "stage4_agree"):
            for mode in ("eval", "train"):
                pooled_n = pooled_d = 0
                parts = []
                runs_over30 = 0
                for arm in ARMS:
                    arm_n = arm_d = 0
                    per_seed = []
                    for seed in range(3):
                        rows = windows(rows_by_run[(arm, seed)], w)
                        d = sum(1 for r in rows if not r[kind][mode])
                        per_seed.append(d)
                        arm_n += len(rows)
                        arm_d += d
                        if d / len(rows) >= 0.30:
                            runs_over30 += 1
                    pooled_n += arm_n
                    pooled_d += arm_d
                    parts.append(f"{arm} {'/'.join(map(str, per_seed))} ({arm_d}/{arm_n}={100*arm_d/arm_n:.1f}%)")
                print(f"{w} {kind:12s} {mode:5s}: " + "; ".join(parts) +
                      f"; all {pooled_d}/{pooled_n}={100*pooled_d/pooled_n:.1f}%; runs>=30%: {runs_over30}/9")

    # unique decisions: first1 and rgf1 share event 0 per seed
    print("\n== unique decisions (drop rgf1 event 0) ==")
    for kind in ("layer_agree", "stage_agree"):
        for mode in ("eval", "train"):
            n = d = 0
            for key in all_keys:
                for r in rows_by_run[key]:
                    if key[0] == "rgf1" and r["k"] == 0:
                        continue
                    n += 1
                    d += not r[kind][mode]
            print(f"{kind} {mode}: {d}/{n} = {100*d/n:.1f}%")
    # check event 0 identical between first1 and rgf1
    for seed in range(3):
        a = rows_by_run[("first1", seed)][0]
        b = rows_by_run[("rgf1", seed)][0]
        same = a["fo"] == b["fo"] and a["search"]["loss_best_eval"] == b["search"]["loss_best_eval"] and a["search"]["loss_best_train_installed"] == b["search"]["loss_best_train_installed"]
        a1 = rows_by_run[("first1", seed)][1]
        b1 = rows_by_run[("rgf1", seed)][1]
        same1 = a1["fo"] == b1["fo"]
        print(f"seed {seed}: first1/rgf1 event 0 identical: {same}; event 1 FO identical: {same1}")

    print("\n== event bins, pooled ==")
    bins = [("e0", 0, 0), ("e1-4", 1, 4), ("e5-9", 5, 9), ("e10-14", 10, 14), ("e15-19", 15, 19)]
    for label, lo, hi in bins:
        sel = [r for key in all_keys for r in rows_by_run[key] if lo <= r["k"] <= hi]
        out = []
        for kind in ("layer_agree", "stage_agree"):
            for mode in ("eval", "train"):
                out.append(f"{sum(1 for r in sel if not r[kind][mode])}/{len(sel)}")
        print(f"{label}: layer e {out[0]}, layer t {out[1]}, stage e {out[2]}, stage t {out[3]}")

    print("\n== direction at layer-level disagreements ==")
    for mode in ("eval", "train"):
        for arm in ARMS:
            deeper = shallower = 0
            score_layers: dict[str, int] = {}
            drop_layers: dict[str, int] = {}
            drop_only = score_only = 0
            for seed in range(3):
                for r in rows_by_run[(arm, seed)]:
                    if r["R_stage0"][mode] and not r["S_stage0"]:
                        drop_only += 1
                    if r["S_stage0"] and not r["R_stage0"][mode]:
                        score_only += 1
                    if r["layer_agree"][mode]:
                        continue
                    sset = r["score_set"]
                    dset = r["drop_set"][mode]
                    for i in sset:
                        score_layers[NAME[i]] = score_layers.get(NAME[i], 0) + 1 / len(sset)
                    for i in dset:
                        drop_layers[NAME[i]] = drop_layers.get(NAME[i], 0) + 1 / len(dset)
                    sd = [DEPTH_OF[i] for i in sset]
                    dd = [DEPTH_OF[i] for i in dset]
                    if min(dd) > max(sd):
                        deeper += 1
                    elif max(dd) < min(sd):
                        shallower += 1
                    else:
                        print(f"   ambiguous depth {arm} e{r['k']} {sset} {dset}")
            print(f"{mode} {arm}: deeper/shallower {deeper}/{shallower}; stage0 first drop-only/score-only {drop_only}/{score_only}")
            print(f"    score: {sorted(score_layers.items(), key=lambda x: -x[1])}")
            print(f"    drop : {sorted(drop_layers.items(), key=lambda x: -x[1])}")
    # all-run eval
    for mode in ("eval", "train"):
        deeper = shallower = 0
        for key in all_keys:
            for r in rows_by_run[key]:
                if r["layer_agree"][mode]:
                    continue
                sd = [DEPTH_OF[i] for i in r["score_set"]]
                dd = [DEPTH_OF[i] for i in r["drop_set"][mode]]
                deeper += min(dd) > max(sd)
                shallower += max(dd) < min(sd)
        print(f"{mode} all 9: deeper {deeper}, shallower {shallower}")

    print("\n== rgf1 events 1-4 train: deeper vs shallower ==")
    deeper = shallower = dis = 0
    for seed in range(3):
        for r in rows_by_run[("rgf1", seed)]:
            if 1 <= r["k"] <= 4 and not r["layer_agree"]["train"]:
                dis += 1
                sd = [DEPTH_OF[i] for i in r["score_set"]]
                dd = [DEPTH_OF[i] for i in r["drop_set"]["train"]]
                deeper += min(dd) > max(sd)
                shallower += max(dd) < min(sd)
    print(f"disagreements {dis}, deeper {deeper}, shallower {shallower}")

    print("\n== most frequent best-scored and best-drop layers per run ==")
    for key in all_keys:
        rows = rows_by_run[key]
        sc: dict[int, int] = {}
        for r in rows:
            for i in r["score_set"]:
                sc[i] = sc.get(i, 0) + 1
        out = [f"score top {NAME[max(sc, key=sc.get)]} {max(sc.values())}"]
        for mode in ("eval", "train"):
            dc: dict[int, int] = {}
            for r in rows:
                for i in r["drop_set"][mode]:
                    dc[i] = dc.get(i, 0) + 1
            out.append(f"{mode} top {NAME[max(dc, key=dc.get)]} {max(dc.values())}")
        print(key, "; ".join(out))

    print("\n== event 0, Adam (first1) and SGD gf1 ==")
    for arm in ("first1", "SGD gf1"):
        for seed in range(3):
            r = rows_by_run[(arm, seed)][0]
            print(f"{arm} s{seed}: S={fmt_ratio(r['S'][0])} Re={fmt_ratio(r['R']['eval'][0])} Rt={fmt_ratio(r['R']['train'][0])} "
                  f"bestE={sorted(NAME[i] for i in r['drop_set']['eval'])} bestT={sorted(NAME[i] for i in r['drop_set']['train'])}")

    print("\n== rgf1 event 1 best layers ==")
    for seed in range(3):
        r = rows_by_run[("rgf1", seed)][1]
        print(f"rgf1 s{seed} e1: S={fmt_ratio(r['S'][0])} bestE={sorted(NAME[i] for i in r['drop_set']['eval'])} bestT={sorted(NAME[i] for i in r['drop_set']['train'])} "
              f"Re={fmt_ratio(r['R']['eval'][0])} Rt={fmt_ratio(r['R']['train'][0])}")

    print("\n== selection-artefact extension (events 1-19, S > 1.5) ==")
    for arm in ("first1", "rgf1"):
        for mode in ("eval", "train"):
            seeds_meet = 0
            for seed in range(3):
                q = [r for r in rows_by_run[(arm, seed)] if r["k"] >= 1 and r["S"][0] is not None and r["S"][0] > 1.5]
                below = [r for r in q if not above_one(r["R"][mode][1], r["R"][mode][2])]
                meets = len(q) > 0 and len(below) >= len(q) / 2
                seeds_meet += meets
                print(f"{arm} {mode} s{seed}: qualifying events {[r['k'] for r in q]} S={[round(r['S'][0], 3) for r in q]} "
                      f"R={[fmt_ratio(r['R'][mode][0]) for r in q]} below1={len(below)}/{len(q)} meets={meets}")
            print(f"  {arm} {mode}: seeds meeting {seeds_meet}/3")

    print("\n== S>1 vs R>1, events 1-19 ==")
    for arm in ARMS:
        for mode in ("eval", "train"):
            sel = [r for seed in range(3) for r in rows_by_run[(arm, seed)] if r["k"] >= 1]
            s1 = [r for r in sel if r["S_stage0"]]
            r1 = [r for r in sel if r["R_stage0"][mode]]
            both = [r for r in sel if r["S_stage0"] and r["R_stage0"][mode]]
            print(f"{arm} {mode}: n={len(sel)} S>1 {len(s1)} R>1 {len(r1)} both {len(both)}; S>1 events {[ (r['k']) for r in s1]}")
    for arm in ("first1", "rgf1"):
        for seed in range(3):
            print(arm, seed, "S>1 at", [r["k"] for r in rows_by_run[(arm, seed)] if r["S_stage0"]],
                  "S>1.5 at", [r["k"] for r in rows_by_run[(arm, seed)] if r["S"][0] > 1.5])

    print("\n== miss sizes at layer-level disagreements ==")
    for mode in ("eval", "train"):
        pooled = []
        pooled_abs = []
        pooled_nonneg = []
        for arm in ARMS:
            rel = []
            absl = []
            nonneg = []
            undefined = 0
            mx = None
            for seed in range(3):
                for r in rows_by_run[(arm, seed)]:
                    if r["layer_agree"][mode]:
                        continue
                    d = r["drops"][mode]
                    best = max(d)
                    chosen = max(d[i] for i in r["score_set"])  # tie in score: both tied layers have the same drop?
                    if best <= 0:
                        undefined += 1
                        continue
                    x = (best - chosen) / best
                    rel.append(x)
                    absl.append(best - chosen)
                    if chosen >= 0:
                        nonneg.append(x)
                    if mx is None or x > mx[0]:
                        mx = (x, seed, r["k"])
            pooled += rel
            pooled_abs += absl
            pooled_nonneg += nonneg
            print(f"{mode} {arm}: n={len(rel)} (+{undefined} undefined) median={100*statistics.median(rel):.1f}% max={100*mx[0]:.1f}% (s{mx[1]} e{mx[2]}) "
                  f"max(chosen drop>=0)={100*max(nonneg):.1f}% median abs={statistics.median(absl):.4f}")
        q = np.percentile(pooled, [25, 50, 75])
        print(f"{mode} all: n={len(pooled)} median={100*q[1]:.1f}% IQR {100*q[0]:.1f}-{100*q[2]:.1f}% max={100*max(pooled):.1f}% "
              f"max(chosen>=0)={100*max(pooled_nonneg):.1f}% median abs={statistics.median(pooled_abs):.4f}")
    # check score-tie layers give equal drops
    for key in all_keys:
        for r in rows_by_run[key]:
            if len(r["score_set"]) > 1:
                for mode in ("eval", "train"):
                    vals = {r["drops"][mode][i] for i in r["score_set"]}
                    if len(vals) > 1:
                        print("score tie with different drops", key, r["k"], mode, vals)

    print("\n== robustness: misses > 25% of best drop, counted over all events ==")
    for mode in ("eval", "train"):
        c = 0
        n = 0
        for key in all_keys:
            for r in rows_by_run[key]:
                n += 1
                if r["layer_agree"][mode]:
                    continue
                d = r["drops"][mode]
                best = max(d)
                chosen = max(d[i] for i in r["score_set"])
                if best > 0 and (best - chosen) / best > 0.25:
                    c += 1
        print(f"{mode}: {c}/{n} = {100*c/n:.1f}%")

    print("\n== edge cases ==")
    min_fo = min(min(r["fo"]) for key in all_keys for r in rows_by_run[key])
    print(f"min FO over all 1440: {min_fo:.3g}")
    for mode in ("eval", "train"):
        neg = sum(1 for key in all_keys for r in rows_by_run[key] for v in r["drops"][mode] if v < 0)
        zero = sum(1 for key in all_keys for r in rows_by_run[key] for v in r["drops"][mode] if v == 0)
        den_nonpos = [(key, r["k"], r["R"][mode][1], r["R"][mode][2]) for key in all_keys for r in rows_by_run[key] if r["R"][mode][2] <= 0]
        num_neg = [(key, r["k"]) for key in all_keys for r in rows_by_run[key] if r["R"][mode][1] < 0]
        chosen_neg = sum(1 for key in all_keys for r in rows_by_run[key] if max(r["drops"][mode][i] for i in r["score_set"]) < 0)
        print(f"{mode}: negative drops {neg}, zero drops {zero}, den<=0 {den_nonpos}, num<0 at {num_neg}, best-scored drop <0 at {chosen_neg} events")
    for key in all_keys:
        for r in rows_by_run[key]:
            if r["R"]["train"][2] <= 0:
                print("den<=0 event drops train:", key, r["k"], [round(v, 5) for v in r["drops"]["train"]],
                      "score set", r["score_set"], "drop set", r["drop_set"]["train"],
                      "layer agree", r["layer_agree"]["train"], "stage agree", r["stage_agree"]["train"])
    ties = []
    for key in all_keys:
        for r in rows_by_run[key]:
            if len(r["score_set"]) > 1:
                ties.append(("score", key, r["k"], r["score_set"]))
            for mode in ("eval", "train"):
                if len(r["drop_set"][mode]) > 1:
                    ties.append((mode, key, r["k"], r["drop_set"][mode]))
    for t in ties:
        print("tie", t)

    print("\n== eval-best vs train-best ==")
    same_layer = same_stage0 = total = 0
    for key in all_keys:
        for r in rows_by_run[key]:
            total += 1
            same_layer += bool(r["drop_set"]["eval"] & r["drop_set"]["train"])
            same_stage0 += r["R_stage0"]["eval"] == r["R_stage0"]["train"]
    print(f"same layer {same_layer}/{total}, same stage-0 verdict {same_stage0}/{total}")
    for key in all_keys:
        gaps = []
        for r in rows_by_run[key]:
            d = sorted(r["drops"]["eval"], reverse=True)
            if d[0] > 0:
                gaps.append((d[0] - d[1]) / d[0])
        print(key, f"median top-2 eval gap {100*statistics.median(gaps):.1f}%  (with exact ties counted as 0)")
    # distinct-layer top-2 gap (excluding the exact 0/4 duplicate)
    for key in all_keys:
        gaps = []
        for r in rows_by_run[key]:
            d = sorted(set(r["drops"]["eval"]), reverse=True)
            if d[0] > 0:
                gaps.append((d[0] - d[1]) / d[0])
        print(key, f"median top-2 eval gap, distinct values {100*statistics.median(gaps):.1f}%")

    print("\n== sanity: chosen installed minus search ==")
    for field in ("chosen_installed_minus_search_eval", "chosen_installed_minus_search_train"):
        best = (0.0, None)
        best_nofloor = (0.0, None)
        rel = 0.0
        for key in all_keys:
            data = runs[key]
            for r, g in zip(rows_by_run[key], data["growth"]):
                v = r["search"][field]
                if v is None:
                    print("None", key, r["k"], field)
                    continue
                if abs(v) > best[0]:
                    best = (abs(v), (key, r["k"]))
                raised = g.get("gain_floor") and g["gain_floor"]["raised"] > 0
                if not raised and abs(v) > best_nofloor[0]:
                    best_nofloor = (abs(v), (key, r["k"]))
                mode = "eval" if field.endswith("eval") else "train"
                dd = r["drops"][mode][r["layer"]]
                if dd != 0:
                    rel = max(rel, abs(v) / abs(dd))
        n_nofloor = sum(1 for key in all_keys for g in runs[key]["growth"] if not (g.get("gain_floor") and g["gain_floor"]["raised"] > 0))
        print(f"{field}: max {best[0]:.3g} at {best[1]}; no-floor events ({n_nofloor}) max {best_nofloor[0]:.3g} at {best_nofloor[1]}; max relative to grown layer drop {rel:.2g}")

    # stage A layer-level disagreement (for the triggers paragraph)
    print("\n== stage A layer-level disagreement ==")
    n = de = dt = se = st = 0
    files = sorted(STAGE_A.glob("*.json"))
    for path in files:
        data = json.loads(path.read_text())
        for r in event_rows(data):
            if r.get("missing"):
                continue
            n += 1
            de += not r["layer_agree"]["eval"]
            dt += not r["layer_agree"]["train"]
            se += not r["stage_agree"]["eval"]
            st += not r["stage_agree"]["train"]
    print(f"stage A files {len(files)}, events {n}: layer eval {de} ({100*de/n:.1f}%), layer train {dt} ({100*dt/n:.1f}%), "
          f"stage eval {se} ({100*se/n:.1f}%), stage train {st} ({100*st/n:.1f}%)")


if __name__ == "__main__":
    main()


def extra() -> None:
    """Extra checks: timing of stage-0 disagreements, first forced != free event, precise medians."""
    print("\n== extra ==")
    for arm, pattern in ARMS.items():
        for seed in range(3):
            data = load(pattern.format(s=seed))
            rows = event_rows(data)
            first_diff = next((r["k"] for r in rows if r["layer"] not in argmax_set(r["fo"])), None)
            so = {m: [r["k"] for r in rows if r["S_stage0"] and not r["R_stage0"][m]] for m in ("eval", "train")}
            do = {m: [r["k"] for r in rows if r["R_stage0"][m] and not r["S_stage0"]] for m in ("eval", "train")}
            print(f"{arm} s{seed}: first forced!=free event {first_diff}; score-only stage0 eval {so['eval']} train {so['train']}; "
                  f"drop-only eval {do['eval']} train {do['train']}")
    abs_train = []
    gaps = {}
    for arm, pattern in ARMS.items():
        for seed in range(3):
            rows = event_rows(load(pattern.format(s=seed)))
            g = []
            for r in rows:
                d = r["drops"]["train"]
                if not r["layer_agree"]["train"] and max(d) > 0:
                    abs_train.append(max(d) - max(d[i] for i in r["score_set"]))
                de = sorted(r["drops"]["eval"], reverse=True)
                g.append((de[0] - de[1]) / de[0])
            gaps[(arm, seed)] = statistics.median(g)
    print(f"train median abs miss {statistics.median(abs_train):.6f} (n={len(abs_train)})")
    print("median top-2 eval gap per run:", {k: round(100 * v, 2) for k, v in gaps.items()})


if __name__ == "__main__":
    extra()


def chance_baseline() -> None:
    """Agreement expected if the selector ignored the drop: uniform random layer, and independent stage-0 verdicts."""
    print("\n== chance baselines ==")
    rows = [r for arm, p in ARMS.items() for s in range(3) for r in event_rows(load(p.format(s=s)))]
    n = len(rows)
    for mode in ("eval", "train"):
        expected_layer_agree = sum(len(r["drop_set"][mode]) / 8 for r in rows)
        observed_layer_agree = sum(r["layer_agree"][mode] for r in rows)
        p_s = sum(r["S_stage0"] for r in rows) / n
        p_r = sum(r["R_stage0"][mode] for r in rows) / n
        indep_dis = 1 - (p_s * p_r + (1 - p_s) * (1 - p_r))
        obs_dis = sum(not r["stage_agree"][mode] for r in rows) / n
        # always-not-stage-0 selector
        never0_dis = p_r
        print(f"{mode}: layer agreements observed {observed_layer_agree}/{n}, uniform-random expected {expected_layer_agree:.1f}/{n}; "
              f"stage: P(S>1)={p_s:.3f} P(R>1)={p_r:.3f}, disagreement observed {100*obs_dis:.1f}%, "
              f"independent {100*indep_dis:.1f}%, 'never stage 0' selector {100*never0_dis:.1f}%")
        # same with only events 1-19
        sub = [r for r in rows if r["k"] >= 1]
        p_s = sum(r["S_stage0"] for r in sub) / len(sub)
        p_r = sum(r["R_stage0"][mode] for r in sub) / len(sub)
        print(f"   e1-19: P(S>1)={p_s:.3f} P(R>1)={p_r:.3f}, independent disagreement {100*(1-(p_s*p_r+(1-p_s)*(1-p_r))):.1f}%, never-stage-0 {100*p_r:.1f}%")
    # Kendall tau between score and drop rankings, median per arm
    def kendall(a, b):
        c = d = 0
        for i in range(8):
            for j in range(i + 1, 8):
                x = (a[i] - a[j]) * (b[i] - b[j])
                c += x > 0
                d += x < 0
        return (c - d) / 28
    for arm, p in ARMS.items():
        for mode in ("eval", "train"):
            taus = [kendall(r["fo"], r["drops"][mode]) for s in range(3) for r in event_rows(load(p.format(s=s)))]
            print(f"Kendall tau score vs {mode} drop, {arm}: median {statistics.median(taus):.2f}, "
                  f"fraction tau<=0 {sum(t <= 0 for t in taus)}/{len(taus)}")


if __name__ == "__main__":
    chance_baseline()
