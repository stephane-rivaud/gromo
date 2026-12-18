"""Summarise harness results per GROMO_BN_GROWTH variant.

Usage: python summarise_variants.py <out.json> <label=results.json> ...
For each run: max |installed - scored| over the grid amplitudes (s <= 2) in eval
and train mode, gap/scored_gain at s = 1, the mean new-channel RMS after the norm
over s relative to the raw unit-scale RMS (installed train mode) at s = 0.03, 1 and
s*, the line-search s* with its scored/installed losses, and the continuation from
s* (grown minus ungrown training loss: step 1, mean and max over the logged steps).
"""
import json
import sys


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def record_at(run, s):
    for record in run["amplitudes"]:
        if record["s"] == s:
            return record
    return None


def tagged(run, tag):
    for record in run["amplitudes"]:
        if tag in record["tags"]:
            return record
    return None


def fmt(value, spec=".3g"):
    return "-" if value is None else format(value, spec)


def summarise(path):
    data = json.load(open(path))
    rows = []
    for run in data["runs"]:
        grid = [r for r in run["amplitudes"] if ("grid" in r["tags"] or "evidence_point" in r["tags"]) and r["s"] <= 2.0]
        rel = lambda r, key: (None if r is None else mean(r["new_channel_rms_after_norm_over_s_relative_to_raw"][key] or [None]))
        r1 = record_at(run, 1.0)
        r003 = record_at(run, 0.03)
        star = tagged(run, "s_star_line_search")
        cont = run["continuation"].get("s_star_line_search")
        cont_tut = run["continuation"].get("s_star_tutorial_grid")
        def cont_stats(c):
            if c is None:
                return None
            diff = c["step_loss_difference_grown_minus_ungrown"][: c["n_logged_steps"]]
            return {
                "s": c["s"], "step1": diff[0], "mean": mean(diff), "max": max(diff),
                "eval_after_grown": c["grown"]["eval_loss_full_data_after_epoch"],
                "eval_after_ungrown": c["ungrown"]["eval_loss_full_data_after_epoch"],
            }
        rows.append({
            "model": run["model"], "bn": run["bn_setting"], "seed": run["seed"],
            "reference_source": (run["growth"].get("reference_moments") or {}).get("source"),
            "max_abs_gap_eval_grid": max(abs(r["gap_eval"]) for r in grid),
            "max_abs_gap_train_grid": max(abs(r["gap_train"]) for r in grid),
            "gap_over_gain_eval_s1": r1["gap_over_scored_gain_eval"],
            "gap_over_gain_train_s1": r1["gap_over_scored_gain_train"],
            "rms_rel_installed_train_s0.03": rel(r003, "installed_train"),
            "rms_rel_installed_train_s1": rel(r1, "installed_train"),
            "rms_rel_installed_eval_s1": rel(r1, "installed_eval"),
            "rms_rel_scored_train_s1": rel(r1, "scored_train"),
            "s_star": None if star is None else star["s"],
            "pre_eval": run["pre_growth"]["eval"], "pre_train": run["pre_growth"]["train"],
            "scored_eval_s_star": None if star is None else star["scored_eval"],
            "installed_eval_s_star": None if star is None else star["installed_eval"],
            "scored_train_s_star": None if star is None else star["scored_train"],
            "installed_train_s_star": None if star is None else star["installed_train"],
            "rms_rel_installed_train_s_star": rel(star, "installed_train"),
            "continuation_s_star": cont_stats(cont),
            "continuation_tutorial": cont_stats(cont_tut),
        })
    return rows


def main():
    out_path = sys.argv[1]
    summary = {}
    for arg in sys.argv[2:]:
        label, path = arg.split("=", 1)
        summary[label] = summarise(path)
    json.dump(summary, open(out_path, "w"), indent=1)
    for label, rows in summary.items():
        print(f"\n######## {label}")
        print(f"{'run':24s} {'max|gap|e':>9s} {'max|gap|t':>9s} {'g/g e s1':>8s} {'g/g t s1':>8s} "
              f"{'rms.03':>7s} {'rms1':>6s} {'rmsS*':>6s} {'s*':>7s} "
              f"{'pre_t':>8s} {'sc_t s*':>8s} {'in_t s*':>8s} {'sc_e s*':>8s} {'in_e s*':>8s} "
              f"{'c1 s*':>7s} {'cmean':>7s} {'cmax':>7s} {'c1 tut':>7s} {'cmean t':>7s}")
        for r in rows:
            c, ct = r["continuation_s_star"] or {}, r["continuation_tutorial"] or {}
            print(f"{r['model'] + ' ' + r['bn'][:5] + ' s' + str(r['seed']):24s} "
                  f"{fmt(r['max_abs_gap_eval_grid'], '9.1e')} {fmt(r['max_abs_gap_train_grid'], '9.1e')} "
                  f"{fmt(r['gap_over_gain_eval_s1'], '8.2f')} {fmt(r['gap_over_gain_train_s1'], '8.2f')} "
                  f"{fmt(r['rms_rel_installed_train_s0.03'], '7.2f')} {fmt(r['rms_rel_installed_train_s1'], '6.2f')} "
                  f"{fmt(r['rms_rel_installed_train_s_star'], '6.2f')} {fmt(r['s_star'], '7.3g')} "
                  f"{fmt(r['pre_train'], '8.5f')} {fmt(r['scored_train_s_star'], '8.5f')} {fmt(r['installed_train_s_star'], '8.5f')} "
                  f"{fmt(r['scored_eval_s_star'], '8.5f')} {fmt(r['installed_eval_s_star'], '8.5f')} "
                  f"{fmt(c.get('step1'), '+7.4f')} {fmt(c.get('mean'), '+7.4f')} {fmt(c.get('max'), '+7.4f')} "
                  f"{fmt(ct.get('step1'), '+7.4f')} {fmt(ct.get('mean'), '+7.4f')}")


if __name__ == "__main__":
    main()
