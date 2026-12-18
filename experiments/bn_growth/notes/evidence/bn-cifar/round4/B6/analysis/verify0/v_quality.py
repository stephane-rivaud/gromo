"""Independent verification of B6 data-quality claims C12-C15 (read-only on evidence)."""
import json
import math
import statistics as st
from pathlib import Path

EV = Path("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar")
SHORT = ["S0B0", "S1B0", "S2B0", "S3B0", "S0B1", "S1B1", "S2B1", "S3B1"]


def ld(p):
    with open(p) as f:
        return json.load(f)


def bpath(v, s, m):
    return EV / f"round4/B6/runs/resnet18_adam_{v}_eval_seed{s}_lsall_seldrop-{m}.json"


def ppath(v, s):
    return EV / f"followup/results/resnet18_adam_{v}_eval_seed{s}.json"


def cpath(v, m):
    return EV / f"round4/B6/checks/resnet18_adam_{v}_eval_seed0_lsall_seldrop-{m}_stop2.json"


def diffs(a, b, path="", skip=(), common=False):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in skip:
                continue
            if (k in a) != (k in b):
                if not common:
                    out.append(f"{path}.{k} only in {'A' if k in a else 'B'}")
                continue
            out += diffs(a[k], b[k], f"{path}.{k}", skip, common)
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path} len {len(a)} vs {len(b)}"]
        for i, (x, y) in enumerate(zip(a, b)):
            out += diffs(x, y, f"{path}[{i}]", skip, common)
        return out
    if type(a) is not type(b):
        return [f"{path}: type {a!r} vs {b!r}"]
    if isinstance(a, float):
        if math.isnan(a) and math.isnan(b):
            return []
        if repr(a) != repr(b):
            return [f"{path}: {a!r} vs {b!r}"]
        return []
    if a != b:
        return [f"{path}: {a!r} vs {b!r}"]
    return []


out = []
P = out.append
runs = {(v, m, s): ld(bpath(v, s, m)) for v in ("V3", "baseline") for m in ("train", "eval") for s in (0, 1, 2)}

P("== C12 quality ==")
sel_counts = {}
n_events = 0
n_alleligible = 0
neg_chosen = 0
match = 0
drops_exact = 0
elig_exact = 0
forced_any = 0
rej_any = 0
max_ie = 0.0
max_it = 0.0
max_ie2 = 0.0
max_it2 = 0.0
coinc = {}
for (v, m, s), r in runs.items():
    c = r["config"]
    epochs = r["epochs"]
    g = r["growth"]
    cfg_ok = (c["select_by"] == f"drop-{m}" and c["held_out_search"] is True and c["line_search_all"] is True
              and c["variant"] == v and c["seed"] == s and c["optimizer"] == "adam" and c["scoring"] == "eval"
              and c["force_layers"] is None and c["force_from_run"] is None and c.get("identity_gain_floor") is None
              and c["epochs"] == 50 and c.get("stop_after_epoch") is None and c.get("protect_regrowth_fanout") is None)
    P(f"{v} {m} s{s}: status {r['status']} n_epochs {len(epochs)} last_epoch {epochs[-1]['epoch']} n_events {len(g)} "
      f"event_epochs {[e['epoch'] for e in g] == list(range(2, 41, 2))} rejected_events {r['rejected_events']} cfg_ok {cfg_ok} "
      f"idx {c['followup_index']} force_source_dir {c['force_source_dir']} gain_floor_scope {c.get('gain_floor_scope')} keep_opt {c.get('keep_optimizer_state')}")
    co = 0
    for i, e in enumerate(g):
        n_events += 1
        ls = e["line_search_all"]
        sel = e["selection"]
        sel_counts[sel["selected_by"]] = sel_counts.get(sel["selected_by"], 0) + 1
        forced_any += bool(e["forced"])
        rej_any += bool(e["rejected"])
        if m == "train":
            drops = [ls["loss_before_train"] - x for x in ls["loss_best_train_installed"]]
        else:
            drops = [ls["loss_before_eval"] - x for x in ls["loss_best_eval"]]
        elig = [j for j in range(8) if ls["best_amplitude"][j] > 0]
        n_alleligible += len(elig) == 8
        best = max(drops[j] for j in elig)
        choice = min(j for j in elig if drops[j] == best)
        match += choice == e["layer_index"]
        drops_exact += all(repr(a) == repr(b) for a, b in zip(drops, sel["drops"])) and len(sel["drops"]) == 8
        elig_exact += elig == sel["eligible"]
        neg_chosen += drops[e["layer_index"]] < 0
        if sel["mode"] != m:
            P(f"  mode mismatch event {i}: {sel['mode']}")
        # installed - search
        max_ie = max(max_ie, abs(ls["chosen_installed_minus_search_eval"]))
        max_it = max(max_it, abs(ls["chosen_installed_minus_search_train"]))
        li = e["layer_index"]
        max_ie2 = max(max_ie2, abs(e["loss_installed_eval"] - ls["loss_best_eval"][li]))
        max_it2 = max(max_it2, abs(e["loss_installed_train"] - ls["loss_best_train_installed"][li]))
        # free choice: lowest argmax of first-order improvements
        fo = e["first_order_improvements"]
        fc = min(j for j in range(8) if fo[j] == max(fo))
        if fc != e["free_choice_index"]:
            P(f"  free choice mismatch {v} {m} {s} ev {i}: {fc} vs {e['free_choice_index']}")
        co += e["free_choice_index"] == e["layer_index"]
        if e["amplitude"] != ls["best_amplitude"][li]:
            P(f"  amplitude mismatch {v} {m} {s} ev {i}")
        if e["added_neurons"] != ls["added_neurons"][li]:
            P(f"  added_neurons mismatch {v} {m} {s} ev {i}")
    coinc[(v, m)] = coinc.get((v, m), 0) + co
P(f"events {n_events}; selected_by {sel_counts}; all 8 eligible {n_alleligible}; chosen drop < 0: {neg_chosen}; "
  f"rule match {match}; drops bit-exact {drops_exact}; eligible exact {elig_exact}; forced {forced_any}; rejected {rej_any}")
P(f"max |chosen_installed_minus_search| eval {max_ie:.3e} train {max_it:.3e}; recomputed installed-best eval {max_ie2:.3e} train {max_it2:.3e}")
P(f"coincidence drop choice == TINY: {coinc}")

P("\n== C13 prechecks ==")
for v in ("V3", "baseline"):
    for m in ("train", "eval"):
        p = ld(cpath(v, m))
        f = runs[(v, m, 0)]
        d_ep = diffs(p["epochs"][:2], f["epochs"][:2], skip={"seconds"})
        d_gr = diffs(p["growth"][0], f["growth"][0], skip={"seconds"})
        d_init = diffs([p["initial_parameters"], p["initial_test"]], [f["initial_parameters"], f["initial_test"]])
        d_cfg = diffs(p["config"], f["config"])
        d_env = diffs(p["environment"], f["environment"])
        # also with no skip
        d_ep_all = diffs(p["epochs"][:2], f["epochs"][:2])
        d_gr_all = diffs(p["growth"][0], f["growth"][0])
        P(f"{v} {m}: n_ep {len(p['epochs'])} n_gr {len(p['growth'])} status {p['status']} diffs epochs {len(d_ep)} growth0 {len(d_gr)} init {len(d_init)} "
          f"(without skipping seconds: epochs {len(d_ep_all)}, growth {len(d_gr_all)})")
        P(f"   cfg diffs: {d_cfg}")
        P(f"   env diffs: {d_env}")
        P(f"   growth0 has line_search_all {'line_search_all' in p['growth'][0]} selection {'selection' in p['growth'][0]} "
          f"held_out keys {[k for k in p['growth'][0]['line_search_all'] if k.startswith('held_out')]}")
        P(f"   memory keys equal: {[ (p['epochs'][i]['peak_memory_gib'] == f['epochs'][i]['peak_memory_gib'], p['epochs'][i]['peak_memory_train_gib'] == f['epochs'][i]['peak_memory_train_gib']) for i in range(2)]} growth peak {p['growth'][0]['peak_memory_gib'] == f['growth'][0]['peak_memory_gib']}")

P("\n== C14 partners ==")
PRE = ["first_order_improvements", "parameter_update_decreases", "new_neuron_improvements", "loss_before_eval", "loss_before_train", "free_choice_index"]
for (v, m, s), r in runs.items():
    pt = ld(ppath(v, s))
    d12 = diffs(pt["epochs"][:2], r["epochs"][:2], skip={"seconds"}, common=True)
    d12mem = [x for x in d12 if "memory" in x]
    pre0 = [k for k in PRE if repr(pt["growth"][0][k]) != repr(r["growth"][0][k])]
    first_div = None
    for i in range(20):
        if pt["growth"][i]["layer_index"] != r["growth"][i]["layer_index"]:
            first_div = i
            break
    msg = (f"{v} {m} s{s}: partner sha {pt['environment']['gromo_sha'][:8]} epochs1-2 diffs(common, no seconds) {len(d12)} {d12[:3]} "
           f"ev0 pre-choice diffs {pre0} partner ev0 {SHORT[pt['growth'][0]['layer_index']]} TINY {SHORT[r['growth'][0]['free_choice_index']]} "
           f"first choice divergence at event {first_div}")
    P(msg)
    if first_div and first_div > 0:
        # check identical through event 0 and epochs 3-4 and event-1 pre-choice
        dg0 = diffs(pt["growth"][0], r["growth"][0], skip={"seconds"}, common=True)
        d34 = diffs(pt["epochs"][:4], r["epochs"][:4], skip={"seconds"}, common=True)
        pre1 = [k for k in PRE if repr(pt["growth"][1][k]) != repr(r["growth"][1][k])]
        P(f"    growth0 common diffs {len(dg0)} {dg0[:5]}; epochs1-4 common diffs {len(d34)} {d34[:3]}; ev1 pre-choice diffs {pre1}; "
          f"ev1 chosen {SHORT[r['growth'][1]['layer_index']]} partner {SHORT[pt['growth'][1]['layer_index']]}")

P("\n== C15 timing ==")
mins = {}
for (v, m, s), r in runs.items():
    mins[(v, m, s)] = r["seconds"] / 60
    pk = max([e["peak_memory_gib"] for e in r["epochs"]] + [e["peak_memory_train_gib"] for e in r["epochs"]] + [g["peak_memory_gib"] for g in r["growth"]])
    P(f"{v} {m} s{s}: {r['seconds']/60:.2f} min host {r['environment']['host']} gpu {r['environment']['gpu']} peak {pk:.3f} sha {r['environment']['gromo_sha'][:8]}")
allm = list(mins.values())
P(f"all: min {min(allm):.2f} max {max(allm):.2f} median {st.median(allm):.2f}; runs > 60 min: {[k for k,x in mins.items() if x > 60]}")
for m in ("train", "eval"):
    x = [mins[k] for k in mins if k[1] == m]
    P(f"drop-{m}: {min(x):.2f}-{max(x):.2f} min, total {sum(x)/60:.3f} GPU-h")
P(f"total {sum(allm)/60:.3f} GPU-h")
peaks = [max([e["peak_memory_gib"] for e in r["epochs"]] + [e["peak_memory_train_gib"] for e in r["epochs"]] + [g["peak_memory_gib"] for g in r["growth"]]) for r in runs.values()]
P(f"peak memory {min(peaks):.3f}-{max(peaks):.3f} GiB; hosts {sorted(set(r['environment']['host'] for r in runs.values()))}; gpus {set(r['environment']['gpu'] for r in runs.values())}")
lsa = [e["line_search_all"]["seconds"] for r in runs.values() for e in r["growth"]]
gs = [e["seconds"] for r in runs.values() for e in r["growth"]]
P(f"all-candidate search s: median {st.median(lsa):.1f} max {max(lsa):.1f}; growth event s: median {st.median(gs):.1f} max {max(gs):.1f}")
pm = []
for v in ("V3", "baseline"):
    for s in (0, 1, 2):
        pt = ld(ppath(v, s))
        pm.append(pt["seconds"] / 60)
        P(f"partner {v} s{s}: {pt['seconds']/60:.2f} min {pt['environment']['gpu']}")
P(f"partners {min(pm):.2f}-{max(pm):.2f} min")

Path(__file__).with_suffix(".txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
