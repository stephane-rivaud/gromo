"""Gaps between the all-candidate search and the chosen layer's install, per arm."""
import glob, json, os, sys, collections
root = "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/round4"
rows = []
for path in sorted(glob.glob(f"{root}/stage[AB]/*.json")):
    d = json.load(open(path))
    run = os.path.basename(path)[:-5]
    prot = d["config"].get("protect_regrowth_fanout")
    for e, g in enumerate(d["growth"]):
        s = g.get("line_search_all")
        if s is None:
            continue
        rows.append((run, e, s["variant"], prot is not None and "protection" in g and g["protection"].get("protected_channels", 0) > 0,
                     s.get("chosen_installed_minus_search_eval"), s.get("chosen_installed_minus_search_train"),
                     g["layer_index"], g.get("gain_floor") is not None and g["gain_floor"].get("raised", 0) > 0,
                     s["added_neurons"][g["layer_index"]], g["channel_range"][0] if "channel_range" in g else None))
print("events", len(rows))
by = collections.defaultdict(list)
for r in rows:
    key = (r[2], "protected" if r[3] else "unprotected", "floored" if r[7] else "nofloor", "first" if r[9] == 0 else "regrowth")
    by[key].append(r)
for key, rs in sorted(by.items()):
    ev = [abs(r[4]) for r in rs if r[4] is not None]
    tr = [abs(r[5]) for r in rs if r[5] is not None]
    print(key, len(rs), "max|eval gap|=%.3g" % max(ev), "max|train gap|=%.3g" % (max(tr) if tr else float('nan')),
          "train exact 0:", sum(1 for x in tr if x == 0.0), "/", len(tr))
