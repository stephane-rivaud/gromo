import json, sys, glob, collections
from pathlib import Path
root = Path(sys.argv[1])
by = collections.defaultdict(list)
for f in sorted(root.rglob("*.json")):
    try:
        d = json.loads(f.read_text())
    except Exception:
        continue
    if not isinstance(d, dict) or "growth" not in d:
        continue
    variant = d.get("config", {}).get("variant")
    seen = set()
    for e, g in enumerate(d["growth"]):
        s = g.get("line_search_all")
        if not s or "chosen_installed_minus_search_eval" not in s:
            continue
        first = not (g.get("channel_range") and g["channel_range"][0] > 0)
        by[(variant, first)].append((s["chosen_installed_minus_search_eval"], s["chosen_installed_minus_search_train"], g["layer_index"], e, f.name))
for k, v in sorted(by.items(), key=str):
    ev = [x[0] for x in v]; tr = [x[1] for x in v if x[1] is not None]
    print(k, "n", len(v), "eval zero", sum(x == 0 for x in ev), "train zero", sum(x == 0 for x in tr), "distinct eval", len(set(ev)))
    # event 0 values by layer
    e0 = [(x[2], x[0], x[1], x[4]) for x in v if x[3] == 0]
    c = collections.Counter((l, a, b) for l, a, b, _ in e0)
    for (l, a, b), n in sorted(c.items(), key=str)[:20]:
        print("   e0 layer", l, "eval", a, "train", b, "count", n)
