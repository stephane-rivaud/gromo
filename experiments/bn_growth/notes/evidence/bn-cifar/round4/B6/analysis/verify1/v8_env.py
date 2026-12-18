"""Commit of prechecks vs full runs."""
import json
from vcommon import CHK, B6ARMS, SEEDS, load
for p in sorted(CHK.glob("*_stop2.json")):
    d = json.loads(p.read_text()); print(p.name, d["environment"]["gromo_sha"][:10], d["environment"]["device"], d["environment"]["gpu"])
print({load(a, s)["environment"]["gromo_sha"][:10] for a in B6ARMS for s in SEEDS})
