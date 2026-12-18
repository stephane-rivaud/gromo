"""Diff two {test id: outcome} JSON files. Usage: python diff_outcomes_json.py <base.json> <patched.json>"""
import json
import sys
from collections import Counter

base = json.load(open(sys.argv[1]))
patched = json.load(open(sys.argv[2]))
print(f"base: {len(base)} {dict(Counter(base.values()))}")
print(f"patched: {len(patched)} {dict(Counter(patched.values()))}")
for label, keys, src in (
    ("only in base", sorted(set(base) - set(patched)), base),
    ("only in patched", sorted(set(patched) - set(base)), patched),
):
    print(f"{label}: {len(keys)}")
    for k in keys:
        print("  ", k, src[k])
changed = sorted(k for k in set(base) & set(patched) if base[k] != patched[k])
print(f"changed outcome among {len(set(base) & set(patched))} common tests: {len(changed)}")
for k in changed:
    print("  ", k, base[k], "->", patched[k])
print("skipped (base):", sorted(k for k, v in base.items() if v == "skipped"))
