"""Precise SDs for rounding checks and event-0 ties."""
import json, statistics as st
from pathlib import Path
EV = Path("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar")
def ld(p): return json.load(open(p))
def acc(p): return 100*ld(p)["final_test"]["accuracy"]
b=lambda v,s,m: EV/f"round4/B6/runs/resnet18_adam_{v}_eval_seed{s}_lsall_seldrop-{m}.json"
pa=lambda v,s: EV/f"followup/results/resnet18_adam_{v}_eval_seed{s}.json"
g=lambda s: EV/f"round3/results/resnet18_adam_V3_eval_seed{s}_gf1.json"
def show(lbl, d): print(lbl, [round(x,6) for x in d], "mean %.5f sd %.5f" % (st.mean(d), st.stdev(d)))
show("V3d-V3 eval", [acc(b("V3",s,"eval"))-acc(pa("V3",s)) for s in range(3)])
show("V3d-V3 train", [acc(b("V3",s,"train"))-acc(pa("V3",s)) for s in range(3)])
show("V3-B score", [acc(pa("V3",s))-acc(pa("baseline",s)) for s in range(3)])
show("Bd-gf1 eval", [acc(b("baseline",s,"eval"))-acc(g(s)) for s in range(3)])
show("Bd-gf1 train", [acc(b("baseline",s,"train"))-acc(g(s)) for s in range(3)])
show("gf1-B", [acc(g(s))-acc(pa("baseline",s)) for s in range(3)])
show("V3d-Bd eval", [acc(b("V3",s,"eval"))-acc(b("baseline",s,"eval")) for s in range(3)])
for v in ("V3","baseline"):
  for m in ("train","eval"):
    for s in range(3):
      e=ld(b(v,s,m))["growth"][0]
      print(v,m,s,"ev0 drops", [round(x,6) for x in e["selection"]["drops"]], "chosen", e["layer_index"], "fo", [round(x,5) for x in e["first_order_improvements"]])
