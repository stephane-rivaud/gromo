"""Independent verification of B6 rule claims C1-C11 (read-only on evidence)."""
import json
import statistics as st
from pathlib import Path

EV = Path("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar")
SHORT = ["S0B0", "S1B0", "S2B0", "S3B0", "S0B1", "S1B1", "S2B1", "S3B1"]
COST = {0: 1154, 4: 1154, 1: 1730, 5: 2306, 2: 3458, 6: 4610, 3: 6914, 7: 9218}
INIT = 183754


def ld(p):
    with open(p) as f:
        return json.load(f)


def b6(v, s, m):
    return ld(EV / f"round4/B6/runs/resnet18_adam_{v}_eval_seed{s}_lsall_seldrop-{m}.json")


def partner(v, s):
    return ld(EV / f"followup/results/resnet18_adam_{v}_eval_seed{s}.json")


def gf1(s):
    return ld(EV / f"round3/results/resnet18_adam_V3_eval_seed{s}_gf1.json")


def summary(r):
    g = r["growth"]
    s0 = [i for i, e in enumerate(g) if e["layer_index"] % 4 == 0]
    s0_419 = [i for i in s0 if 4 <= i <= 19]
    ch_stage = [0, 0, 0, 0]
    par_stage = [0, 0, 0, 0]
    rej = 0
    acct_ok = True
    prev = None
    for i, e in enumerate(g):
        if e["rejected"]:
            rej += 1
            continue
        li = e["layer_index"]
        ch_stage[li % 4] += e["added_neurons"]
        par_stage[li % 4] += e["added_neurons"] * COST[li]
    s0ch = sum(g[i]["added_neurons"] for i in s0 if not g[i]["rejected"])
    return dict(n=len(g), s0=len(s0), s0_419=len(s0_419), s0ch=s0ch, ev0=SHORT[g[0]["layer_index"]],
                tiny0=SHORT[g[0].get("free_choice_index", g[0]["layer_index"])] if g[0].get("free_choice_index") is not None else None,
                rej=rej, rej_field=r.get("rejected_events"), ch=ch_stage, tot=sum(ch_stage), par=par_stage,
                acc=100 * r["final_test"]["accuracy"], fp=r["final_parameters"], ip=r.get("initial_parameters"),
                fp_recon=INIT + sum(par_stage))


def accounting(r):
    """Check every event's parameter increment equals cost x channels."""
    g = r["growth"]
    bad = []
    # 'parameters' in growth record = parameters after growth?
    prevp = r["initial_parameters"]
    eps = r["epochs"]
    for i, e in enumerate(g):
        ep = e["epoch"]
        # parameters before = epoch record at epoch ep (before growth?)
        before = [x for x in eps if x["epoch"] == ep][0]["parameters"]
        after = e["parameters"]
        inc = after - before
        if e["rejected"]:
            exp = 0
        else:
            exp = e["added_neurons"] * COST[e["layer_index"]]
        if inc != exp:
            bad.append((i, inc, exp))
    return bad


def ms(x):
    return st.mean(x), st.stdev(x)


out = []
P = out.append
runs = {}
for m in ("train", "eval"):
    for v in ("V3", "baseline"):
        for s in (0, 1, 2):
            runs[(v, m, s)] = b6(v, s, m)
for v in ("V3", "baseline"):
    for s in (0, 1, 2):
        runs[(v, "score", s)] = partner(v, s)
for s in (0, 1, 2):
    runs[("gf1", "score", s)] = gf1(s)

P("== Section 1: stage-0 counts etc ==")
S = {}
for k, r in runs.items():
    S[k] = summary(r)
    x = S[k]
    idx = r["config"].get("followup_index")
    P(f"{k}: idx {idx} n={x['n']} s0 {x['s0']} s0(4-19) {x['s0_419']} s0ch {x['s0ch']} ev0 {x['ev0']} tiny0 {x['tiny0']} "
      f"rej {x['rej']} rejfield {x['rej_field']} ch/stage {x['ch']} tot {x['tot']} par/stage {x['par']} acc {x['acc']:.2f} fp {x['fp']} recon {x['fp_recon']} ip {x['ip']}")
    P(f"    layer seq: {[SHORT[e['layer_index']] for e in r['growth']]}")
    P(f"    added: {[e['added_neurons'] for e in r['growth']]}")

P("\n== accounting ==")
for k, r in runs.items():
    try:
        bad = accounting(r)
    except Exception as exc:
        bad = f"ERR {exc}"
    P(f"{k}: bad={bad} fp==recon {S[k]['fp']==S[k]['fp_recon']} ip==INIT {S[k]['ip']==INIT}")

P("\n== Plan rule part 1 ==")
for m in ("train", "eval"):
    c = [S[("V3", m, s)]["s0"] for s in (0, 1, 2)]
    P(f"drop-{m}: V3 counts {c}; <=3 in {sum(x<=3 for x in c)}/3 -> {'HOLDS' if all(x<=3 for x in c) else 'DOES NOT HOLD'}")

P("\n== Comparator ==")
for key in ("s0", "s0_419"):
    for m in ("train", "eval"):
        art = surv = 0
        det = []
        for s in (0, 1, 2):
            a = S[("V3", m, s)][key]
            b = S[("baseline", m, s)][key]
            ia = a <= b + 2
            isv = a >= 6 and a >= b + 4
            art += ia
            surv += isv
            det.append(f"s{s} {a}/{b} ({a-b:+d}) art={ia} surv={isv}")
        verdict = "SELECTION ARTEFACT" if art == 3 else ("SURVIVES" if surv == 3 else "PARTIAL")
        P(f"{key} drop-{m}: {'; '.join(det)} -> {verdict}")

P("\n== Accuracy ==")
def acc(v, m):
    return [S[(v, m, s)]["acc"] for s in (0, 1, 2)]
for v in ("V3", "baseline", "gf1"):
    for m in ("train", "eval", "score"):
        if (v, m, 0) in S:
            P(f"{v} {m}: " + "/".join(f"{a:.2f}" for a in acc(v, m)))

def diff(a, b, label):
    d = [x - y for x, y in zip(a, b)]
    mu, sd = ms(d)
    signs = sum(x > 0 for x in d), sum(x < 0 for x in d)
    P(f"{label}: " + "/".join(f"{x:+.2f}" for x in d) + f" mean {mu:+.3f} sd {sd:.3f} (+{signs[0]}/-{signs[1]})")
    return d, mu

for m in ("train", "eval"):
    d, mu = diff(acc("baseline", m), acc("baseline", "score"), f"Bd-B drop-{m}")
    same = all(x > 0 for x in d) or all(x < 0 for x in d)
    P(f"   plan rule 2: |mean|>=1 {abs(mu)>=1} same sign {same} -> {'HOLDS' if abs(mu)>=1 and same else 'DOES NOT HOLD'}")
for m in ("train", "eval"):
    diff(acc("V3", m), acc("V3", "score"), f"V3d-V3 drop-{m}")
for m in ("train", "eval"):
    diff(acc("V3", m), acc("baseline", m), f"V3d-Bd drop-{m}")
diff(acc("V3", "score"), acc("baseline", "score"), "V3-B score")
diff(acc("gf1", "score"), acc("baseline", "score"), "gf1-B score")
for m in ("train", "eval"):
    diff(acc("V3", m), acc("gf1", "score"), f"V3d-gf1 drop-{m}")
    diff(acc("baseline", m), acc("gf1", "score"), f"Bd-gf1 drop-{m}")
for v in ("V3", "baseline"):
    diff(acc(v, "train"), acc(v, "eval"), f"{v} train-eval")

P("\n== Capacity ==")
def par(v, m):
    return [S[(v, m, s)]["fp"] for s in (0, 1, 2)]
for m in ("train", "eval"):
    for v in ("V3", "baseline"):
        a = par(v, m); b = par(v, "score")
        r_ = [x / y - 1 for x, y in zip(a, b)]
        n = sum(abs(x) > 0.15 for x in r_)
        P(f"{v} drop-{m}: {a} vs {b}: " + "/".join(f"{100*x:+.2f}%" for x in r_) + f" >15% in {n}/3 -> {'selection changes capacity' if n else 'selection quality'}")
a = par("gf1", "score"); b = par("baseline", "score")
P("gf1 vs B score: " + "/".join(f"{100*(x/y-1):+.2f}%" for x, y in zip(a, b)))
for m in ("train", "eval"):
    a = par("V3", m); b = par("baseline", m)
    P(f"V3d/Bd {m}: " + "/".join(f"{100*(x/y-1):+.2f}%" for x, y in zip(a, b)))

P("\n== stage 3 ==")
for k in S:
    P(f"{k}: stage3 ch {S[k]['ch'][3]} stage3 par {S[k]['par'][3]}")
n3 = sum(S[(v, m, s)]["ch"][3] > 0 for v in ("V3", "baseline") for m in ("train", "eval") for s in (0, 1, 2))
P(f"B6 runs with stage-3 growth: {n3}/12")
n3r = sum(S[(v, "score", s)]["ch"][3] > 0 for v in ("V3", "baseline", "gf1") for s in (0, 1, 2))
P(f"reference runs with stage-3 growth: {n3r}/9")

Path(__file__).with_suffix(".txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
