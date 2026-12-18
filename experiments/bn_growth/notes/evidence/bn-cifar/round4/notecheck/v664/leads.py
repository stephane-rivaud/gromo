import json, glob, os
import numpy as np
EV = "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar"
A = f"{EV}/round4/stageA"; B = f"{EV}/round4/stageB"; R2 = f"{EV}/followup/results"; R3 = f"{EV}/round3/results"
S0 = [0, 4]; OUT = [1, 2, 3, 5, 6, 7]
def load(p): return json.load(open(p))
def score_lead(g):
    f = g['first_order_improvements']; return max(f[i] for i in S0) / max(f[i] for i in OUT)
def drops(g, mode):
    la = g['line_search_all']
    if mode == 'eval': return [la['loss_before_eval'] - x for x in la['loss_best_eval']]
    return [la['loss_before_train'] - x for x in la['loss_best_train_installed']]
def real_lead(g, mode):
    dr = drops(g, mode); return max(dr[i] for i in S0) / max(dr[i] for i in OUT)

print('=== Finding 3: score lead at events 1-3 (A1 probes) and realised leads')
for pat in ['resnet18_adam_V3_eval_seed{s}_forced_lsall_stop8', 'resnet18_adamw_V3_eval_seed{s}_wd0.25_forced_lsall_stop8',
            'resnet18_sgd_V3_eval_seed{s}_forced_lsall_stop8', 'resnet18_sgd_V3_eval_seed{s}_wd0_forced_lsall_stop8',
            'resnet18_adam_V3_eval_seed{s}_gf1_forced_lsall_stop8', 'resnet18_adamw_V3_eval_seed{s}_wd0.25_gf1_forced_lsall_stop8',
            'resnet18_sgd_V3_eval_seed{s}_gf1_forced_lsall_stop8']:
    sl = []; re = []; rt = []
    for s in range(3):
        d = load(f'{A}/{pat.format(s=s)}.json')
        for k in (1, 2, 3):
            g = d['growth'][k]; sl.append(score_lead(g)); re.append(real_lead(g, 'eval')); rt.append(real_lead(g, 'train'))
    print(f'{pat:60s} score {min(sl):.3f}-{max(sl):.3f}  eval {min(re):.3f}-{max(re):.3f}  train {min(rt):.3f}-{max(rt):.3f}')

print('=== Finding 6: event 0, Adam reference A0 and Adam V3 A1')
for pat in ['resnet18_adam_baseline_eval_seed{s}_lsall_stop2', 'resnet18_adam_V3_eval_seed{s}_forced_lsall_stop8']:
    for s in range(3):
        g = load(f'{A}/{pat.format(s=s)}.json')['growth'][0]
        print(f'  {pat.format(s=s):55s} score {score_lead(g):.3f} eval {real_lead(g,"eval"):.3f} train {real_lead(g,"train"):.3f}')
# A0 21 probes event-0 eval lead below 1
cnt = 0; n = 0
for p in sorted(glob.glob(f'{A}/*_stop2.json')):
    g = load(p)['growth'][0]; n += 1; cnt += real_lead(g, 'eval') < 1
print(f'  A0 probes: eval lead <1 at event 0 in {cnt}/{n}')

print('=== Finding 5 & 7: agreement of best-scored vs best-drop layer; spreads')
def agree_stats(paths):
    n = 0; ae = 0; at = 0
    for p in paths:
        for g in load(p)['growth']:
            if 'line_search_all' not in g: continue
            f = g['first_order_improvements']; n += 1
            ae += int(np.argmax(f) == np.argmax(drops(g, 'eval')))
            at += int(np.argmax(f) == np.argmax(drops(g, 'train')))
    return n, ae, at
pa = sorted(glob.glob(f'{A}/*.json')); pb = sorted(glob.glob(f'{B}/*.json'))
for name, ps in [('stage A', pa), ('stage B', pb), ('B first1', [p for p in pb if 'fgf1' in p]), ('B rgf1', [p for p in pb if 'rgf1' in p]), ('B SGD gf1', [p for p in pb if 'sgd' in p])]:
    n, ae, at = agree_stats(ps)
    print(f'  {name:10s} n={n} eval {ae} ({100*ae/n:.1f}%) train {at} ({100*at/n:.1f}%)')
for p in pb:
    d = load(p); sr = []; er = []
    for g in d['growth']:
        f = np.array(g['first_order_improvements']); sr.append(f.max() / f.min())
        dr = np.array(drops(g, 'eval'))
        if dr.min() > 0: er.append(dr.max() / dr.min())
    print(f'  {os.path.basename(p)[:60]:60s} score max/min median {np.median(sr):.1f}  eval drop max/min median {np.median(er):.2f} (n={len(er)})')

print('=== Finding 4: events 1-19 with score lead > 1 (which events)')
for pat, base in [('resnet18_adam_V3_eval_seed{s}_rgf1_replay-V3_lsall', B), ('resnet18_adam_V3_eval_seed{s}_fgf1_replay-V3_lsall', B), ('resnet18_adam_V3_eval_seed{s}_gf1_replay-V3', R3), ('resnet18_adam_baseline_eval_seed{s}_replay-V3', R2), ('resnet18_adam_V3_eval_seed{s}', R2)]:
    out = []
    for s in range(3):
        d = load(f'{base}/{pat.format(s=s)}.json')
        ev = [k for k in range(1, 20) if score_lead(d['growth'][k]) > 1]
        out.append((len(ev), ev[:6], d['final_test']['accuracy']))
    print(f'  {pat:55s}', out)

print('=== Finding 11: SGD arms on Adam V3 sequence: score lead and free choice')
for s in range(3):
    gf1 = load(f'{B}/resnet18_sgd_V3_eval_seed{s}_gf1_replay-adam-V3_lsall.json')
    v3 = load(f'{R3}/resnet18_sgd_V3_eval_seed{s}_replay-adam-V3.json')
    bl = load(f'{R3}/resnet18_sgd_baseline_eval_seed{s}_replay-adam-V3.json')
    fc = [[g['free_choice_index'] for g in d['growth']] for d in (gf1, v3, bl)]
    fc_arg = [[int(np.argmax(g['first_order_improvements'])) for g in d['growth']] for d in (gf1, v3, bl)]
    ml = [max(score_lead(g) for g in d['growth']) for d in (gf1, v3, bl)]
    same = lambda a, b: sum(x == y for x, y in zip(a, b))
    print(f'  seed {s}: max lead gf1/V3/base {ml[0]:.3f}/{ml[1]:.3f}/{ml[2]:.3f}; free_choice same gf1-V3 {same(fc[0],fc[1])}, gf1-base {same(fc[0],fc[2])}, V3-base {same(fc[1],fc[2])}; argmax==free_choice {[same(a,b) for a,b in zip(fc,fc_arg)]}; stage0 free choices {[sum(x in S0 for x in f) for f in fc]}')
    # free runs
for s in range(3):
    try:
        v3f = load(f'{R3}/resnet18_sgd_V3_eval_seed{s}.json')
    except Exception as e:
        print('  missing', e); continue
    cands = glob.glob(f'{R2}/resnet18_sgd_baseline_eval_seed{s}.json') + glob.glob(f'{R3}/resnet18_sgd_baseline_eval_seed{s}.json')
    for c in cands:
        blf = load(c)
        a = [g['layer_index'] for g in v3f['growth']]; b = [g['layer_index'] for g in blf['growth']]
        print(f'  free seed {s}: SGD V3 vs {os.path.relpath(c, EV)} same {sum(x==y for x,y in zip(a,b))}/20; gpu {v3f["environment"].get("gpu")} vs {blf["environment"].get("gpu")}')

print('=== Finding 2: f and spread')
acc = lambda p: load(p)['final_test']['accuracy'] * (100 if load(p)['final_test']['accuracy'] <= 1 else 1)
sg = np.array([acc(f'{B}/resnet18_sgd_V3_eval_seed{s}_gf1_replay-adam-V3_lsall.json') for s in range(3)])
sv = np.array([acc(f'{R3}/resnet18_sgd_V3_eval_seed{s}_replay-adam-V3.json') for s in range(3)])
sb = np.array([acc(f'{R3}/resnet18_sgd_baseline_eval_seed{s}_replay-adam-V3.json') for s in range(3)])
ag = np.array([acc(f'{R3}/resnet18_adam_V3_eval_seed{s}_gf1_replay-V3.json') for s in range(3)])
av = np.array([acc(f'{R2}/resnet18_adam_V3_eval_seed{s}.json') for s in range(3)])
ab = np.array([acc(f'{R2}/resnet18_adam_baseline_eval_seed{s}_replay-V3.json') for s in range(3)])
for nm, g, v, b in [('SGD', sg, sv, sb), ('Adam', ag, av, ab)]:
    D = b - v; f = (g - v) / D; n = g - b
    print(f'  {nm}: gf1 {g} V3 {v} base {b} D {D.round(2)} meanD {D.mean():.2f} f {f.round(3)} mean {f.mean():.3f} sd {f.std(ddof=1):.3f}; gf1-base {n.round(2)} mean {n.mean():.3f} sd {n.std(ddof=1):.4f}')
fx = 1 + (sg - sb) / (ab - av); print(f'  SGD numerators over Adam D: f {fx.round(3)} sd {fx.std(ddof=1):.3f}')
fy = 1 + (ag - ab) / (sb - sv); print(f'  Adam numerators over SGD D: f {fy.round(3)} sd {fy.std(ddof=1):.3f}')
