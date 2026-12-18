import json, glob, os
import numpy as np
EV = "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar"

def load(p): return json.load(open(p))

def rec(d, epoch):
    for e in d['epochs']:
        if e['epoch'] == epoch: return e
    return None

def chan(e, ev):
    for c in (e.get('channels') or []):
        if c['event'] == ev: return c
    return None

def dead(c, proxy=False):
    if c is None: return None
    if not proxy and 'dead_fraction_new' in c: return c['dead_fraction_new']
    return 1.0 if c['bias_new']/c['gain_new'] < -3 else 0.0

def analyse(path, proxy=False, verbose=False):
    d = load(path)
    G = d['growth']
    layers = [g['layer_index'] for g in G]
    print(os.path.basename(path), 'layers', layers)
    print('  epochs[0..2] channels:', [(e['epoch'], len(e.get('channels') or [])) for e in d['epochs'][:3]])
    n_reg = 0; dead1 = 0; dead2 = 0; dead_before_next = 0; n_next = 0; jumps = []
    for k, g in enumerate(G):
        L = g['layer_index']
        if L not in layers[:k]: continue  # first install
        n_reg += 1
        E = g['epoch']
        r1 = rec(d, E+1); r2 = rec(d, E+2)
        d1 = dead(chan(r1, k), proxy) if r1 else None
        d2 = dead(chan(r2, k), proxy) if r2 else None
        if d1 is not None and d1 >= 0.5: dead1 += 1
        if d2 is not None and d2 >= 0.5: dead2 += 1
        nxt = [j for j in range(k+1, len(G)) if layers[j] == L]
        if nxt:
            j = nxt[0]; Ej = G[j]['epoch']
            rb = rec(d, Ej)
            db = dead(chan(rb, k), proxy) if rb else None
            cag = G[j].get('channels_after_growth')
            jump = None
            if cag and rb:
                ca = [c for c in cag if c['event'] == k][0]
                jump = ca['fan_out_new'] / chan(rb, k)['fan_out_new']
            n_next += 1
            if db is not None and db >= 0.5: dead_before_next += 1
            # s* of next growth
            if verbose or k == 1:
                print(f'   reg e{k} (ep{E}) next e{j} (ep{Ej}) s*={G[j]["amplitude"]} dead@+1={d1} dead@+2={d2} dead_before_next={db} jump={jump}')
            if jump is not None: jumps.append(jump)
    print(f'  regrowths {n_reg}: dead +1ep {dead1}, +2ep {dead2}; with next same-layer growth {n_next}, dead before it {dead_before_next}; jumps median {np.median(jumps) if jumps else None} range {(min(jumps), max(jumps)) if jumps else None}')
    return n_reg, dead1, dead2, n_next, dead_before_next

print('=== first1 (stage B)')
tot = np.zeros(5, int)
for s in range(3):
    tot += analyse(f'{EV}/round4/stageB/resnet18_adam_V3_eval_seed{s}_fgf1_replay-V3_lsall.json')
print('first1 total', tot)
print('=== rgf1 (stage B)')
for s in range(3):
    analyse(f'{EV}/round4/stageB/resnet18_adam_V3_eval_seed{s}_rgf1_replay-V3_lsall.json')
print('=== A1 Adam V3 probe (reset)')
for s in range(3):
    analyse(f'{EV}/round4/stageA/resnet18_adam_V3_eval_seed{s}_forced_lsall_stop8.json', verbose=True)
print('=== A3 keepopt control')
for s in range(3):
    analyse(f'{EV}/round4/stageA/resnet18_adam_V3_eval_seed{s}_keepopt_forced_lsall_stop8.json', verbose=True)
print('=== round 2 V3 (reset), proxy')
tot = np.zeros(5, int)
for s in range(3):
    tot += analyse(f'{EV}/followup/results/resnet18_adam_V3_eval_seed{s}.json', proxy=True)
print('r2 V3 total', tot)
