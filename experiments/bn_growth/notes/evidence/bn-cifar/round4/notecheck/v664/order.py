import json
import numpy as np
EV = "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/round4/stageB"
def load(p): return json.load(open(p))
d = load(f'{EV}/resnet18_adam_V3_eval_seed0_rgf1_replay-V3_lsall.json')
fa = d['final_ablation']
print(list(fa.keys())); print(json.dumps(fa['reference'])); print(json.dumps(fa['events'][1])[:600])
for nm, pat in [('rgf1', 'resnet18_adam_V3_eval_seed{s}_rgf1_replay-V3_lsall'), ('SGD gf1', 'resnet18_sgd_V3_eval_seed{s}_gf1_replay-adam-V3_lsall')]:
    by = {1: [], 2: [], 3: [], 4: []}; late_early = []; late_late = []
    for s in range(3):
        d = load(f'{EV}/{pat.format(s=s)}.json'); fa = d['final_ablation']; ref = fa['reference']
        layers = [g['layer_index'] for g in d['growth']]
        for e in fa['events']:
            k = e['events'][0]; L = layers[k]; order = sum(1 for j in range(k) if layers[j] == L)
            if order == 0: continue
            cost = 100 * (ref['recalibrated_accuracy'] - e['recalibrated_accuracy'])
            by[min(order, 4)].append(cost)
            if order >= 4: (late_early if k <= 9 else late_late).append(cost)
    print(nm, {o: (len(v), round(float(np.median(v)), 3)) for o, v in by.items()}, '4th+ e<=9', len(late_early), round(float(np.median(late_early)), 3), round(max(late_early), 2), 'e>=10', len(late_late), round(float(np.median(late_late)), 3))
