import json, glob
import numpy as np
EV = "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/round4"
S0 = {0, 4}
def drops(g, mode):
    la = g['line_search_all']
    if mode == 'eval': return [la['loss_before_eval'] - x for x in la['loss_best_eval']]
    return [la['loss_before_train'] - x for x in la['loss_best_train_installed']]
for st in ('stageA', 'stageB'):
    n = 0; c = {('L','eval'):0, ('L','train'):0, ('S','eval'):0, ('S','train'):0}
    for p in glob.glob(f'{EV}/{st}/*.json'):
        for g in json.load(open(p))['growth']:
            if 'line_search_all' not in g: continue
            n += 1; a = int(np.argmax(g['first_order_improvements']))
            for m in ('eval', 'train'):
                b = int(np.argmax(drops(g, m)))
                c[('L', m)] += a != b
                c[('S', m)] += (a in S0) != (b in S0)
    print(st, n, {k: f'{v} ({100*v/n:.1f}%)' for k, v in c.items()})
