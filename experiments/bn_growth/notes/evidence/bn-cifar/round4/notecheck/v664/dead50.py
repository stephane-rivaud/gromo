import json
import numpy as np
EV = "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar"
def load(p): return json.load(open(p))
for nm, pat in [('r2 V3 reset (proxy)', f'{EV}/followup/results/resnet18_adam_V3_eval_seed{{s}}.json'),
                ('first1', f'{EV}/round4/stageB/resnet18_adam_V3_eval_seed{{s}}_fgf1_replay-V3_lsall.json')]:
    tot = 0; dd = 0; inst = []
    for s in range(3):
        d = load(pat.format(s=s)); G = d['growth']; layers = [g['layer_index'] for g in G]
        last = d['epochs'][-1]; ch = {c['event']: c for c in last['channels']}
        n = 0; k_dead = 0; gi = []
        for k, g in enumerate(G):
            if g['layer_index'] not in layers[:k]:
                continue
            n += 1; c = ch[k]
            if 'dead_fraction_new' in c: dead = c['dead_fraction_new'] >= 0.5
            else: dead = c['bias_new'] / c['gain_new'] < -3
            k_dead += dead
            gi.append(g['channels_installed']['gain_new'])
        print(f'  {nm} seed {s}: epoch {last["epoch"]} regrowths {n} dead {k_dead}; install gain_new median {np.median(gi):.2e}')
        tot += n; dd += k_dead
    print(f'{nm}: {dd}/{tot}')
