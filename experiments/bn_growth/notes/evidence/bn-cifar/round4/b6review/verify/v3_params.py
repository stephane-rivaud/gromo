"""Stage-3 picks and parameter cost per channel of the picked layer, by selector."""
import json, glob
base = '/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar'
COST = {0: 1154, 4: 1154, 1: 1730, 5: 2306, 2: 3458, 6: 4610, 3: 6914, 7: 9218}
def drops(s, mode):
    before = s[f'loss_before_{mode}']
    best = s['loss_best_eval'] if mode == 'eval' else s['loss_best_train_installed']
    return [before - b if (a > 0 and b is not None) else None for b, a in zip(best, s['best_amplitude'])]
def argmax(xs):
    c = [(x, -i) for i, x in enumerate(xs) if x is not None]
    return -max(c)[1] if c else None
for label, pat in (('stageB adam', 'round4/stageB/resnet18_adam_*.json'), ('stageA all', 'round4/stageA/*.json')):
    picks = {'score': [], 'eval': [], 'train': []}
    for p in sorted(glob.glob(f'{base}/{pat}')):
        d = json.load(open(p))
        for g in d['growth']:
            s = g.get('line_search_all')
            if not s: continue
            picks['score'].append(g['free_choice_index'])
            for m in ('eval', 'train'):
                a = argmax(drops(s, m))
                if a is not None: picks[m].append(a)
    for k, v in picks.items():
        print(label, k, 'n', len(v), 'stage3', sum(i in (3, 7) for i in v), 'mean cost', round(sum(COST[i] for i in v) / len(v)))
