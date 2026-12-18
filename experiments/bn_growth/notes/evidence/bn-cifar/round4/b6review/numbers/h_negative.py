"""Events where the best drop among amplitude>0 candidates is <= 0, per mode; and candidates with amp 0."""
import json, glob, os
E = '/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/round4'
n = neg_e = neg_t = amp0 = 0
for path in sorted(glob.glob(f'{E}/stage*/*.json')):
    d = json.load(open(path))
    for ev, g in enumerate(d['growth']):
        ls = g.get('line_search_all')
        if not ls or d['config'].get('protect_regrowth_fanout'): continue
        allowed = [i for i in range(8) if ls['best_amplitude'][i] > 0]
        amp0 += 8 - len(allowed)
        de = [ls['loss_before_eval'] - ls['loss_best_eval'][i] for i in allowed]
        dt = [ls['loss_before_train'] - ls['loss_best_train_installed'][i] for i in allowed]
        n += 1
        if not de or max(de) <= 0: neg_e += 1
        if not dt or max(dt) <= 0:
            neg_t += 1; print('train all <= 0:', os.path.basename(path), ev, [round(x, 4) for x in dt])
print(f'events {n}: best eval drop <= 0 at {neg_e}; best train drop <= 0 at {neg_t}; candidates with amplitude 0: {amp0}')
