"""Gap between best and second-best eligible drop; in-sample vs test-set drop of the grown layer."""
import json, glob, statistics as st
B = '/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/round4'
for stage in ('stageA', 'stageB'):
    gaps = {'eval': [], 'train': []}; rel5 = 0; diffs = []; ins = []; tst = []
    for p in glob.glob(f'{B}/{stage}/*.json'):
        if 'prot' in p: continue
        d = json.load(open(p))
        for g in d['growth']:
            s = g.get('line_search_all')
            if not s: continue
            for m, key in (('eval', 'loss_best_eval'), ('train', 'loss_best_train_installed')):
                v = sorted((s[f'loss_before_{m}'] - x for x, a in zip(s[key], s['best_amplitude']) if a > 0 and x is not None), reverse=True)
                if len(v) >= 2:
                    gaps[m].append(v[0] - v[1])
                    if m == 'eval' and v[0] > 0 and (v[0] - v[1]) < 0.05 * v[0]: rel5 += 1
            if not g['rejected'] and (g.get('gain_floor') is None or g['gain_floor'].get('raised', 0) == 0):
                a = g['loss_before_eval'] - g['loss_installed_eval']; b = g['test_loss_before'] - g['test_loss_after']
                diffs.append(abs(a - b)); ins.append(a); tst.append(b)
    print(stage, 'median gap eval', round(st.median(gaps['eval']), 4), 'train', round(st.median(gaps['train']), 4),
          'n', len(gaps['eval']), 'eval gap<5% of best', rel5,
          '| insample-vs-test |diff| median', round(st.median(diffs), 4), 'n', len(diffs), 'medians', round(st.median(ins), 4), round(st.median(tst), 4))
