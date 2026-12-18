"""Baseline event-0 drops per candidate (eval and installed train), Adam reference."""
import json, glob, os
E = '/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/round4'
for path in sorted(glob.glob(f'{E}/stageA/*baseline*.json')):
    d = json.load(open(path))
    g = d['growth'][0]; ls = g['line_search_all']
    de = [ls['loss_before_eval'] - x for x in ls['loss_best_eval']]
    dt = [ls['loss_before_train'] - x for x in ls['loss_best_train_installed']]
    dtp = [ls['loss_before_train'] - x for x in ls['loss_best_train']]
    amps = ls['best_amplitude']
    ae = max(range(8), key=lambda i: de[i]); at = max(range(8), key=lambda i: dt[i])
    print(os.path.basename(path)[:50], 'amp', amps)
    print('   eval  ', ' '.join(f'{x:+.4f}' for x in de), ' best', ae)
    print('   trainI', ' '.join(f'{x:+.4f}' for x in dt), ' best', at, ' n_neg', sum(x < 0 for x in dt))
    print('   trainP', ' '.join(f'{x:+.4f}' for x in dtp))
