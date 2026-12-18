"""(b) loss_best_train - loss_best_train_installed, baseline probes, event 0."""
import json, glob, os
E = '/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/round4'
for path in sorted(glob.glob(f'{E}/stageA/*baseline*.json')):
    d = json.load(open(path))
    name = os.path.basename(path)[:-5]
    for ev, g in enumerate(d['growth']):
        ls = g.get('line_search_all')
        if not ls: continue
        c = g['layer_index']
        diff = [a - b for a, b in zip(ls['loss_best_train'], ls['loss_best_train_installed'])]
        print(f"{name:52s} ev{ev} chosen={c} amp={g['amplitude']} chosen_diff={diff[c]:+.4f} all=[{', '.join(f'{x:+.3f}' for x in diff)}] max|all|={max(abs(x) for x in diff):.4f}")
# V3 arms: any difference?
mx = 0
for path in sorted(glob.glob(f'{E}/stage*/*.json')):
    if 'baseline' in path: continue
    d = json.load(open(path))
    for g in d['growth']:
        ls = g.get('line_search_all')
        if not ls: continue
        mx = max(mx, max(abs(a - b) for a, b in zip(ls['loss_best_train'], ls['loss_best_train_installed'])))
print('non-baseline max |loss_best_train - loss_best_train_installed| =', mx)
