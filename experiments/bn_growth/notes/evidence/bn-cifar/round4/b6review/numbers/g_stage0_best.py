"""How often stage 0 (layers 0, 4) holds the best drop, per full run (events 0-19)."""
import json, glob, os
E = '/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/round4/stageB'
def pick(v, amps):
    allowed = [i for i in range(8) if amps[i] > 0]
    return max(allowed, key=lambda i: (v[i], -i)) if allowed else None
for path in sorted(glob.glob(f'{E}/*.json')):
    d = json.load(open(path))
    ce = ct = cs = 0; n = 0; ce_late = ct_late = 0
    for ev, g in enumerate(d['growth']):
        ls = g['line_search_all']
        de = [ls['loss_before_eval'] - x for x in ls['loss_best_eval']]
        dt = [ls['loss_before_train'] - x for x in ls['loss_best_train_installed']]
        a = pick(de, ls['best_amplitude']); b = pick(dt, ls['best_amplitude'])
        sc = g['first_order_improvements']; s = max(range(8), key=lambda i: sc[i])
        n += 1; ce += a in (0, 4); ct += b in (0, 4); cs += s in (0, 4)
        if ev >= 4: ce_late += a in (0, 4); ct_late += b in (0, 4)
    print(f"{os.path.basename(path)[:52]:52s} n={n} stage0 best: eval {ce:2d}, train {ct:2d} (events 4-19: eval {ce_late}, train {ct_late}); score {cs}")
