"""Event-0 layer each selection rule would pick, Adam V3 probes and Adam baseline probes (same seed)."""
import json, glob, os
E = '/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/round4/stageA'
def pick(v, amps):
    allowed = [i for i in range(8) if amps[i] > 0]
    return max(allowed, key=lambda i: (v[i], -i))
for name in ['resnet18_adam_V3_eval_seed%d_forced_lsall_stop8', 'resnet18_adam_baseline_eval_seed%d_lsall_stop2']:
    for seed in range(3):
        d = json.load(open(f'{E}/{name % seed}.json'))
        for ev in range(len(d['growth'])):
            g = d['growth'][ev]; ls = g['line_search_all']
            de = [ls['loss_before_eval'] - x for x in ls['loss_best_eval']]
            dt = [ls['loss_before_train'] - x for x in ls['loss_best_train_installed']]
            sc = g['first_order_improvements']
            print(f"{(name % seed)[:38]:38s} ev{ev} grown={g['layer_index']} score_pick={max(range(8), key=lambda i: (sc[i], -i))} drop-eval={pick(de, ls['best_amplitude'])} drop-train={pick(dt, ls['best_amplitude'])}  max train drop={max(dt):+.4f}")
