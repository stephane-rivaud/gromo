"""(c) realised lead = best stage-0 drop / best drop outside stage 0, Adam V3 runs, events 0-3."""
import json, glob, os
E = '/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/round4'
S0 = (0, 4)
def leads(g):
    ls = g['line_search_all']
    out = {}
    for mode, key, before in (('eval', 'loss_best_eval', ls['loss_before_eval']), ('train', 'loss_best_train_installed', ls['loss_before_train'])):
        drops = [before - x for x in ls[key]]
        s0 = max(drops[i] for i in S0)
        oth = max(drops[i] for i in range(8) if i not in S0)
        out[mode] = (s0 / oth, drops)
        # also the lead using the grown layer only
        out[mode + '_grown'] = drops[g['layer_index']] / oth
    sc = g['first_order_improvements']
    out['score'] = max(sc[i] for i in S0) / max(sc[i] for i in range(8) if i not in S0)
    return out
for pat in ('resnet18_adam_V3_eval_seed?_forced_lsall_stop8', 'resnet18_adam_V3_eval_seed?_keepopt_forced_lsall_stop8', 'resnet18_adam_V3_eval_seed?_gf1_forced_lsall_stop8', 'resnet18_adam_V3_eval_seed?_rgf1_forced_lsall_stop8', 'resnet18_adam_V3_eval_seed?_fgf1_forced_lsall_stop8', 'resnet18_adam_baseline_eval_seed?_lsall_stop2'):
    print('==', pat)
    ev_all, tr_all = [], []
    for path in sorted(glob.glob(f'{E}/stageA/{pat}.json')):
        d = json.load(open(path))
        for ev, g in enumerate(d['growth']):
            if not g.get('line_search_all'): continue
            o = leads(g)
            print(f"  {os.path.basename(path)[:40]} ev{ev} layer={g['layer_index']} score={o['score']:.2f} eval={o['eval'][0]:.3f} train={o['train'][0]:.3f} eval_grown={o['eval_grown']:.3f} train_grown={o['train_grown']:.3f}")
            if 1 <= ev <= 3:
                ev_all.append(o['eval'][0]); tr_all.append(o['train'][0])
    if ev_all:
        print(f'  events 1-3: eval {min(ev_all):.3f}-{max(ev_all):.3f}, train {min(tr_all):.3f}-{max(tr_all):.3f}')
