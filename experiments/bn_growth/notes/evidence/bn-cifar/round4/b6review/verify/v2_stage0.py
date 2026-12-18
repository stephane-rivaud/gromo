"""Stage-0 counts: partners (by score) and drop-argmax counterfactuals in round-4 runs."""
import json, glob, os
base = '/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar'
STAGE0 = {0, 4}
def drops(s, mode):
    before = s[f'loss_before_{mode}']
    best = s['loss_best_eval'] if mode == 'eval' else s['loss_best_train_installed']
    return [before - b if (a > 0 and b is not None) else None for b, a in zip(best, s['best_amplitude'])]
def argmax(xs):
    c = [(x, i) for i, x in enumerate(xs) if x is not None]
    return max(c)[1] if c else None
print('partners: stage-0 events (by layer_index), channels per stage')
for v in ('V3', 'baseline'):
    for sd in range(3):
        d = json.load(open(f'{base}/followup/results/resnet18_adam_{v}_eval_seed{sd}.json'))
        idx = [g['layer_index'] for g in d['growth']]
        print(v, sd, sum(i in STAGE0 for i in idx), 'of', len(idx), 'seq', idx)
print('\nstage-B Adam (forced V3 sequence): stage-0 as argmax drop, eval / train / score(free_choice)')
for p in sorted(glob.glob(f'{base}/round4/stageB/resnet18_adam_*.json')):
    d = json.load(open(p))
    ev = tr = sc = 0; ev_late = 0; agree = 0; n = 0
    for e, g in enumerate(d['growth']):
        s = g['line_search_all']
        ae, at = argmax(drops(s, 'eval')), argmax(drops(s, 'train'))
        ev += ae in STAGE0; tr += at in STAGE0; sc += g['free_choice_index'] in STAGE0
        ev_late += (ae in STAGE0) and e >= 4
        agree += ae == at; n += 1
    print(f'{os.path.basename(p)[:-5]:50s} eval {ev:2d} (e4-19: {ev_late}) train {tr:2d} score {sc:2d} n {n} eval==train {agree}')
print('\nstage-A event-0 drop argmax (Adam V3 forced and Adam baseline probes)')
for p in sorted(glob.glob(f'{base}/round4/stageA/resnet18_adam_*_eval_seed?_forced_lsall_stop8.json')) + sorted(glob.glob(f'{base}/round4/stageA/resnet18_adam_baseline_eval_seed?_lsall_stop2.json')):
    d = json.load(open(p))
    out = []
    for e, g in enumerate(d['growth'][:4]):
        s = g['line_search_all']
        out.append((e, argmax(drops(s, 'eval')), argmax(drops(s, 'train')), g['free_choice_index'], g['layer_index']))
    print(os.path.basename(p)[:-5], out)
