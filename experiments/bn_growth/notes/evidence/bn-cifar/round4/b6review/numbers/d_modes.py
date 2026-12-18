"""(d) eval-best vs train-best layer (by drop) agreement."""
import json, glob, os, collections
E = '/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/round4'
def argmax(v, allowed):
    return max(allowed, key=lambda i: (v[i], -i))  # ties -> lowest index
def tally(paths, label, restrict_pos=False):
    n = agree = agree_stage = 0
    per = collections.Counter(); perN = collections.Counter()
    for path in paths:
        d = json.load(open(path))
        arm = os.path.basename(path).split('_seed')[0] + '_' + '_'.join(os.path.basename(path).split('_seed')[1].split('_')[1:])
        for ev, g in enumerate(d['growth']):
            ls = g.get('line_search_all')
            if not ls: continue
            de = [ls['loss_before_eval'] - x for x in ls['loss_best_eval']]
            dt = [ls['loss_before_train'] - x for x in ls['loss_best_train_installed']]
            allowed = [i for i in range(8) if (ls['best_amplitude'][i] > 0 or not restrict_pos)]
            if not allowed: continue
            a, b = argmax(de, allowed), argmax(dt, allowed)
            # treat tied layers (identical loss) as same pick
            same = a == b or (de[a] == de[b] and dt[a] == dt[b])
            n += 1; agree += same
            per[arm] += same; perN[arm] += 1
    print(f'{label}: {agree}/{n} = {agree/n:.3f}')
    for k in sorted(perN): print(f'    {k:50s} {per[k]}/{perN[k]}')
B = sorted(glob.glob(f'{E}/stageB/*.json'))
tally(B, 'stageB all')
tally(B, 'stageB all, amp>0 only', True)
tally([p for p in B if '_adam_' in p], 'stageB Adam only')
A = sorted(glob.glob(f'{E}/stageA/*.json'))
tally(A, 'stageA all')
tally([p for p in A if '_adam_V3_eval_seed' in p and p.endswith('_forced_lsall_stop8.json') and 'gf' not in p and 'keepopt' not in p], 'stageA Adam V3 (A1)')
tally([p for p in A if '_adam_baseline_eval_seed' in p and 'lr0' not in p], 'stageA Adam baseline (A0 ref)')
