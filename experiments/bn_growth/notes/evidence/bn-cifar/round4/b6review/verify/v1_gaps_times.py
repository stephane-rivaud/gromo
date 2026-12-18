"""Install-vs-search gaps and run times over round-4 evidence."""
import json, glob, os, math
root = '/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/round4'
rows = []
for stage in ('stageA', 'stageB'):
    for path in sorted(glob.glob(f'{root}/{stage}/*.json')):
        d = json.load(open(path))
        name = os.path.basename(path)[:-5]
        for e, g in enumerate(d['growth']):
            s = g.get('line_search_all')
            if not s or 'chosen_installed_minus_search_eval' not in s:
                continue
            prot = 'prot' in name
            floor = g.get('gain_floor')
            raised = floor is not None and floor.get('raised', 0) > 0
            rows.append(dict(name=name, e=e, ev=s['chosen_installed_minus_search_eval'], tr=s['chosen_installed_minus_search_train'],
                             prot=prot, baseline='baseline' in name, regrowth=g.get('channel_range', [0])[0] > 0 if 'channel_range' in g else None,
                             raised=raised, rejected=g['rejected']))
print('events', len(rows))
unp = [r for r in rows if not r['prot']]
print('unprotected', len(unp))
mx = max(unp, key=lambda r: abs(r['ev']))
print('max |eval|', mx['ev'], mx['name'], mx['e'])
print('eval >4e-7:', sum(abs(r['ev']) > 4e-7 for r in unp), [ (r['name'], r['e'], r['ev']) for r in unp if abs(r['ev'])>4e-7])
tr = [r for r in unp if r['tr'] is not None]
mxt = max(tr, key=lambda r: abs(r['tr']))
print('max |train|', mxt['tr'], mxt['name'], mxt['e'])
print('train nonzero', sum(r['tr'] != 0 for r in tr), 'of', len(tr))
print('train zero at baseline', sum(r['tr'] == 0 for r in tr if r['baseline']), 'of', sum(1 for r in tr if r['baseline']))
print('baseline events: e values', sorted(set(r['e'] for r in unp if r['baseline'])), 'regrowths', sum(1 for r in unp if r['baseline'] and r['regrowth']))
first = [r for r in tr if r['regrowth'] is False]
print('first installs', len(first), 'train zero', sum(r['tr']==0 for r in first), 'raised among first', sum(r['raised'] for r in first))
fu = [r for r in first if not r['raised']]
print('unfloored first installs', len(fu), 'zero', sum(r['tr']==0 for r in fu))
pr = [r for r in rows if r['prot']]
print('protected max', max(abs(r['ev']) for r in pr), max(abs(r['tr']) for r in pr if r['tr'] is not None), len(pr))
# times
print('--- stageB times (min)')
for path in sorted(glob.glob(f'{root}/stageB/*.json')):
    d = json.load(open(path))
    lsa = sum(g['line_search_all']['seconds'] for g in d['growth'] if 'line_search_all' in g) / 60
    ep = sum(r['seconds'] for r in d['epochs']) / 60
    abl = d.get('final_ablation', {}).get('seconds', 0) / 60
    print(f"{os.path.basename(path)[:-5]:55s} total {d['seconds']/60:5.1f} search {lsa:5.1f} epochs {ep:5.1f} ablation {abl:4.1f} gpu {d['environment']['gpu']}")
fr = '/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/followup/results'
print('--- partners')
for v in ('V3', 'baseline'):
    for s in range(3):
        d = json.load(open(f'{fr}/resnet18_adam_{v}_eval_seed{s}.json'))
        print(v, s, round(d['seconds']/60, 1), d['environment']['gpu'], d['config'].get('followup_index'), d['final_parameters'], d['final_test'])
