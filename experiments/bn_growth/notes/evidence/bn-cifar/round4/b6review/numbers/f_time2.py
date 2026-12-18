"""(f) per-event search time relative to the epoch time at that width; project onto round-2 free runs."""
import json, glob, os, statistics
P = '/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar'
ratios = []
for path in sorted(glob.glob(f'{P}/round4/stageB/*adam*.json')):
    d = json.load(open(path))
    ep = {e['epoch']: e['seconds'] for e in d['epochs']}
    for g in d['growth']:
        ls = g['line_search_all']
        # epoch after the growth has the new width; epoch before has the old width (search runs on the old network)
        ratios.append(ls['seconds'] / ep[g['epoch']])
print('lsa seconds / epoch seconds (epoch that ended just before the search): median %.2f, IQR %.2f-%.2f' % (statistics.median(ratios), *statistics.quantiles(ratios, n=4)[::2]))
r = statistics.median(ratios)
non_lsa = []
for path in sorted(glob.glob(f'{P}/round4/stageB/*adam*.json')):
    d = json.load(open(path))
    non_lsa.append(sum(g['seconds'] - g['line_search_all']['seconds'] for g in d['growth']) / 60)
print('B2 growth time without lsa (min):', [round(x, 1) for x in non_lsa])
for path in sorted(glob.glob(f'{P}/followup/results/resnet18_adam_*_eval_seed?.json')):
    d = json.load(open(path))
    ep = {e['epoch']: e['seconds'] for e in d['epochs']}
    lsa = sum(r * ep[g['epoch']] for g in d['growth']) / 60
    total = d['seconds'] / 60
    print(f"{os.path.basename(path):40s} measured {total:5.1f} min; + projected search {lsa:5.1f} -> {total + lsa:5.1f} min; + held-out (10-14% of search) -> {total + 1.10*lsa:5.1f}-{total + 1.14*lsa:5.1f}")
