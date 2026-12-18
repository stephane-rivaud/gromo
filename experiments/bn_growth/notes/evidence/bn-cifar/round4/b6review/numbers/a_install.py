"""(a) chosen_installed_minus_search_{eval,train} across all round-4 runs."""
import json, glob, os, collections
E = '/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/round4'
rows = []
for stage in ('stageA', 'stageB'):
    for path in sorted(glob.glob(f'{E}/{stage}/*.json')):
        d = json.load(open(path))
        name = os.path.basename(path)[:-5]
        for ev, g in enumerate(d['growth']):
            ls = g.get('line_search_all')
            if not ls:
                continue
            rows.append((stage, name, ev, g.get('epoch'), ls.get('chosen_installed_minus_search_eval'), ls.get('chosen_installed_minus_search_train'), d['config']['variant'], d['config'].get('protect_regrowth_fanout'), g.get('rejected'), g['layer_index']))
print('events with line_search_all:', len(rows))
for stage in ('stageA', 'stageB'):
    r = [x for x in rows if x[0] == stage]
    ev = [abs(x[4]) for x in r if x[4] is not None]
    tr = [abs(x[5]) for x in r if x[5] is not None]
    print(stage, len(r), 'max|eval|', max(ev), 'max|train|', max(tr), 'n train nonzero', sum(1 for t in tr if t != 0))
# by arm (variant, protection)
by = collections.defaultdict(list)
for x in rows:
    arm = x[1].split('_seed')[0] + '_' + '_'.join(x[1].split('_seed')[1].split('_')[1:])
    by[arm].append(x)
print()
for arm, r in sorted(by.items()):
    ev = [abs(x[4]) for x in r if x[4] is not None]
    tr = [abs(x[5]) for x in r if x[5] is not None]
    print(f'{arm:55s} n={len(r):3d} max|eval|={max(ev):.3g} max|train|={max(tr):.3g} nonzero_train={sum(1 for t in tr if t!=0)} none={sum(1 for x in r if x[4] is None or x[5] is None)}')
print()
print('top 10 |train|:')
for x in sorted(rows, key=lambda x: -abs(x[5] or 0))[:10]:
    print(x)
print('top 5 |eval|:')
for x in sorted(rows, key=lambda x: -abs(x[4] or 0))[:5]:
    print(x)
print()
unprot = [x for x in rows if x[7] is None]
print('unprotected events:', len(unprot))
print('unprotected max|eval| =', max(abs(x[4]) for x in unprot), ' max|train| =', max(abs(x[5]) for x in unprot))
print('unprotected |eval| > 4e-7:', [(x[1], x[2], x[4]) for x in unprot if abs(x[4]) > 4e-7])
print('unprotected |eval| > 1e-7:', len([x for x in unprot if abs(x[4]) > 1e-7]), [(x[1][:40], x[2], f'{x[4]:.2e}') for x in unprot if abs(x[4]) > 1e-7])
tr_nz = [x for x in unprot if x[5] != 0]
print('unprotected events with train != 0:', len(tr_nz), 'of', len(unprot), '; baseline events:', len([x for x in unprot if x[6] == 'baseline']), 'with train==0:', len([x for x in unprot if x[6] == 'baseline' and x[5] == 0]))
print('non-baseline unprotected events with train == 0:', len([x for x in unprot if x[6] != 'baseline' and x[5] == 0]), 'of', len([x for x in unprot if x[6] != 'baseline']))
print('baseline events: max epoch / event index:', max(x[2] for x in unprot if x[6] == 'baseline'))
