"""Twin pairs (free vs replay, same arm): at the first divergent event, does the
eval- or train-mode realised drop difference predict next-epoch outcomes?"""
import json, os
B = '/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar'
F, R3 = f'{B}/followup/results', f'{B}/round3/results'
pairs = []
for s in range(3):
    pairs += [(f'{F}/resnet18_adam_V3_eval_seed{s}.json', f'{F}/resnet18_adam_V3_eval_seed{s}_replay-baseline.json'),
              (f'{F}/resnet18_adam_baseline_eval_seed{s}.json', f'{F}/resnet18_adam_baseline_eval_seed{s}_replay-V3.json')]
    for tag in ('gf1', 'keepopt', 'rgf0.2'):
        pairs.append((f'{R3}/resnet18_adam_V3_eval_seed{s}_{tag}.json', f'{R3}/resnet18_adam_V3_eval_seed{s}_{tag}_replay-V3.json'))
    pairs.append((f'{R3}/resnet18_adam_baseline_eval_seed{s}_keepopt.json', f'{R3}/resnet18_adam_baseline_eval_seed{s}_keepopt_replay-V3.json'))
    pairs.append((f'{R3}/resnet18_sgd_V3_eval_seed{s}.json', f'{R3}/resnet18_sgd_V3_eval_seed{s}_replay-adam-V3.json'))
    sb = f'{R3}/resnet18_sgd_baseline_eval_seed{s}.json'
    if not os.path.exists(sb): sb = f'{F}/resnet18_sgd_baseline_eval_seed{s}.json'
    pairs.append((sb, f'{R3}/resnet18_sgd_baseline_eval_seed{s}_replay-adam-V3.json'))
sgn = lambda x: (x > 0) - (x < 0)
tally = {k: 0 for k in ('ev_acc', 'tr_acc', 'ev_trl', 'tr_trl', 'ev_tlafter', 'tr_tlafter', 'n', 'disagree', 'tr_right_dis', 'ev_right_dis')}
for a, b in pairs:
    A, Bj = json.load(open(a)), json.load(open(b))
    e = next(i for i, (x, y) in enumerate(zip(A['growth'], Bj['growth'])) if x['layer_index'] != y['layer_index'])
    ga, gb = A['growth'][e], Bj['growth'][e]
    same = ga['loss_before_eval'] == gb['loss_before_eval'] and ga['loss_before_train'] == gb['loss_before_train']
    dev = (ga['loss_before_eval'] - ga['loss_installed_eval']) - (gb['loss_before_eval'] - gb['loss_installed_eval'])
    dtr = (ga['loss_before_train'] - ga['loss_installed_train']) - (gb['loss_before_train'] - gb['loss_installed_train'])
    ep = ga['epoch']  # growth after epoch ep; next epoch record index ep (0-based ep+1)
    acc = A['epochs'][ep]['test_accuracy'] - Bj['epochs'][ep]['test_accuracy']
    trl = -(A['epochs'][ep]['train_loss'] - Bj['epochs'][ep]['train_loss'])
    tla = -(ga['test_loss_after'] - gb['test_loss_after'])
    tally['n'] += 1
    tally['ev_acc'] += sgn(dev) == sgn(acc); tally['tr_acc'] += sgn(dtr) == sgn(acc)
    tally['ev_trl'] += sgn(dev) == sgn(trl); tally['tr_trl'] += sgn(dtr) == sgn(trl)
    tally['ev_tlafter'] += sgn(dev) == sgn(tla); tally['tr_tlafter'] += sgn(dtr) == sgn(tla)
    if sgn(dev) != sgn(dtr):
        tally['disagree'] += 1; tally['tr_right_dis'] += sgn(dtr) == sgn(acc); tally['ev_right_dis'] += sgn(dev) == sgn(acc)
    print(f"{os.path.basename(a)[:-5]:42s} e{e} same={same} layers {ga['layer_index']}/{gb['layer_index']} dEval {dev:+.4f} dTrain {dtr:+.4f} dAccNext {acc:+.4f}")
print(tally)
