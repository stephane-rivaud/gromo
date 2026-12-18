"""(f) run durations: total seconds, epoch seconds, growth seconds, line_search_all seconds."""
import json, glob, os
P = '/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar'
def summary(path):
    d = json.load(open(path))
    ep = sum(e.get('seconds') or 0 for e in d['epochs'])
    gr = sum(g.get('seconds') or 0 for g in d['growth'])
    lsa = sum((g.get('line_search_all') or {}).get('seconds') or 0 for g in d['growth'])
    ab = d.get('final_ablation')
    n_s0 = sum(1 for g in d['growth'] if g.get('layer_index') in (0, 4) and not g.get('rejected'))
    gpu = (d.get('environment') or {}).get('gpu') or (d.get('environment') or {}).get('device_name')
    return d.get('seconds'), ep, gr, lsa, n_s0, d.get('final_parameters'), gpu, len(d['growth'])
print(f"{'run':62s} total_min epochs_min growth_min lsa_min  stage0_events params gpu")
for pat in ('round4/stageB/*.json', 'followup/results/resnet18_adam_baseline_eval_seed?.json', 'followup/results/resnet18_adam_V3_eval_seed?.json'):
    for path in sorted(glob.glob(f'{P}/{pat}')):
        t, ep, gr, lsa, s0, par, gpu, n = summary(path)
        print(f"{os.path.basename(path)[:62]:62s} {t/60 if t else float('nan'):8.1f} {ep/60:9.1f} {gr/60:9.1f} {lsa/60:7.1f} {s0:5d} {par} {gpu} n={n}")
