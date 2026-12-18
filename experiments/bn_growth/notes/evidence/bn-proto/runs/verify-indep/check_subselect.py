"""Sub-selection (after and before reset_computation) and zeros_if_not_enough vs data pass.

Usage: python check_subselect.py <gromo src>
"""
import sys, warnings
import torch
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, "/private/tmp/claude-1188235592/s/874500987710/scratchpad/bn-proto/verify-indep")
torch.set_default_dtype(torch.float64)
import vlib
vlib.banner(); warnings.simplefilter("ignore")

def prep(kind, bias, reset):
    x, y = vlib.block_data(kind, 0, 32)
    b = vlib.build_block(kind, 0, 2, bias, None)
    b.train(); b.init_computation(); b.zero_grad()
    (((b(x) - y) ** 2).sum() / 32).backward(); b.update_computation()
    b.compute_optimal_updates(maximum_added_neurons=3, dtype=torch.float64)
    if reset:
        b.reset_computation()
    return b, x, y

for kind in ("linear", "conv"):
    for bias in (True, False):
        for reset in (True, False):
            for mode in ("keep1", "zeros1"):
                vlib.set_variant("V3")
                b, x, y = prep(kind, bias, reset)
                prev = b.first_layer
                full = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in prev._extension_moments.items()}
                if mode == "keep1":
                    b.sub_select_optimal_added_parameters(keep_neurons=1)
                else:
                    b.sub_select_optimal_added_parameters(keep_neurons=1, zeros_if_not_enough=True)
                mom = prev._extension_moments
                with torch.no_grad():
                    z = prev.extended_output_layer(b.pre_activation(x))
                m, v = vlib.per_channel_moments(z)
                k = z.shape[1]
                b.set_scaling_factor(0.7)
                res = {}
                with torch.no_grad():
                    for md in ("eval", "train"):
                        b.train(md == "train")
                        sc = b.extended_forward(x)
                        res[md] = sc
                if not reset:
                    b.reset_computation()
                b.apply_change(); b.delete_update()
                diffs = {}
                with torch.no_grad():
                    for md in ("eval", "train"):
                        b.train(md == "train")
                        diffs[md] = (b(x) - res[md]).abs().max().item()
                print(f"{kind:6s} bias={bias!s:5s} reset_before_subselect={reset!s:5s} {mode:6s} k={k} src={mom['source'][:30]:30s} "
                      f"stored mean {[f'{a:.3e}' for a in mom['mean'].tolist()]} datapass {[f'{a:.3e}' for a in m.tolist()]} "
                      f"stored var {[f'{a:.3e}' for a in mom['var'].tolist()]} datapass {[f'{a:.3e}' for a in v.tolist()]} "
                      f"first-of-full var {full['var'][0].item():.3e} | scored-installed eval {diffs['eval']:.1e} train {diffs['train']:.1e}")
