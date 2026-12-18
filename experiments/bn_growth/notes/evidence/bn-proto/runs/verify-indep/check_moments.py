"""Reference moments (mu_ref, sigma_ref^2) stored by the patch vs a direct data pass.

Usage: python check_moments.py <gromo src>

Blocks (no pre-activation, so the unit-scale new pre-activation z = alpha.x does
not depend on the mode) gather statistics over several batches; the data pass
evaluates the candidate rows on ALL samples used for the statistics.
"""

import sys
import warnings

import torch

sys.path.insert(0, sys.argv[1])
sys.path.insert(0, "/private/tmp/claude-1188235592/s/874500987710/scratchpad/bn-proto/verify-indep")
torch.set_default_dtype(torch.float64)
import vlib  # noqa: E402

vlib.banner()
warnings.simplefilter("ignore")


def prepare_multi(kind, hidden, bias, n_batches, batch_size, seed):
    x, y = vlib.block_data(kind, seed, n_batches * batch_size)
    block = vlib.build_block(kind, seed, hidden, bias, None)
    block.train()
    block.init_computation()
    for i in range(n_batches):
        xb, yb = x[i * batch_size : (i + 1) * batch_size], y[i * batch_size : (i + 1) * batch_size]
        block.zero_grad()
        (((block(xb) - yb) ** 2).sum() / xb.shape[0]).backward()
        block.update_computation()
    block.compute_optimal_updates(maximum_added_neurons=3, dtype=torch.float64)
    return block, x


print(f"{'kind':8s} {'hid':>3s} {'bias':5s} {'batches':>7s} | source | max |mean err|/rms | max var rel err")
rows = []
for kind in ("linear", "conv", "fullconv"):
    for hidden in (0, 4):
        if kind == "fullconv" and hidden == 0:
            continue
        for bias in (True, False):
            for n_batches, bs in ((1, 64), (4, 16), (8, 16)):
                for seed in (0, 1):
                    block, x = prepare_multi(kind, hidden, bias, n_batches, bs, seed)
                    prev = block.first_layer
                    mom = prev._extension_moments
                    with torch.no_grad():
                        z = prev.extended_output_layer(block.pre_activation(x))
                    m, v = vlib.per_channel_moments(z)
                    r = (v + m * m).sqrt()
                    mean_err = ((mom["mean"] - m).abs() / r).max().item()
                    var_err = ((mom["var"] - v).abs() / v).max().item()
                    rows.append((kind, hidden, bias, n_batches, mom["source"], mean_err, var_err))
                    print(f"{kind:8s} {hidden:3d} {str(bias):5s} {n_batches:3d}x{bs:<3d} seed{seed} | {mom['source']:52s} | {mean_err:.2e} | {var_err:.2e}")
