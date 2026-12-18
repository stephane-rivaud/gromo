"""Probe 2: _extension_moments is computed once, when extended_output_layer is assigned.
gromo has public APIs that rescale the extension weights in place afterwards
(scale_layer_extension, normalize_optimal_updates). Do the moments go stale, and what
does that do to the V3 install (eval with running stats, then train mode)?
float64, CPU, LinearGrowingBlock 5 -> 2 (+2) -> 3 with Sequential(GrowingBatchNorm1d, ReLU)."""

import copy

import torch

from common import unit_extension, first_norm, installed, linear_block, new_channel_after_norm, scored, variant
from gromo.modules.growing_normalisation import GrowingBatchNorm1d

torch.set_default_dtype(torch.float64)


def data_moments(block, x):
    with torch.no_grad():
        z = block.first_layer.extended_output_layer(block.pre_activation(x))
    return z.mean(0), z.var(0, unbiased=False)


def report(tag, block, x, s):
    m = block.first_layer._extension_moments
    mean_d, var_d = data_moments(block, x)
    print(f"  [{tag}] stored mean {m['mean'].tolist()} var {m['var'].tolist()}")
    print(f"  [{tag}] data   mean {mean_d.tolist()} var {var_d.tolist()}")
    for train in (False, True):
        sc = scored(block, x, s, train)
        inst = installed(block, s)
        inst.train(train)
        with torch.no_grad():
            out = inst(x)
        print(f"  [{tag}] {'train' if train else 'eval '} max|installed - scored| = {(out - sc).abs().max().item():.3e}")
    inst = installed(block, s)
    for train in (False, True):
        raw, after = new_channel_after_norm(copy.deepcopy(inst), x, 2, train, z_unit=unit_extension(block, x))
        ratio = (after.pow(2).mean(0).sqrt() / (s * raw).pow(2).mean(0).sqrt())
        # also compare with s*z exactly
        print(f"  [{tag}] installed {'train' if train else 'eval '}: RMS(norm output new ch) / RMS(s*z) = {ratio.tolist()}, "
              f"max|norm out - s*z| = {(after - s * raw).abs().max().item():.3e}")


with variant("V3"):
    s = 0.5
    mid = torch.nn.Sequential(GrowingBatchNorm1d(2), torch.nn.ReLU())
    block, x = linear_block(mid, batch=64)
    print("A. untouched candidate")
    report("A", block, x, s)

    print("B. scale_layer_extension(scale_output=3.0, scale_input=1.0) after compute_optimal_updates")
    b = copy.deepcopy(block)
    b.second_layer.scale_layer_extension(scale=None, scale_output=3.0, scale_input=1.0)
    report("B", b, x, s)

    print("C. block.normalize_optimal_updates() (legacy_normalization)")
    c = copy.deepcopy(block)
    w_before = c.first_layer.extended_output_layer.weight.detach().clone()
    c.normalize_optimal_updates()
    w_after = c.first_layer.extended_output_layer.weight.detach()
    print(f"  extension weight changed in place: ratio row norms {(w_after.norm(dim=1) / w_before.norm(dim=1)).tolist()}")
    report("C", c, x, s)

    print("D. same as B but moments refreshed by re-assigning the extension (needs data: stats kept)")
    d_block, _ = linear_block(torch.nn.Sequential(GrowingBatchNorm1d(2), torch.nn.ReLU()), batch=64, reset=False)
    d_block.second_layer.scale_layer_extension(scale=None, scale_output=3.0, scale_input=1.0)
    ext = d_block.first_layer.extended_output_layer
    d_block.first_layer.extended_output_layer = ext  # re-trigger the hook while S is available
    d_block.reset_computation()
    report("D", d_block, x, s)
