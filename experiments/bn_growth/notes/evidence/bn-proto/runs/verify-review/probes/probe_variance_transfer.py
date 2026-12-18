"""Probe 4: variance transfer / random-init extensions (create_layer_extensions) under V3.
(a) usual order (no statistics held): warning, D' falls back, scored vs installed.
(b) create_layer_extensions called while statistics are still held (before reset_computation):
    the hook computes moments from the freshly allocated default-init weights, then
    initialize_extensions / pairing overwrite the weights in place.
float64, CPU, LinearGrowingBlock 5 -> 4 (+4) -> 3 with Sequential(GrowingBatchNorm1d, ReLU)."""

import copy
import warnings

import torch

from common import unit_extension, detach_stale, installed, new_channel_after_norm, scored, variant
from gromo.containers.growing_block import LinearGrowingBlock
from gromo.modules.growing_normalisation import GrowingBatchNorm1d

torch.set_default_dtype(torch.float64)


def make(hold_statistics: bool):
    torch.manual_seed(0)
    block = LinearGrowingBlock(
        in_features=5, out_features=3, hidden_features=4,
        mid_activation=torch.nn.Sequential(GrowingBatchNorm1d(4), torch.nn.ReLU()),
        kwargs_first_layer={"use_bias": True}, downsample=torch.nn.Linear(5, 3),
    )
    x, y = torch.randn(64, 5), torch.randn(64, 3)
    block.train()
    for _ in range(3):  # populate running stats a little
        block(x)
    if hold_statistics:
        block.init_computation()
        ((block(x) - y) ** 2).sum().backward()
        block.update_computation()
    block.create_layer_extensions(
        extension_size=4, rescaling="vt_constraint_old_shape", neuron_pairing="vv_z_negz",
    )
    if hold_statistics:
        block.reset_computation()
    detach_stale(block)
    return block, x


for hold in (False, True):
    with variant("V3"), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        block, x = make(hold)
        m = block.first_layer._extension_moments
        with torch.no_grad():
            z = block.first_layer.extended_output_layer(block.pre_activation(x))
        print(f"== hold_statistics={hold}: moments source = {m and m['source']}")
        if m is not None:
            print(f"   stored var {[round(v, 6) for v in m['var'].tolist()]}")
            print(f"   data   var {[round(v, 6) for v in z.var(0, unbiased=False).tolist()]}")
        s = 0.5
        for train in (False, True):
            sc = scored(block, x, s, train)
            inst = installed(block, s, extension_size=4); inst.train(train)
            with torch.no_grad():
                gap = (inst(x) - sc).abs().max().item()
            raw, after = new_channel_after_norm(copy.deepcopy(installed(block, s, extension_size=4)), x, 4, train, z_unit=unit_extension(block, x))
            ratio = after.pow(2).mean(0).sqrt() / (s * raw).pow(2).mean(0).sqrt()
            print(f"   {'train' if train else 'eval '}: max|installed - scored| = {gap:.2e}; "
                  f"installed RMS(norm out)/RMS(s z) per new channel = {[round(r, 4) for r in ratio.tolist()]}")
        print("   BN-growth warnings:", sorted({str(w.message)[:90] for w in caught if 'GROMO_BN_GROWTH' in str(w.message)}))
