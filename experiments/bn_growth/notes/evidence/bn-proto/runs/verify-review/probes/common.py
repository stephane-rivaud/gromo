"""Shared helpers for the review probes (CPU; float64 unless stated)."""

import copy
import os
from contextlib import contextmanager

import torch

import gromo
from gromo.containers.growing_block import LinearGrowingBlock
from gromo.modules.growing_normalisation import GrowingBatchNorm, GrowingBatchNorm1d

print("gromo.__file__ =", gromo.__file__)


@contextmanager
def variant(name: str):
    """Temporarily set GROMO_BN_GROWTH."""
    old = os.environ.get("GROMO_BN_GROWTH")
    os.environ["GROMO_BN_GROWTH"] = name
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("GROMO_BN_GROWTH", None)
        else:
            os.environ["GROMO_BN_GROWTH"] = old


def detach_stale(module: torch.nn.Module) -> None:
    """Detach non-leaf cached tensors so deepcopy works."""
    for sub in module.modules():
        for key, value in list(vars(sub).items()):
            if isinstance(value, torch.Tensor) and not value.is_leaf:
                sub.__dict__[key] = value.detach()


def linear_block(mid: torch.nn.Module, hidden: int = 2, seed: int = 0, reset: bool = True,
                 use_bias: bool = True, batch: int = 32):
    """LinearGrowingBlock 5 -> hidden -> 3 with a 2-neuron candidate from one train batch."""
    torch.manual_seed(seed)
    block = LinearGrowingBlock(
        in_features=5, out_features=3, hidden_features=hidden, mid_activation=mid,
        kwargs_first_layer={"use_bias": use_bias}, downsample=torch.nn.Linear(5, 3),
    )
    x, y = torch.randn(batch, 5), torch.randn(batch, 3)
    block.train()
    block.init_computation()
    ((block(x) - y) ** 2).sum().backward()
    block.update_computation()
    block.compute_optimal_updates(maximum_added_neurons=2, dtype=torch.float64)
    if reset:
        block.reset_computation()
    detach_stale(block)
    return block, x


def first_norm(block) -> GrowingBatchNorm:
    return next(m for m in block.first_layer.post_layer_function.modules()
                if isinstance(m, GrowingBatchNorm))


def scored(block, x, s, train):
    c = copy.deepcopy(block)
    c.set_scaling_factor(s)
    c.train(train)
    with torch.no_grad():
        return c.extended_forward(x)


def installed(block, s, extension_size=None):
    c = copy.deepcopy(block)
    c.set_scaling_factor(s)
    c.apply_change(extension_size=extension_size)
    c.delete_update()
    return c


def new_channel_after_norm(block_installed, x, k_old, train, z_unit=None):
    """(s-free reference, norm output on the new channels) of an installed block.

    The reference is z_unit (the candidate's unit-scale new pre-activation) when given,
    else the installed new pre-activation (equal to z_unit only for a D' install).
    """
    b = block_installed
    b.train(train)
    with torch.no_grad():
        pre = b.first_layer.layer(b.pre_activation(x))
        fn = b.first_layer.post_layer_function
        norm = fn[0] if isinstance(fn, torch.nn.Sequential) else fn
        reference = pre[:, k_old:] if z_unit is None else z_unit
        return reference, norm(pre)[:, k_old:]


def unit_extension(block, x):
    """Unit-scale new pre-activation of the candidate (before install)."""
    with torch.no_grad():
        return block.first_layer.extended_output_layer(block.pre_activation(x))
