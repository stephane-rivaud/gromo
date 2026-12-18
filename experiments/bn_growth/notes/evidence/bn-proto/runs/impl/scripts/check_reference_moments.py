"""Check the stored reference moments of the new pre-activation against a data pass.

For growing blocks (linear and conv, with and without bias in the first layer,
hidden width 0 and > 0, restricted and full conv), the statistics are collected
over 3 batches, ``compute_optimal_updates`` stores ``first_layer._extension_moments``
(mean and variance of z = alpha.x (+ b) over samples and positions), and the same
moments are computed directly from z on the same data (block.pre_activation(x) is
the first layer's input). Run with PYTHONPATH=<snapshot>/src.
"""
import copy
import warnings

import torch

import gromo
from gromo.containers.growing_block import Conv2dGrowingBlock, LinearGrowingBlock
from gromo.modules.conv2d_growing_module import (
    FullConv2dGrowingModule,
    RestrictedConv2dGrowingModule,
)
from gromo.modules.growing_normalisation import GrowingBatchNorm1d, GrowingBatchNorm2d

print("gromo.__file__ =", gromo.__file__)
torch.set_default_dtype(torch.float64)
warnings.filterwarnings("ignore", category=UserWarning)


def build(kind: str, hidden: int, use_bias: bool, conv_type=RestrictedConv2dGrowingModule):
    if kind == "linear":
        return LinearGrowingBlock(
            in_features=5, out_features=3, hidden_features=hidden,
            mid_activation=torch.nn.Sequential(GrowingBatchNorm1d(hidden), torch.nn.ReLU()),
            kwargs_first_layer={"use_bias": use_bias}, downsample=torch.nn.Linear(5, 3),
        ), (5,)
    return Conv2dGrowingBlock(
        in_channels=3, out_channels=3, kernel_size=3, hidden_channels=hidden,
        mid_activation=torch.nn.Sequential(GrowingBatchNorm2d(hidden), torch.nn.ReLU()),
        kwargs_first_layer={"use_bias": use_bias, "padding": 1},
        kwargs_second_layer={"padding": 1, "input_size": (6, 6)},
        growing_conv_type=conv_type,
    ), (3, 6, 6)


def run(kind, hidden, use_bias, conv_type=RestrictedConv2dGrowingModule, seed=0):
    torch.manual_seed(seed)
    block, shape = build(kind, hidden, use_bias, conv_type)
    batches = [torch.randn(16, *shape) for _ in range(3)]
    targets = [torch.randn(16, *((3,) if kind == "linear" else (3, 6, 6))) for _ in range(3)]
    block.train()
    block.init_computation()
    for x, y in zip(batches, targets):
        block.zero_grad()
        ((block(x) - y) ** 2).sum().backward()
        block.update_computation()
    block.compute_optimal_updates(maximum_added_neurons=2)
    first = block.first_layer
    moments = first._extension_moments
    with torch.no_grad():
        z = torch.cat([first.extended_output_layer(block.pre_activation(x)) for x in batches])
        per_channel = z.transpose(0, 1).reshape(z.shape[1], -1)
        mean, var = per_channel.mean(1), per_channel.var(1, unbiased=False)
        rms = (per_channel**2).mean(1).sqrt()
    if moments is None:
        print(f"{kind:6s} {conv_type.__name__ if kind=='conv' else '':31s} hidden={hidden} bias={use_bias!s:5s}: no moments stored")
        return
    mean_err = ((moments["mean"] - mean).abs() / rms).max().item()
    var_err = ((moments["var"] - var).abs() / var).max().item()
    print(
        f"{kind:6s} {conv_type.__name__ if kind=='conv' else '':31s} hidden={hidden} bias={use_bias!s:5s} "
        f"source={moments['source']!r:55s} max|dmean|/rms={mean_err:.2e} max|dvar|/var={var_err:.2e}"
    )


for kind in ("linear", "conv"):
    for hidden in (0, 4):
        for use_bias in (True, False):
            run(kind, hidden, use_bias)
for hidden in (0, 4):
    for use_bias in (True, False):
        run("conv", hidden, use_bias, conv_type=FullConv2dGrowingModule)
