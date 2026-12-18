"""Independent verification helpers for the BN-growth prototype.

Written from scratch (does not import the implementer's harness or tests).
Every builder is deterministic from a seed so that each measurement can start
from a freshly prepared model instead of a deep copy.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Callable

import torch
import torch.nn as nn

import gromo
from gromo.containers.growing_block import (
    LinearGrowingBlock,
    RestrictedConv2dGrowingBlock,
    Conv2dGrowingBlock,
)
from gromo.modules.growing_normalisation import GrowingBatchNorm1d, GrowingBatchNorm2d
from gromo.modules.conv2d_growing_module import FullConv2dGrowingModule

IS_PATCHED = hasattr(
    __import__("gromo.modules.growing_normalisation", fromlist=["x"]),
    "bn_growth_variant",
)


def banner() -> None:
    """Print which gromo code runs."""
    print("gromo.__file__ =", gromo.__file__, "| patched =", IS_PATCHED, flush=True)


def set_variant(variant: str | None) -> None:
    """Select the prototype variant (read at call time by the patched code)."""
    if variant is None:
        os.environ.pop("GROMO_BN_GROWTH", None)
    else:
        os.environ["GROMO_BN_GROWTH"] = variant


def all_batch_norms(model: nn.Module) -> dict[str, nn.modules.batchnorm._BatchNorm]:
    """All batch-norm modules of a model, by qualified name."""
    return {
        name: m
        for name, m in model.named_modules()
        if isinstance(m, nn.modules.batchnorm._BatchNorm)
    }


def bn_buffer_snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    """Clone of every running_mean / running_var / num_batches_tracked buffer."""
    snap = {}
    for name, m in all_batch_norms(model).items():
        for b in ("running_mean", "running_var", "num_batches_tracked"):
            t = getattr(m, b, None)
            if t is not None:
                snap[f"{name}.{b}"] = t.detach().clone()
    return snap


def buffer_changes(before: dict, after: dict) -> dict[str, float]:
    """Max abs change per buffer (only buffers that changed)."""
    out = {}
    for k, v in before.items():
        w = after.get(k)
        if w is None or w.shape != v.shape:
            out[k] = float("nan")
            continue
        d = (w.double() - v.double()).abs().max().item() if v.numel() else 0.0
        if d != 0.0:
            out[k] = d
    return out


def make_data(seed: int, n: int, in_shape: tuple, out_dim: int, classes: bool = False):
    """Inputs and nonlinear targets from a fixed generator."""
    g = torch.Generator().manual_seed(1000 + seed)
    dtype = torch.get_default_dtype()
    x = torch.randn((n, *in_shape), generator=g, dtype=dtype)
    flat = x.flatten(1)
    a = torch.randn(flat.shape[1], 8, generator=g, dtype=dtype) / flat.shape[1] ** 0.5
    b = torch.randn(8, out_dim, generator=g, dtype=dtype)
    y = torch.tanh(flat @ a) @ b + 0.1 * torch.randn(n, out_dim, generator=g, dtype=dtype)
    if classes:
        y = y.argmax(dim=1)
    return x, y


def growing_norm_of_block(block) -> GrowingBatchNorm1d | GrowingBatchNorm2d | None:
    """The GrowingBatchNorm right after the first layer of a block, if any."""
    f = block.first_layer.post_layer_function
    if isinstance(f, nn.Sequential) and len(f) > 0:
        f = f[0]
    return f if isinstance(f, (GrowingBatchNorm1d, GrowingBatchNorm2d)) else None


def build_block(
    kind: str,
    seed: int,
    hidden: int,
    bias: bool,
    bn_kwargs: dict | None,
    use_bn: bool = True,
):
    """Linear or conv growing block with Sequential(GrowingBatchNorm, ReLU) mid activation."""
    torch.manual_seed(seed)
    dtype = torch.get_default_dtype()
    if kind == "linear":
        norm = GrowingBatchNorm1d(hidden, **(bn_kwargs or {}), dtype=dtype)
        mid = nn.Sequential(norm, nn.ReLU()) if use_bn else nn.ReLU()
        block = LinearGrowingBlock(
            5,
            3,
            hidden_features=hidden,
            mid_activation=mid,
            kwargs_layer={"use_bias": bias},
            downsample=nn.Linear(5, 3),
        )
    elif kind in ("conv", "fullconv"):
        norm = GrowingBatchNorm2d(hidden, **(bn_kwargs or {}), dtype=dtype)
        mid = nn.Sequential(norm, nn.ReLU()) if use_bn else nn.ReLU()
        extra = {} if kind == "conv" else {"growing_conv_type": FullConv2dGrowingModule}
        block = RestrictedConv2dGrowingBlock(
            3,
            4,
            kernel_size=3,
            hidden_channels=hidden,
            mid_activation=mid,
            kwargs_layer={"use_bias": bias, "padding": 1},
            downsample=nn.Conv2d(3, 4, 1),
            **extra,
        ) if kind == "conv" else Conv2dGrowingBlock(
            3,
            4,
            kernel_size=3,
            hidden_channels=hidden,
            mid_activation=mid,
            kwargs_layer={"use_bias": bias, "padding": 1},
            downsample=nn.Conv2d(3, 4, 1),
            **extra,
        )
    else:
        raise ValueError(kind)
    return block.to(dtype)


def block_data(kind: str, seed: int, n: int):
    """Data for the blocks."""
    if kind == "linear":
        return make_data(seed, n, (5,), 3)
    x, _ = make_data(seed, n, (3, 6, 6), 4)
    g = torch.Generator().manual_seed(2000 + seed)
    w = torch.randn(4, 3, 3, 3, generator=g, dtype=x.dtype)
    y = torch.tanh(nn.functional.conv2d(x, w, padding=1))
    return x, y


def prepare_block_growth(
    kind: str,
    seed: int,
    hidden: int,
    bias: bool,
    bn_kwargs: dict | None,
    x: torch.Tensor,
    y: torch.Tensor,
    stats_mode: str = "train",
    k: int = 2,
    use_bn: bool = True,
    solver_dtype: torch.dtype | None = None,
    pretrain_steps: int = 0,
):
    """Build a block, (optionally) pretrain, gather statistics and compute a candidate."""
    block = build_block(kind, seed, hidden, bias, bn_kwargs, use_bn=use_bn)
    if pretrain_steps:
        opt = torch.optim.SGD(block.parameters(), lr=0.01)
        block.train()
        for _ in range(pretrain_steps):
            opt.zero_grad()
            ((block(x) - y) ** 2).mean().backward()
            opt.step()
    block.train(stats_mode == "train")
    block.init_computation()
    block.zero_grad()
    loss = ((block(x) - y) ** 2).sum() / x.shape[0]
    loss.backward()
    block.update_computation()
    block.compute_optimal_updates(
        maximum_added_neurons=k, dtype=solver_dtype or torch.get_default_dtype()
    )
    block.reset_computation()
    block.zero_grad()
    return block


def mse(out: torch.Tensor, y: torch.Tensor) -> float:
    """Mean squared error summed over outputs, averaged over samples."""
    return (((out - y) ** 2).sum() / out.shape[0]).item()


class NewChannelCapture:
    """Forward hook that records the norm's output on channels [c_old:]."""

    def __init__(self, norm: nn.Module, c_old: int):
        self.c_old = c_old
        self.value = None
        self.handle = norm.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self.value = output[:, self.c_old :].detach().clone()
        self.input = inputs[0][:, self.c_old :].detach().clone()

    def remove(self):
        self.handle.remove()


def per_channel_moments(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel mean and (biased) variance over batch and spatial positions."""
    c = t.shape[1]
    flat = t.transpose(0, 1).reshape(c, -1).double()
    return flat.mean(1), flat.var(1, unbiased=False)


def rms(t: torch.Tensor) -> torch.Tensor:
    """Per-channel RMS over batch and spatial positions."""
    c = t.shape[1]
    return t.transpose(0, 1).reshape(c, -1).double().pow(2).mean(1).sqrt()


def fmt(v: float) -> str:
    """Short scientific format."""
    if v is None:
        return "None"
    return f"{v:.3e}"
