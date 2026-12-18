"""Shared helpers for the growth-through-normalisation checks (float64 throughout)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)


def maxerr(a: torch.Tensor, b: torch.Tensor) -> float:
    """Return the max absolute difference between two tensors."""
    return (a - b).abs().max().item()


def ln_last(x: torch.Tensor, g=None, b=None, eps: float = 1e-5) -> torch.Tensor:
    """LayerNorm over the last dimension (per token), torch implementation."""
    return F.layer_norm(x, (x.shape[-1],), g, b, eps)


def ln_channels_first(x: torch.Tensor, g=None, b=None, eps: float = 1e-5) -> torch.Tensor:
    """LayerNorm over channels only at every spatial position of an NCHW tensor."""
    y = F.layer_norm(x.movedim(1, -1), (x.shape[1],), g, b, eps)
    return y.movedim(-1, 1)


def ln_chw(x: torch.Tensor, g=None, b=None, eps: float = 1e-5) -> torch.Tensor:
    """LayerNorm jointly over [C, H, W] (Demeter / gromo conv DAG node)."""
    return F.layer_norm(x, tuple(x.shape[1:]), g, b, eps)


def rms(x: torch.Tensor, ndims: int, g=None, eps: float = 1e-5) -> torch.Tensor:
    """RMSNorm over the trailing ``ndims`` dimensions, torch implementation."""
    return F.rms_norm(x, tuple(x.shape[-ndims:]), g, eps)


def gated_norm(
    x: torch.Tensor,
    new_mask: torch.Tensor,
    lam: torch.Tensor | float,
    dims: tuple[int, ...],
    g: torch.Tensor | None = None,
    b: torch.Tensor | None = None,
    eps: float = 1e-5,
    kind: str = "ln",
    gate_new_centering: bool = False,
) -> torch.Tensor:
    """Norm whose statistics weight the new elements by ``lam`` in [0, 1].

    mu_lam = (sum_old x + lam sum_new x) / (N_old + lam N_new), and likewise for the
    (biased) variance about mu_lam, or for the mean square when ``kind == "rms"``.

    Parameters
    ----------
    x: input, any shape.
    new_mask: boolean tensor broadcastable to x, True on new elements.
    lam: gate value (float or 0-d tensor, may require grad).
    dims: dimensions over which statistics are taken.
    g, b: affine parameters broadcastable to x (or None).
    eps: variance epsilon.
    kind: "ln" (centre and scale) or "rms" (scale only).
    gate_new_centering: if True, new elements are centred by lam * mu_lam instead of
        mu_lam, so at lam = 0 they are only scaled by the old statistic.
    """
    weight = torch.where(new_mask, torch.as_tensor(lam) * torch.ones_like(x), torch.ones_like(x))
    total = weight.sum(dim=dims, keepdim=True)
    if kind == "rms":
        mean_square = (weight * x * x).sum(dim=dims, keepdim=True) / total
        y = x / torch.sqrt(mean_square + eps)
    else:
        mu = (weight * x).sum(dim=dims, keepdim=True) / total
        var = (weight * (x - mu) ** 2).sum(dim=dims, keepdim=True) / total
        centre = mu
        if gate_new_centering:
            centre = torch.where(new_mask, torch.as_tensor(lam) * mu, mu)
        y = (x - centre) / torch.sqrt(var + eps)
    if g is not None:
        y = y * g
    if b is not None:
        y = y + b
    return y


def smooth_field(batch: int, channels: int, height: int, width: int, sigma: float) -> torch.Tensor:
    """Gaussian-blurred white noise (a cheap stand-in for natural-image-like input)."""
    noise = torch.randn(batch, channels, height, width)
    radius = int(3 * sigma) + 1
    coords = torch.arange(-radius, radius + 1, dtype=torch.float64)
    kernel_1d = torch.exp(-(coords**2) / (2 * sigma**2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel = (kernel_1d[:, None] * kernel_1d[None, :])[None, None].repeat(channels, 1, 1, 1)
    out = F.conv2d(F.pad(noise, (radius,) * 4, mode="circular"), kernel, groups=channels)
    return out / out.std()


def header(title: str) -> None:
    """Print a section header."""
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)


SQRT = math.sqrt
