"""Shared helpers for the independent verification of the norm-growth note (float64)."""
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)


def ln_last(x: torch.Tensor, nd: int, eps: float, g=None, b=None) -> torch.Tensor:
    """LayerNorm over the last nd dims, written by hand (biased variance, eps inside sqrt)."""
    dims = tuple(range(-nd, 0))
    mu = x.mean(dim=dims, keepdim=True)
    var = ((x - mu) ** 2).mean(dim=dims, keepdim=True)
    y = (x - mu) / torch.sqrt(var + eps)
    if g is not None:
        y = y * g
    if b is not None:
        y = y + b
    return y


def rms_last(x: torch.Tensor, nd: int, eps: float, g=None) -> torch.Tensor:
    """RMSNorm over the last nd dims, by hand."""
    dims = tuple(range(-nd, 0))
    ms = (x ** 2).mean(dim=dims, keepdim=True)
    y = x / torch.sqrt(ms + eps)
    if g is not None:
        y = y * g
    return y


def ln_channels_first(x: torch.Tensor, eps: float, g=None, b=None) -> torch.Tensor:
    """Per-position LayerNorm over C for (N, C, H, W) input; g, b shape (C,)."""
    mu = x.mean(dim=1, keepdim=True)
    var = ((x - mu) ** 2).mean(dim=1, keepdim=True)
    y = (x - mu) / torch.sqrt(var + eps)
    if g is not None:
        y = y * g.view(1, -1, 1, 1)
    if b is not None:
        y = y + b.view(1, -1, 1, 1)
    return y


def maxabs(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a - b).abs().max().item()


def rel_rms(a: torch.Tensor, ref: torch.Tensor) -> float:
    return ((a - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
