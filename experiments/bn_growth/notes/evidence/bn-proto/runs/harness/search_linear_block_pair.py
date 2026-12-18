"""Exploratory: look for the LinearGrowingBlock config behind "scores 1.0781, installs 1.0074 at gamma=0.5".

The #305 review quotes that pair without a script. This tries small variants of the
sk_module_level.py setup (train mode, BatchNorm1d, gamma = 0.5) and prints any
(scored, installed) pair that rounds to (1.0781, 1.0074).

Usage: PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<snapshot>/src python search_linear_block_pair.py
"""

import itertools

import torch
from torch import nn

import gromo
from gromo.containers.growing_block import LinearGrowingBlock
from gromo.modules.growing_normalisation import GrowingBatchNorm1d


print("gromo.__file__ =", gromo.__file__)
torch.set_default_dtype(torch.float64)


def run(seed: int, bare: bool, n_samples: int, hidden: int, downsample: bool,
        data_first: bool, max_neurons: int) -> tuple[float, float, float]:
    """Train-mode before / scored / installed MSE at gamma = 0.5."""
    torch.manual_seed(seed)
    if data_first:
        x = torch.randn(n_samples, 5)
        y = torch.randn(n_samples, 3)
    norm = GrowingBatchNorm1d(hidden)
    out_features = 3 if downsample else 5
    block = LinearGrowingBlock(
        in_features=5, out_features=out_features, hidden_features=hidden,
        mid_activation=norm if bare else nn.Sequential(norm, nn.ReLU()),
        downsample=nn.Linear(5, 3) if downsample else nn.Identity(),
        device=torch.device("cpu"),
    )
    if not data_first:
        x = torch.randn(n_samples, 5)
        y = torch.randn(n_samples, 3)
    if not downsample:
        y = torch.randn(n_samples, 5)
    block.train(True)
    block.init_computation()
    block.zero_grad()
    ((block(x) - y) ** 2).sum().backward()
    block.update_computation()
    block.compute_optimal_updates(maximum_added_neurons=max_neurons)
    block.reset_computation()
    with torch.no_grad():
        before = float(((block(x) - y) ** 2).mean())
        block.set_scaling_factor(0.5)
        scored = float(((block.extended_forward(x) - y) ** 2).mean())
        block.apply_change()
        installed = float(((block(x) - y) ** 2).mean())
    return before, scored, installed


hits = 0
n_ran = 0
n_failed = 0
for seed, bare, n_samples, hidden, downsample, data_first, max_neurons in itertools.product(
    range(6), (False, True), (32, 64, 128), (2, 4, 8), (True, False), (False, True), (1, 2)
):
    try:
        before, scored, installed = run(seed, bare, n_samples, hidden, downsample,
                                        data_first, max_neurons)
    except Exception as error:  # some variants are invalid (e.g. too few neurons)
        n_failed += 1
        continue
    n_ran += 1
    if round(scored, 4) == 1.0781 or round(installed, 4) == 1.0074:
        hits += 1
        print(f"HIT seed={seed} bare={bare} n={n_samples} hidden={hidden} "
              f"downsample={downsample} data_first={data_first} max={max_neurons}: "
              f"before={before:.6f} scored={scored:.6f} installed={installed:.6f}")
print("hits:", hits, "ran:", n_ran, "failed:", n_failed)
