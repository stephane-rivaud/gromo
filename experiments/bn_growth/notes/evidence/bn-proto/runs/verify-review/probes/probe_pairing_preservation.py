"""Probe 5: vv_z_negz pairing (noise_ratio=0) should preserve the function at install.
Compare installed vs ungrown outputs, train and eval mode, for baseline and V3, when
create_layer_extensions runs with or without statistics held. float64, CPU."""

import copy
import warnings

import torch

from common import detach_stale, variant
from gromo.containers.growing_block import LinearGrowingBlock
from gromo.modules.growing_normalisation import GrowingBatchNorm1d

torch.set_default_dtype(torch.float64)
warnings.simplefilter("ignore")


def run(var: str, hold: bool) -> None:
    with variant(var):
        torch.manual_seed(0)
        block = LinearGrowingBlock(
            in_features=5, out_features=3, hidden_features=4,
            mid_activation=torch.nn.Sequential(GrowingBatchNorm1d(4), torch.nn.ReLU()),
            kwargs_first_layer={"use_bias": True}, downsample=torch.nn.Linear(5, 3),
        )
        x, y = torch.randn(64, 5), torch.randn(64, 3)
        block.train()
        for _ in range(3):
            block(x)
        if hold:
            block.init_computation()
            ((block(x) - y) ** 2).sum().backward()
            block.update_computation()
        block.create_layer_extensions(extension_size=4, neuron_pairing="vv_z_negz", noise_ratio=0.0)
        if hold:
            block.reset_computation()
        detach_stale(block)
        ungrown = copy.deepcopy(block)
        ungrown.delete_update()
        grown = copy.deepcopy(block)
        grown.set_scaling_factor(0.5)
        grown.apply_change(extension_size=4)
        grown.delete_update()
        gaps = []
        for train in (False, True):
            ungrown.train(train); grown.train(train)
            with torch.no_grad():
                gaps.append((grown(x) - ungrown(x)).abs().max().item())
        print(f"{var:8s} hold_statistics={hold!s:5s}: max|grown - ungrown| eval {gaps[0]:.2e}, train {gaps[1]:.2e}")


for var in ("baseline", "V3"):
    for hold in (False, True):
        run(var, hold)
