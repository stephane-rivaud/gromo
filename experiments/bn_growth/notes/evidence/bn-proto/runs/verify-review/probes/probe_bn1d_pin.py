"""Probe 6: is TestGrowingBatchNorm1d.test_extended_forward (pass-through pin) seed-dependent
under the default V3? Replays its body for seeds 0..49 (float32, eval mode, as the test)."""
import torch

import gromo
from gromo.modules.growing_normalisation import GrowingBatchNorm1d

print("gromo.__file__ =", gromo.__file__)
failures = []
for seed in range(50):
    torch.manual_seed(seed)
    bn = GrowingBatchNorm1d(num_features=32)
    bn.eval()
    x = torch.randn(8, 32)
    x_ext = torch.randn(8, 8)
    _, out = bn.extended_forward(x, x_ext)
    try:
        torch.testing.assert_close(out, x_ext)
    except AssertionError:
        failures.append(seed)
print(f"seeds failing the pass-through assert: {len(failures)}/50 -> {failures}")
