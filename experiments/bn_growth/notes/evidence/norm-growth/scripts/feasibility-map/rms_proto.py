"""Prototype GrowingRMSNorm (neutral-point compensation) plugged into gromo 118be45b sequential growth."""
import math, warnings
import torch, torch.nn as nn, torch.nn.functional as F
import gromo
from gromo.modules.linear_growing_module import LinearGrowingModule
warnings.filterwarnings("ignore")
print("gromo file:", gromo.__file__)

class GrowingRMSNorm(nn.RMSNorm):
    """RMSNorm whose growth keeps the old channels' outputs when new channels are 0."""
    def __init__(self, n, eps=1e-5, compensate=True):
        super().__init__(n, eps=eps)
        self.compensate = compensate
    def _virtual(self, k):
        n = self.normalized_shape[0]
        r = n / (n + k) if self.compensate else 1.0
        w = torch.cat([self.weight * math.sqrt(r), torch.ones(k, dtype=self.weight.dtype)])
        return w, self.eps * r
    def grow(self, k):
        w, eps = self._virtual(k)
        self.weight = nn.Parameter(w.detach()); self.eps = eps
        self.normalized_shape = (self.normalized_shape[0] + k,)
    def extended_forward(self, x, x_ext):
        if x_ext is None:
            return (self(x) if x is not None else None), None
        n, k = x.shape[1], x_ext.shape[1]
        w, eps = self._virtual(k)
        y = F.rms_norm(torch.cat([x, x_ext], 1), (n + k,), w, eps)
        return y[:, :n], y[:, n:]

def run(s, compensate, seed=0):
    torch.manual_seed(seed)
    l1 = LinearGrowingModule(5, 4, post_layer_function=nn.Sequential(GrowingRMSNorm(4, compensate=compensate), nn.ReLU()), name="l1")
    l2 = LinearGrowingModule(4, 3, previous_module=l1, name="l2")
    l1.next_module = l2
    with torch.no_grad():
        l1.post_layer_function[0].weight.uniform_(0.5, 1.5)
    x = torch.randn(32, 5)
    y_before = l2(l1(x))
    l2.create_layer_extensions(extension_size=2, output_extension_init="kaiming", input_extension_init="kaiming")
    l2.scaling_factor = s  # input ext s, delta s^2, l1.output_extension_scaling s
    with torch.no_grad():
        h, h_ext = l1.extended_forward(x)
        y_scored, _ = l2.extended_forward(h, h_ext)
        l2.apply_change(scaling_factor=s, apply_previous=True, extension_size=2)
        y_installed = l2(l1(x))
    return (y_scored - y_installed).abs().max().item(), (y_installed - y_before).abs().max().item()

for comp in (True, False):
    for s in (0.0, 0.5, 1.0):
        d_si, d_ib = run(s, comp)
        print(f"compensate={comp!s:5} s={s}: |scored-installed|={d_si:.2e}  |installed-before|={d_ib:.2e}")
