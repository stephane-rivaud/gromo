"""Prototype neutral-point GrowingLayerNorm (per-sample over features) in gromo 118be45b.

Scoring: the extension is shifted by the per-sample mean of the main pre-activation (base row = mean of
old rows) and normalised jointly with compensated gain/eps. Installing: gromo installs s*alpha, then the
test adds the base rows (mean of old rows and old biases) to the new rows, simulating an install hook.
"""
import math, warnings
import torch, torch.nn as nn, torch.nn.functional as F
import gromo
from gromo.modules.linear_growing_module import LinearGrowingModule
from gromo.modules.growing_normalisation import GrowingLayerNorm
warnings.filterwarnings("ignore")
print("gromo file:", gromo.__file__)

class NeutralLayerNorm(GrowingLayerNorm):
    def __init__(self, n, compensate=True, base=True):
        super().__init__(n, elementwise_affine=False)
        self.register_buffer("gain", torch.ones(()))
        self.compensate, self.base = compensate, base
    def forward(self, x):
        return self.gain * F.layer_norm(x, self.normalized_shape, None, None, self.eps)
    def grow(self, k):
        n = self.normalized_shape[0]; r = n / (n + k) if self.compensate else 1.0
        super().grow(k); self.gain = self.gain * math.sqrt(r); self.eps = self.eps * r
    def extended_forward(self, x, x_ext):
        if x_ext is None:
            return self(x), None
        n, k = x.shape[1], x_ext.shape[1]; r = n / (n + k) if self.compensate else 1.0
        if self.base:
            x_ext = x_ext + x.mean(1, keepdim=True)
        y = self.gain * math.sqrt(r) * F.layer_norm(torch.cat([x, x_ext], 1), (n + k,), None, None, self.eps * r)
        return y[:, :n], y[:, n:]

def run(s, compensate, base, seed=0):
    torch.manual_seed(seed)
    l1 = LinearGrowingModule(5, 4, post_layer_function=nn.Sequential(NeutralLayerNorm(4, compensate, base), nn.SELU()), name="l1")
    l2 = LinearGrowingModule(4, 3, previous_module=l1, name="l2"); l1.next_module = l2
    x = torch.randn(32, 5)
    y_before = l2(l1(x))
    W_old, b_old = l1.weight.detach().clone(), l1.bias.detach().clone()
    l2.create_layer_extensions(extension_size=2, output_extension_init="kaiming", input_extension_init="kaiming")
    l2.scaling_factor = s
    with torch.no_grad():
        h, h_ext = l1.extended_forward(x)
        y_scored, _ = l2.extended_forward(h, h_ext)
        l2.apply_change(scaling_factor=s, apply_previous=True, extension_size=2)
        if base:  # simulated install hook: new rows += mean of old rows, new biases += mean of old biases
            l1.layer.weight[4:] += W_old.mean(0); l1.layer.bias[4:] += b_old.mean()
        y_installed = l2(l1(x))
    return (y_scored - y_installed).abs().max().item(), (y_installed - y_before).abs().max().item()

for compensate, base in ((True, True), (False, False)):
    for s in (0.0, 0.5, 1.0):
        a, b = run(s, compensate, base)
        print(f"compensate={compensate!s:5} base={base!s:5} s={s}: |scored-installed|={a:.2e}  |installed-before|={b:.2e}")
