"""M6: BatchNorm and an amplitude placed before vs after the norm.

Training mode, new channel pre-norm = s*v + s*beta:
    BN = s (v - mean_B v) / sqrt(s^2 var_B v + eps)
eps = 0: equals (v - mean)/std for every s > 0 (amplitude erased), 0/0 at s = 0.
eps > 0: smooth in s, linear for s << s* = sqrt(eps)/std_B(v) with slope (v - mean)/sqrt(eps),
         saturating to the s-free value for s >> s*.
"""

import torch
import torch.nn.functional as F

from common import header, maxerr

torch.manual_seed(0)
B = 64
x_old = torch.randn(B, 5) * 3 + 2
v = torch.randn(B, 1) * 0.7 + 0.4
beta = 1.3

try:
    F.batch_norm(torch.randn(4, 2), None, None, None, None, True, 0.0, 0.0)
except ValueError as exc:
    print(f"note: torch training-mode batch_norm with eps=0 -> ValueError: {exc}")
header("M6  training mode, amplitude s on the incoming weights and bias (pre-norm)")
for eps in (1e-5, 0.0):
    std_v = v.var(unbiased=False).sqrt().item()
    s_star = (eps**0.5) / std_v if eps > 0 else 0.0
    print(f" eps={eps:g}: s* = sqrt(eps)/std(v) = {s_star:.2e}")
    s_free = (v - v.mean()) / v.var(unbiased=False).sqrt()
    for s in (0.0, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0):
        z = s * v + s * beta
        t = torch.cat([x_old, z], 1)
        if eps > 0:
            y = F.batch_norm(t, None, None, None, None, True, 0.0, eps)
        else:  # torch 2.15 refuses eps=0 in training mode: manual formula
            y = (t - t.mean(0)) / t.var(0, unbiased=False).sqrt()
        y_new = y[:, -1:]
        lin = s * (v - v.mean()) / (eps**0.5) if eps > 0 else torch.full_like(v, float("nan"))
        print(
            f"   s={s:<7g} max|BN(new)|={y_new.abs().max().item():.4e}"
            f"  |BN(new) - s-free value|={maxerr(y_new, s_free):.3e}"
            + (f"  |BN(new) - s(v-m)/sqrt(eps)|/max|.|={(maxerr(y_new, lin)/max(lin.abs().max().item(),1e-300)):.2e}" if eps > 0 else "")
        )
    y_ref = F.batch_norm(x_old, None, None, None, None, True, 0.0, eps) if eps > 0 else (x_old - x_old.mean(0)) / x_old.var(0, unbiased=False).sqrt()
    print(f"   old channels with vs without the new one: err {maxerr(y[:, :5], y_ref):.1e}")

header("M6  amplitude after the norm (new BN gain = s, incoming at unit scale)")
eps = 1e-5
for s in (0.0, 1e-3, 1.0):
    gain = torch.cat([torch.ones(5), torch.tensor([s])])
    y = F.batch_norm(torch.cat([x_old, v + beta], 1), None, None, gain, torch.zeros(6), True, 0.0, eps)
    expected = s * (v - v.mean()) / torch.sqrt(v.var(unbiased=False) + eps)
    print(f"   s={s:<6g}: |new output - s (v-m)/sqrt(var+eps)| = {maxerr(y[:, -1:], expected):.1e} (linear in s, 0 at s=0)")

header("M6  eval mode (running statistics): per-channel affine map")
rm = torch.cat([torch.randn(5), torch.zeros(1)])
rv = torch.cat([torch.rand(5) + 0.5, torch.ones(1)])
for s in (0.0, 0.5):
    z = s * v
    y = F.batch_norm(torch.cat([x_old, z], 1), rm, rv, None, None, False, 0.0, 1e-5)
    y_ref = F.batch_norm(x_old, rm[:5], rv[:5], None, None, False, 0.0, 1e-5)
    print(f"   s={s}: old channels err {maxerr(y[:, :5], y_ref):.1e}; new = s v / sqrt(1+eps): err {maxerr(y[:, -1:], z / (1 + 1e-5) ** 0.5):.1e};"
          f" pass-through (identity) vs installed: {maxerr(y[:, -1:], z):.2e}")

header("M6  batch size 1")
try:
    F.batch_norm(torch.randn(1, 3), None, None, None, None, True, 0.0, 1e-5)
    print("   BatchNorm1d-style input (1, C), training: no error")
except Exception as exc:  # noqa: BLE001
    print(f"   BatchNorm1d-style input (1, C), training: {type(exc).__name__}: {str(exc)[:70]}")
try:
    torch.nn.BatchNorm1d(3)(torch.randn(1, 3))
    print("   nn.BatchNorm1d (1, C), training: no error")
except Exception as exc:  # noqa: BLE001
    print(f"   nn.BatchNorm1d (1, C), training: {type(exc).__name__}: {str(exc)[:70]}")
y = F.batch_norm(torch.randn(1, 3, 4, 4), None, None, None, None, True, 0.0, 1e-5)
print(f"   (1, C, H, W) training: works, per-channel spatial stats; mean over H,W of output {y.mean((0, 2, 3)).abs().max().item():.1e}")
