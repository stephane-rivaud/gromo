"""M8: coupling of old outputs to the new channels' pre-norm values around each neutral point.

RMSNorm, neutral z = 0, g' = sqrt(rho) g, eps' = rho eps (exact closed form):
    y_i(z) = y_i(0) (1 + |z|^2 / (n (ms + eps)))^(-1/2)          -> zero first derivative
LayerNorm (channels only), neutral z = mu 1_k + delta, g' = sqrt(rho) g, eps' = rho eps, S = sum_j delta_j:
    y_i = sqrt(rho) g_i (x_i - mu - S/(n+k)) / sqrt(rho (sigma^2+eps) + (|delta|^2 - S^2/(n+k))/(n+k)) + b_i
    dy_i/d delta_j |0 = - g_i / ((n+k) sqrt(sigma^2 + eps))     (old g, old sigma; = -g'_i/((n+k) sigma'))
Gated statistics at lambda = 0: dy_old/dz = 0 identically.
"""

import torch
from torch.func import jacrev

from common import gated_norm, header, ln_chw, ln_last, maxerr, rms

torch.manual_seed(0)
EPS = 1e-3  # large enough that eps-handling errors would show

header("M8  RMSNorm at z = 0 (compensated)")
n, k = 7, 3
rho = n / (n + k)
x = torch.randn(n) + 0.3
g = torch.randn(n)
ms = x.pow(2).mean()


def rms_old_outputs(z):
    return rms(torch.cat([x, z]), 1, torch.cat([g * rho**0.5, torch.ones(k)]), EPS * rho)[:n]


y0 = rms(x, 1, g, EPS)
J = jacrev(rms_old_outputs)(torch.zeros(k))
print(f"  Jacobian d y_old / d z at 0: max |.| = {J.abs().max().item():.1e}")
for scale in (1e-3, 0.1, 2.0):
    z = torch.randn(k) * scale
    closed = y0 * (1 + z.pow(2).sum() / (n * (ms + EPS))) ** -0.5
    print(f"  |z|~{scale:<5g}: exact closed form err {maxerr(rms_old_outputs(z), closed):.1e}; change {maxerr(rms_old_outputs(z), y0):.2e}")
H = torch.func.hessian(lambda z: rms_old_outputs(z)[0])(torch.zeros(k))
print(f"  Hessian of y_0 at 0 vs -y_0/(n(ms+eps)) I: err {maxerr(H, -y0[0] / (n * (ms + EPS)) * torch.eye(k)):.1e}")

header("M8  LayerNorm (channels only) at the mean neuron z = mu 1 (compensated)")
x = torch.randn(n) * 2 + 1
g, b = torch.randn(n), torch.randn(n)
mu, var = x.mean(), x.var(unbiased=False)


def ln_old_outputs(delta):
    z = mu + delta
    return ln_last(torch.cat([x, z]), torch.cat([g * rho**0.5, torch.ones(k)]), torch.cat([b, torch.zeros(k)]), EPS * rho)[:n]


J = jacrev(ln_old_outputs)(torch.zeros(k))
pred = (-g / ((n + k) * torch.sqrt(var + EPS)))[:, None].expand(n, k)
print(f"  Jacobian vs -g_i/((n+k) sqrt(sigma^2+eps)) (every column equal): err {maxerr(J, pred):.1e}; max |J| = {J.abs().max().item():.3f}")
for label, delta in [("random delta", torch.randn(k) * 0.5), ("large delta", torch.randn(k) * 5)]:
    S = delta.sum()
    closed = rho**0.5 * g * (x - mu - S / (n + k)) / torch.sqrt(rho * (var + EPS) + (delta.pow(2).sum() - S**2 / (n + k)) / (n + k)) + b
    print(f"  {label}: exact closed form err {maxerr(ln_old_outputs(delta), closed):.1e}")
y0 = ln_old_outputs(torch.zeros(k))
direction = torch.tensor([1.0, -1.0, 0.0])
for t in (1e-2, 1e-3, 1e-4):
    change = maxerr(ln_old_outputs(t * direction), y0)
    print(f"  sum-zero direction (1,-1,0), step {t:g}: change {change:.2e} (ratio to t^2: {change / t**2:.3f})")
direction = torch.tensor([1.0, 0.0, 0.0])
for t in (1e-2, 1e-3):
    print(f"  direction (1,0,0), step {t:g}: change / t = {maxerr(ln_old_outputs(t * direction), y0) / t:.4f}"
          f" (pred max_i |g_i|/((n+k) sqrt(var+eps)) = {(g.abs().max() / ((n + k) * torch.sqrt(var + EPS))).item():.4f})")
xh = (x - mu) / torch.sqrt(var + EPS)
direction = torch.tensor([1.0, -1.0, 0.5, ])
direction = direction - direction.mean()
Hdir = torch.func.hessian(lambda t: ln_old_outputs(t * direction))(torch.zeros(()))
print(f"  second derivative along a sum-zero direction vs -g xhat |d|^2/(n(sigma^2+eps)): err {maxerr(Hdir, -g * xh * direction.pow(2).sum() / (n * (var + EPS))):.1e}")

header("M8  LayerNorm over [C,H,W] at the per-position mean neuron: variance term is first order")
C, H, W = 4, 6, 6
xc = torch.randn(1, C, H, W) + torch.linspace(-1, 1, W)
mpos = xc.mean(1, keepdim=True)
rho_c = C / (C + 1)


def chw_old(delta):
    return ln_chw(torch.cat([xc, mpos + delta.reshape(1, 1, H, W)], 1), None, None, EPS * rho_c)[:, :C] * rho_c**0.5


Jc = jacrev(chw_old)(torch.zeros(H * W)).reshape(C * H * W, H * W)
V = xc.var(unbiased=False)
mean_term = -torch.ones(C * H * W, H * W) / ((C + 1) * H * W) / torch.sqrt(V + EPS)  # mean-shift part only (not exact here)
print(f"  max |J| = {Jc.abs().max().item():.2e}; |J - mean-shift-only prediction| = {maxerr(Jc, mean_term):.2e} (nonzero: d var/d z(p) = 2 (m(p) - mu)/((C+1)HW))")

header("M8  gated statistics at lambda = 0: exact independence")
x2 = torch.randn(1, C, H, W)


def gated_old(z):
    ext = torch.cat([x2, z.reshape(1, 1, H, W)], 1)
    mask = torch.zeros_like(ext, dtype=torch.bool)
    mask[:, C:] = True
    return gated_norm(ext, mask, 0.0, (1, 2, 3), None, None, EPS)[:, :C]


Jg = jacrev(gated_old)(torch.randn(H * W))
print(f"  [C,H,W] joint, lambda=0, random z: max |d y_old / d z| = {Jg.abs().max().item():.1e}")
