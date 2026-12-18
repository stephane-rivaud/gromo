"""M10: Weight Standardisation (WS) of the NEXT layer when its fan-in grows.

W_hat_i = gamma_i (W_i - mean(W_i)) / sqrt(var(W_i) + eps), statistics over the fan-in of row i.
Zero new columns: mean -> rho mean, var -> rho var + rho (1-rho) mean^2 (M1 on weights), and the new
columns standardise to -rho mean / sqrt(...) != 0: the new inputs leak in.
Weights are input independent, so a compensation exists: new columns = mean(W_i) (standardise to 0
exactly), gamma_i -> sqrt(rho) gamma_i, eps -> rho eps. Scaled WS (divide by sqrt(fan_in)) needs no
gamma change: sqrt(rho var) sqrt(N/rho) = sqrt(var) sqrt(N).
"""

import torch
import torch.nn.functional as F

from common import header, maxerr

torch.manual_seed(0)
EPS = 1e-4


def ws(weight, gamma, eps=EPS, scaled=False):
    """Standardise each output channel of a conv weight over its fan-in."""
    flat = weight.flatten(1)
    mean = flat.mean(1, keepdim=True)
    var = flat.var(1, unbiased=False, keepdim=True)
    std_w = (flat - mean) / torch.sqrt(var + eps)
    if scaled:
        std_w = std_w / flat.shape[1] ** 0.5
    return (gamma[:, None] * std_w).reshape(weight.shape)


cout, cin, k_new = 6, 4, 2
W = torch.randn(cout, cin, 3, 3) * 0.2 + 0.05
gamma = torch.rand(cout) + 0.5
x_old = torch.randn(3, cin, 8, 8)
x_new = torch.randn(3, k_new, 8, 8)  # activations of the new input channels (nonzero for generality)
x_ext = torch.cat([x_old, x_new], 1)
fan_old, fan_new = cin * 9, (cin + k_new) * 9
rho = fan_old / fan_new
for scaled in (False, True):
    header(f"M10  {'Scaled WS (1/sqrt(fan_in))' if scaled else 'WS'}: next conv gains k={k_new} input channels")
    out_old = F.conv2d(x_old, ws(W, gamma, scaled=scaled), padding=1)
    # (a) zero new columns (TINY / gromo zero init of the outgoing weights)
    Wz = torch.cat([W, torch.zeros(cout, k_new, 3, 3)], 1)
    Wz_hat = ws(Wz, gamma, scaled=scaled)
    print(f"  zero columns: old standardised weights change {maxerr(Wz_hat[:, :cin], ws(W, gamma, scaled=scaled)):.3f};"
          f" new standardised weights max |.| {Wz_hat[:, cin:].abs().max().item():.3f};"
          f" output change (new inputs zero) {maxerr(F.conv2d(torch.cat([x_old, 0 * x_new], 1), Wz_hat, padding=1), out_old):.3f}")
    # (b) mean-valued new columns + gamma*sqrt(rho) (plain WS) and eps*rho
    Wm = torch.cat([W, W.flatten(1).mean(1)[:, None, None, None].expand(cout, k_new, 3, 3)], 1)
    g2 = gamma if scaled else gamma * rho**0.5
    Wm_hat = ws(Wm, g2, eps=EPS * rho, scaled=scaled)
    print(f"  mean columns{' (gamma unchanged)' if scaled else ' + gamma*sqrt(rho)'}, eps*rho: new standardised weights max |.| {Wm_hat[:, cin:].abs().max().item():.1e};"
          f" output err with NONZERO new inputs {maxerr(F.conv2d(x_ext, Wm_hat, padding=1), out_old):.1e}")
    Wm_hat_e = ws(Wm, g2, eps=EPS, scaled=scaled)
    print(f"  same but eps unchanged: output err {maxerr(F.conv2d(x_ext, Wm_hat_e, padding=1), out_old):.1e}")

header("M10  first-order coupling: outgoing amplitude s on top of the mean columns (plain WS)")
omega = torch.randn(cout, k_new, 3, 3)
Wm = torch.cat([W, W.flatten(1).mean(1)[:, None, None, None].expand(cout, k_new, 3, 3)], 1)


def out_s(s):
    Ws = Wm.clone()
    Ws[:, cin:] += s * omega
    return F.conv2d(torch.cat([x_old, 0 * x_new], 1), ws(Ws, gamma * rho**0.5, eps=EPS * rho), padding=1)


h = 1e-6
d_out = (out_s(h) - out_s(-h)) / (2 * h)
flat = W.flatten(1)
sigma_old = torch.sqrt(flat.var(1, unbiased=False) + EPS)
sum_omega = omega.flatten(1).sum(1)
box = F.conv2d(x_old, torch.ones(1, cin, 3, 3), padding=1)  # sum of old inputs in each receptive field
pred = -(gamma * sum_omega / (fan_new * sigma_old))[None, :, None, None] * box
print(f"  d out / ds at 0 with new inputs = 0: max |.| = {d_out.abs().max().item():.3f}; vs -gamma_i sum(omega_i)/(N' sigma_i) * boxsum(x_old): err {maxerr(d_out, pred):.1e}")
omega0 = omega - omega.flatten(1).mean(1)[:, None, None, None]
omega_backup = omega.clone()
omega.copy_(omega0)
d_out0 = (out_s(h) - out_s(-h)) / (2 * h)
print(f"  same with omega centred per output channel (sum = 0): max |d out/ds| = {d_out0.abs().max().item():.1e}")
