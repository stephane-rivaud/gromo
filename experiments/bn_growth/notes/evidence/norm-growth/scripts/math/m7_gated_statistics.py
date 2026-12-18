"""M7: gated statistics. New elements enter the mean / variance with weight lambda in [0, 1].

lambda = 0: old statistics exactly (old outputs independent of new values, any shape).
lambda = 1: the standard norm on the grown tensor.
Rational in lambda with positive denominators: C^infinity on [0, 1].
"""

import torch
import torch.nn.functional as F

from common import gated_norm, header, maxerr

torch.manual_seed(0)
EPS = 1e-5


def check_case(label, x_old, x_new_vals, cat_dim, dims, kind, torch_ref_old, torch_ref_new, g_old=None, b_old=None, g_new=None, b_new=None, order=None):
    """Run the lambda=0 / lambda=1 / derivative checks for one normalised shape."""
    ext = torch.cat([x_old, x_new_vals], cat_dim)
    mask = torch.zeros_like(ext, dtype=torch.bool)
    idx = [slice(None)] * ext.dim()
    idx[cat_dim] = slice(x_old.shape[cat_dim], None)
    mask[tuple(idx)] = True
    g = b = None
    if g_old is not None:
        g = torch.cat([g_old, g_new], cat_dim - 1 if cat_dim > 0 else 0)
        b = torch.cat([b_old, b_new], cat_dim - 1 if cat_dim > 0 else 0)
    if order is not None:  # permute channels (interleaving for GroupNorm)
        ext, mask = ext[:, order], mask[:, order]
        if g is not None:
            g, b = g[order], b[order]
    old_sel = [slice(None)] * ext.dim()
    inv = None
    if order is not None:
        inv = torch.argsort(order)
    y0 = gated_norm(ext, mask, 0.0, dims, g, b, EPS, kind)
    y1 = gated_norm(ext, mask, 1.0, dims, g, b, EPS, kind)
    if inv is not None:
        y0, y1 = y0[:, inv], y1[:, inv]
    old_idx = [slice(None)] * ext.dim()
    old_idx[cat_dim] = slice(0, x_old.shape[cat_dim])
    err0 = maxerr(y0[tuple(old_idx)], torch_ref_old)
    err1 = maxerr(y1, torch_ref_new)
    # derivative in lambda: autograd vs central differences
    derivs = []
    for lam0 in (0.0, 0.3, 1.0):
        lam = torch.tensor(lam0, requires_grad=True)
        out = gated_norm(ext, mask, lam, dims, g, b, EPS, kind)
        proj = torch.randn_like(out)
        (grad,) = torch.autograd.grad((out * proj).sum(), lam)
        h = 1e-6
        f = lambda t: (gated_norm(ext, mask, t, dims, g, b, EPS, kind) * proj).sum()
        fd = (f(lam0 + h) - f(lam0 - h)) / (2 * h)  # lambda slightly outside [0,1] is still well defined
        derivs.append(abs(grad.item() - fd.item()) / max(abs(fd.item()), 1e-12))
    # independence of old outputs from new values at lambda = 0
    ext2 = ext.clone()
    ext2[mask] = torch.randn(int(mask.sum())) * 100
    y0b = gated_norm(ext2, mask, 0.0, dims, g, b, EPS, kind)
    if inv is not None:
        y0b = y0b[:, inv]
    print(
        f"  {label:34s} lam=0 vs old norm {err0:.1e} | lam=1 vs torch norm {err1:.1e} |"
        f" d/dlam rel err (0, .3, 1): {derivs[0]:.1e} {derivs[1]:.1e} {derivs[2]:.1e} | old outputs vs new values x100 at lam=0: {maxerr(y0b[tuple(old_idx)], torch_ref_old):.1e}"
    )


header("M7  gated statistics: endpoints, smoothness, independence")
# LayerNorm per token
n, k = 6, 3
x, z = torch.randn(10, n) + 1.5, torch.randn(10, k)
g, b, gn_, bn_ = torch.randn(n), torch.randn(n), torch.randn(k), torch.randn(k)
check_case("LN [n] per token", x, z, 1, (1,), "ln",
           F.layer_norm(x, (n,), g, b, EPS), F.layer_norm(torch.cat([x, z], 1), (n + k,), torch.cat([g, gn_]), torch.cat([b, bn_]), EPS),
           g, b, gn_, bn_)
# LayerNorm joint [C,H,W]
C, k, H, W = 4, 1, 8, 8
x, z = torch.randn(3, C, H, W) + 0.5, torch.randn(3, k, H, W)
check_case("LN [C,H,W] joint", x, z, 1, (1, 2, 3), "ln",
           F.layer_norm(x, (C, H, W), None, None, EPS), F.layer_norm(torch.cat([x, z], 1), (C + k, H, W), None, None, EPS))
# RMSNorm joint [C,H,W]
check_case("RMS [C,H,W] joint", x, z, 1, (1, 2, 3), "rms",
           F.rms_norm(x, (C, H, W), None, EPS), F.rms_norm(torch.cat([x, z], 1), (C + k, H, W), None, EPS))
# GroupNorm: G=2 groups of 4 old channels, 2 new channels per group (interleaved), stats per group


def gated_gn(t, mask, lam, groups, eps=EPS):
    """Gated GroupNorm: reshape to (N, G, C/G, H, W) and gate within each group."""
    N, Ct = t.shape[:2]
    tt = t.reshape(N, groups, Ct // groups, *t.shape[2:])
    mm = mask.reshape(N, groups, Ct // groups, *t.shape[2:])
    return gated_norm(tt, mm, lam, tuple(range(2, tt.dim())), None, None, eps, "ln").reshape(t.shape)


Cg, kg, G = 4, 2, 2
x, z = torch.randn(3, Cg * G, H, W) + 1.0, torch.randn(3, kg * G, H, W)
order = torch.tensor([0, 1, 2, 3, 8, 9, 4, 5, 6, 7, 10, 11])  # [old g0, new g0, old g1, new g1]
ext = torch.cat([x, z], 1)
mask = torch.zeros_like(ext, dtype=torch.bool)
mask[:, Cg * G:] = True
ext_o, mask_o = ext[:, order], mask[:, order]
inv = torch.argsort(order)
y0 = gated_gn(ext_o, mask_o, 0.0, G)[:, inv]
y1 = gated_gn(ext_o, mask_o, 1.0, G)
lam = torch.tensor(0.0, requires_grad=True)
proj = torch.randn_like(ext_o)
(grad,) = torch.autograd.grad((gated_gn(ext_o, mask_o, lam, G) * proj).sum(), lam)
fd = ((gated_gn(ext_o, mask_o, 1e-6, G) * proj).sum() - (gated_gn(ext_o, mask_o, -1e-6, G) * proj).sum()) / 2e-6
print(f"  {'GN G=2, 2 new channels per group':34s} lam=0 vs old GN {maxerr(y0[:, :Cg*G], F.group_norm(x, G, None, None, EPS)):.1e} | lam=1 vs torch GN {maxerr(y1, F.group_norm(ext_o, G, None, None, EPS)):.1e} | d/dlam at 0 rel err {abs(grad.item()-fd.item())/abs(fd.item()):.1e}")

header("M7  new channels at lambda = 0: normalised with the OLD statistics")
n, k = 6, 2
x = torch.randn(10, n) + 2.0
mu, var = x.mean(1, keepdim=True), x.var(1, unbiased=False, keepdim=True)
gn_, bn_ = torch.randn(k), torch.randn(k)
for label, zz in [("z = 0 (zero incoming)", torch.zeros(10, k)), ("z = random", torch.randn(10, k))]:
    ext = torch.cat([x, zz], 1)
    mask = torch.zeros_like(ext, dtype=torch.bool)
    mask[:, n:] = True
    y = gated_norm(ext, mask, 0.0, (1,), torch.cat([torch.ones(n), gn_]), torch.cat([torch.zeros(n), bn_]), EPS)
    pred = gn_ * (zz - mu) / torch.sqrt(var + EPS) + bn_
    print(f"  {label:22s}: |new - g_new (z - mu_old)/sqrt(var_old+eps) - b_new| = {maxerr(y[:, n:], pred):.1e}; max |new output| = {y[:, n:].abs().max().item():.3f}")
zz = torch.zeros(10, k)
ext = torch.cat([x, zz], 1)
mask = torch.zeros_like(ext, dtype=torch.bool)
mask[:, n:] = True
y = gated_norm(ext, mask, 0.0, (1,), torch.cat([torch.ones(n), gn_]), torch.cat([torch.zeros(n), torch.zeros(k)]), EPS, gate_new_centering=True)
print(f"  gated centring (new channels centred by lam*mu), z=0, b_new=0: max |new output| = {y[:, n:].abs().max().item():.1e}")
zz = torch.randn(10, k)
ext = torch.cat([x, zz], 1)
y = gated_norm(ext, mask, 0.0, (1,), torch.cat([torch.ones(n), gn_]), None, EPS, gate_new_centering=True)
print(f"  gated centring, z random: |new - g_new z/sqrt(var_old+eps)| = {maxerr(y[:, n:], gn_ * zz / torch.sqrt(var + EPS)):.1e} (linear in z)")
y1c = gated_norm(ext, mask, 1.0, (1,), None, None, EPS, gate_new_centering=True)
print(f"  gated centring at lam=1 vs torch LN: {maxerr(y1c, F.layer_norm(ext, (n + k,), None, None, EPS)):.1e}")

header("M7  derivative of old outputs in lambda at 0 (closed form)")
n, k = 6, 2
x, zz = torch.randn(10, n) + 1.0, torch.randn(10, k) * 2
ext = torch.cat([x, zz], 1)
mask = torch.zeros_like(ext, dtype=torch.bool)
mask[:, n:] = True
lam = torch.tensor(0.0, requires_grad=True)
out = gated_norm(ext, mask, lam, (1,), None, None, EPS)
jac = torch.stack([torch.autograd.grad(out[:, i].sum(), lam, retain_graph=True)[0] for i in range(n)])
mu, var = x.mean(1), x.var(1, unbiased=False)
dmu = (zz.sum(1) - k * mu) / n
dvar = ((zz - mu[:, None]) ** 2).sum(1) / n - k * var / n
xh = (x - mu[:, None]) / torch.sqrt(var + EPS)[:, None]
pred = -dmu[:, None] / torch.sqrt(var + EPS)[:, None] - 0.5 * xh * dvar[:, None] / (var + EPS)[:, None]
print(f"  d mu/d lam = (sum_new z - k mu)/n, d var/d lam = (sum_new (z-mu)^2 - k var)/n: |autograd - closed form| (summed over batch) = {maxerr(jac, pred.sum(0)):.1e}")
