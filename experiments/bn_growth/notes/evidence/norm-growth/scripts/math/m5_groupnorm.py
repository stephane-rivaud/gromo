"""M5: GroupNorm growth.

(1) append whole new groups (same group size): old groups untouched, exact for ANY new values.
(2) keep num_groups fixed and append at the end (gromo default when new_num_groups is None):
    group boundaries move, old channels change groups.
(3) add channels inside each group (interleaved): per-group LayerNorm, so M1/M3 for features,
    M4 ([C/G, H, W] joint statistics) for convs; one shared eps across groups.
"""

import torch
import torch.nn.functional as F

from common import header, maxerr

torch.manual_seed(0)
EPS = 1e-5


def gn(x, groups, g=None, b=None, eps=EPS):
    """torch GroupNorm."""
    return F.group_norm(x, groups, g, b, eps)


header("M5 (1) append whole groups: C=8, G=2 -> C=12, G=3 (group size 4)")
x = torch.randn(4, 8, 6, 6) * 2 + 1
g, b = torch.randn(8), torch.randn(8)
y_old = gn(x, 2, g, b)
for label, new in [("zeros", torch.zeros(4, 4, 6, 6)), ("random", torch.randn(4, 4, 6, 6) * 5)]:
    y = gn(torch.cat([x, new], 1), 3, torch.cat([g, torch.randn(4)]), torch.cat([b, torch.randn(4)]))
    print(f"  new channels = {label:6s}: old outputs err {maxerr(y[:, :8], y_old):.1e}")
xf = torch.randn(10, 6) + 2  # GroupNorm on features (N, C)
yf = gn(xf, 3, None, None)
print(f"  features (N,C)=(10,6), G=3 -> C=8, G=4: err {maxerr(gn(torch.cat([xf, torch.randn(10, 2)], 1), 4)[:, :6], yf):.1e}")
print(f"  G=C (InstanceNorm-like), C=5 -> 7, G=5 -> 7: err {maxerr(gn(torch.cat([x[:, :5], torch.randn(4, 2, 6, 6)], 1), 7)[:, :5], gn(x[:, :5], 5)):.1e}")

header("M5 (2) num_groups fixed, append at end (gromo grow() default): C=8, G=2 -> C=12, G=2")
y = gn(torch.cat([x, torch.zeros(4, 4, 6, 6)], 1), 2, torch.cat([g, torch.ones(4)]), torch.cat([b, torch.zeros(4)]))
per_channel = (y[:, :8] - y_old).abs().amax((0, 2, 3))
print(f"  per-old-channel max error: {per_channel.numpy().round(3)}  (channels 4,5 changed group)")
print("  G=1 (gromo default num_groups=1, growing_normalisation.py:59) -> LayerNorm over [C,H,W]: M1 with zeros, M4 with mean neurons")

header("M5 (3) inside groups, features (no spatial dims): mean neuron per group")
n_per, G, d = 4, 3, 5
x_prev = torch.randn(20, d)
Wt, bias = torch.randn(G * n_per, d), torch.randn(G * n_per)
pre = x_prev @ Wt.T + bias
g, b = torch.randn(G * n_per), torch.randn(G * n_per)


def grow_inside(pre, Wt, bias, g, b, ks, eps_scale):
    """Interleave k_g mean neurons in each group g (realised as mean rows); return outputs of old channels."""
    rows, biases, gains, shifts, old_idx, pos = [], [], [], [], [], 0
    for gi, k in enumerate(ks):
        sl = slice(gi * n_per, (gi + 1) * n_per)
        rho = n_per / (n_per + k)
        rows += [Wt[sl], Wt[sl].mean(0, keepdim=True).repeat(k, 1)]
        biases += [bias[sl], bias[sl].mean().repeat(k)]
        gains += [g[sl] * rho**0.5, torch.ones(k)]
        shifts += [b[sl], torch.zeros(k)]
        old_idx += list(range(pos, pos + n_per))
        pos += n_per + k
    W2, b2 = torch.cat(rows), torch.cat(biases)
    out = gn(x_prev @ W2.T + b2, G, torch.cat(gains), torch.cat(shifts), EPS * eps_scale)
    return out[:, old_idx]


y_old = gn(pre, G, g, b)
print(f"  equal k_g=2 in every group, eps*rho: err {maxerr(grow_inside(pre, Wt, bias, g, b, [2, 2, 2], n_per/(n_per+2)), y_old):.1e}")
print("  unequal k_g: torch GroupNorm needs equal group sizes, so groups of sizes 5,6,7 are not")
print("  representable by nn.GroupNorm at all; with a custom variable-size group norm and ONE shared eps:")


def var_group_norm(t, sizes, gg, bb, eps):
    """Group norm with variable group sizes (contiguous), a single shared eps."""
    outs, pos = [], 0
    for size in sizes:
        blk = t[:, pos:pos + size]
        mu = blk.mean(1, keepdim=True)
        var = blk.var(1, unbiased=False, keepdim=True)
        outs.append((blk - mu) / torch.sqrt(var + eps))
        pos += size
    return torch.cat(outs, 1) * gg + bb


def grow_unequal(scale, ks, eps0, eps_new):
    """Mean neurons inside groups with unequal k_g, gains sqrt(rho_g); return (old outputs, reference)."""
    pre_s = pre * scale
    ref = var_group_norm(pre_s, [n_per] * G, g, b, eps0)
    blocks, gains, shifts, old_idx, pos = [], [], [], [], 0
    for gi, k in enumerate(ks):
        sl = slice(gi * n_per, (gi + 1) * n_per)
        rho = n_per / (n_per + k)
        blocks += [pre_s[:, sl], pre_s[:, sl].mean(1, keepdim=True).repeat(1, k)]
        gains += [g[sl] * rho**0.5, torch.ones(k)]
        shifts += [b[sl], torch.zeros(k)]
        old_idx += list(range(pos, pos + n_per))
        pos += n_per + k
    out = var_group_norm(torch.cat(blocks, 1), [n_per + k for k in ks], torch.cat(gains), torch.cat(shifts), eps_new)
    return out[:, old_idx], ref


pre_ref = pre
for scale in (1.0, 1e-3):
    for eps_label, eps_new in [("eps*rho_0", EPS * 4 / 5), ("eps*rho_2", EPS * 4 / 7)]:
        o, r = grow_unequal(scale, [1, 2, 3], EPS, eps_new)
        print(f"    activations x{scale:g}, k_g=(1,2,3), {eps_label}: err {maxerr(o, r):.2e}")
    o, r = grow_unequal(scale, [1, 2, 3], 0.0, 0.0)
    print(f"    activations x{scale:g}, k_g=(1,2,3), eps=0: err {maxerr(o, r):.2e}")

header("M5 (3') inside groups, conv: per-group [C/G,H,W] statistics -> like M4")
conv = torch.nn.Conv2d(3, 8, 3, padding=1)
with torch.no_grad():
    pre = conv(torch.randn(16, 3, 10, 10))
G, n_per, k = 2, 4, 1
y_old = gn(pre, G)
blocks, old_idx, pos = [], [], 0
for gi in range(G):
    blk = pre[:, gi * n_per:(gi + 1) * n_per]
    blocks += [blk, blk.mean(1, keepdim=True).repeat(1, k, 1, 1)]
    old_idx += list(range(pos, pos + n_per))
    pos += n_per + k
rho = n_per / (n_per + k)
y = gn(torch.cat(blocks, 1), G, None, None, EPS * rho)[:, old_idx] * rho**0.5
print(f"  mean neuron per group + sqrt(rho): err {maxerr(y, y_old):.3f} (not exact: r != 0)")
blocks, old_idx, pos = [], [], 0
for gi in range(G):
    blk = pre[:, gi * n_per:(gi + 1) * n_per]
    blocks += [blk, blk]
    old_idx += list(range(pos, pos + n_per))
    pos += 2 * n_per
print(f"  duplicate every group (k_g = C/G): err {maxerr(gn(torch.cat(blocks, 1), G)[:, old_idx], y_old):.1e}")
