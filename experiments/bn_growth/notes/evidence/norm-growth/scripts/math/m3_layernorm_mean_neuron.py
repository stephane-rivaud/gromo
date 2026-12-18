"""M3: LayerNorm over channels only, new channels = per-position mean of the old channels.

z_j = mu  =>  mu' = mu,  sigma'^2 = (n sigma^2 + 0)/(n+k) = rho sigma^2.
With g' = sqrt(rho) g and eps' = rho eps the old outputs are exact; the new channels output
g_new * 0 + b_new = b_new.
Realised by: new weight row = mean of old rows, new bias = mean of old biases (linear), mean of the
old kernels (conv, any padding since zero-padded conv is linear in the kernel), on every incoming
edge of a summed node.
"""

import torch
import torch.nn.functional as F

from common import header, ln_channels_first, ln_last, maxerr

torch.manual_seed(0)
selu = F.selu


def grow_ln_params(g, b, k, rho, g_new=None, b_new=None):
    """Return (g', b') with old gains times sqrt(rho) and new entries appended."""
    g_new = torch.ones(k) if g_new is None else g_new
    b_new = torch.zeros(k) if b_new is None else b_new
    return torch.cat([g * rho**0.5, g_new]), torch.cat([b, b_new])


header("M3  linear map, one edge (per-token LN over features)")
for n, k, eps in [(6, 1, 1e-5), (6, 4, 0.0), (32, 9, 0.1), (5, 12, 1e-5)]:
    d = 7
    x_prev = torch.randn(50, d)
    W, bias = torch.randn(n, d), torch.randn(n)
    pre = x_prev @ W.T + bias
    W_new = W.mean(0, keepdim=True).repeat(k, 1)
    b_new_lin = bias.mean().repeat(k)
    pre_ext = x_prev @ torch.cat([W, W_new]).T + torch.cat([bias, b_new_lin])
    rho = n / (n + k)
    g, b = torch.randn(n), torch.randn(n)
    b_new = torch.randn(k)
    g2, b2 = grow_ln_params(g, b, k, rho, torch.randn(k), b_new)
    out_old = ln_last(pre, g, b, eps)
    out_ext = ln_last(pre_ext, g2, b2, eps * rho)
    var_ratio = pre_ext.var(-1, unbiased=False) / pre.var(-1, unbiased=False)
    print(
        f"n={n:2d} k={k:2d} eps={eps:<5g}: mean err {maxerr(pre_ext.mean(-1), pre.mean(-1)):.1e},"
        f" var ratio - rho {maxerr(var_ratio, torch.full_like(var_ratio, rho)):.1e},"
        f" old outputs err {maxerr(out_ext[:, :n], out_old):.1e},"
        f" new outputs - b_new {maxerr(out_ext[:, n:], b_new.expand(50, k)):.1e}"
    )

header("M3  conv 3x3, padding=1 (zeros) and padding_mode='reflect', LN over channels per position")
for padding_mode in ("zeros", "reflect", "circular"):
    for stride in (1, 2):
        cin, c, k, eps = 3, 6, 2, 1e-5
        conv = torch.nn.Conv2d(cin, c, 3, padding=1, stride=stride, padding_mode=padding_mode)
        conv_ext = torch.nn.Conv2d(cin, c + k, 3, padding=1, stride=stride, padding_mode=padding_mode)
        with torch.no_grad():
            conv_ext.weight.copy_(torch.cat([conv.weight, conv.weight.mean(0, keepdim=True).repeat(k, 1, 1, 1)]))
            conv_ext.bias.copy_(torch.cat([conv.bias, conv.bias.mean().repeat(k)]))
        x_prev = torch.randn(4, cin, 9, 11)
        rho = c / (c + k)
        g, b = torch.randn(c), torch.randn(c)
        g2, b2 = grow_ln_params(g, b, k, rho)
        with torch.no_grad():
            out_old = ln_channels_first(conv(x_prev), g, b, eps)
            out_ext = ln_channels_first(conv_ext(x_prev), g2, b2, eps * rho)
        print(f"  padding_mode={padding_mode:8s} stride={stride}: old outputs err {maxerr(out_ext[:, :c], out_old):.1e}; new outputs max |.| {out_ext[:, c:].abs().max().item():.1e}")

header("M3  node = sum of two conv edges (only one with a bias) and of three linear edges")
cin1, cin2, c, k, eps = 3, 5, 4, 3, 1e-5
conv1 = torch.nn.Conv2d(cin1, c, 3, padding=1, bias=True)
conv2 = torch.nn.Conv2d(cin2, c, 3, padding=1, bias=False)
x1, x2 = torch.randn(2, cin1, 8, 8), torch.randn(2, cin2, 8, 8)
w1 = torch.cat([conv1.weight, conv1.weight.mean(0, keepdim=True).repeat(k, 1, 1, 1)]).detach()
bb1 = torch.cat([conv1.bias, conv1.bias.mean().repeat(k)]).detach()
w2 = torch.cat([conv2.weight, conv2.weight.mean(0, keepdim=True).repeat(k, 1, 1, 1)]).detach()
rho = c / (c + k)
g, b = torch.randn(c), torch.randn(c)
g2, b2 = grow_ln_params(g, b, k, rho)
with torch.no_grad():
    node_old = conv1(x1) + conv2(x2)
    node_ext = F.conv2d(x1, w1, bb1, padding=1) + F.conv2d(x2, w2, None, padding=1)
    out_old = selu(ln_channels_first(node_old, g, b, eps))
    out_ext = selu(ln_channels_first(node_ext, g2, b2, eps * rho))
print(f"  conv, 2 edges: old outputs (after SELU) err {maxerr(out_ext[:, :c], out_old):.1e}; new outputs after SELU max |.| {out_ext[:, c:].abs().max().item():.1e}")
# mean row on only one edge -> wrong
w2_bad = torch.cat([conv2.weight, torch.zeros(k, cin2, 3, 3)]).detach()
with torch.no_grad():
    out_bad = selu(ln_channels_first(F.conv2d(x1, w1, bb1, padding=1) + F.conv2d(x2, w2_bad, None, padding=1), g2, b2, eps * rho))
print(f"  conv, mean kernel on edge 1 only: old outputs err {maxerr(out_bad[:, :c], out_old):.3f}")
n, k = 5, 2
xs = [torch.randn(30, d) for d in (3, 4, 6)]
Ws = [torch.randn(n, d) for d in (3, 4, 6)]
bias = torch.randn(n)
pre = sum(x @ W.T for x, W in zip(xs, Ws)) + bias
pre_ext = sum(x @ torch.cat([W, W.mean(0, keepdim=True).repeat(k, 1)]).T for x, W in zip(xs, Ws)) + torch.cat([bias, bias.mean().repeat(k)])
rho = n / (n + k)
g, b = torch.randn(n), torch.randn(n)
g2, b2 = grow_ln_params(g, b, k, rho)
print(f"  linear, 3 edges: old outputs err {maxerr(ln_last(pre_ext, g2, b2, 1e-5 * rho)[:, :n], ln_last(pre, g, b, 1e-5)):.1e}")

header("M3  repeated growth (3 events, weights 'trained' between events), batch size 1")
d, n, eps = 6, 4, 1e-3
x_prev = torch.randn(1, d)
cur_W, cur_bias, cur_g, cur_b, cur_eps = torch.randn(n, d), torch.randn(n), torch.randn(n), torch.randn(n), eps
g0 = cur_g.clone()
for step, k in enumerate([1, 3, 2], start=1):
    cur_W = cur_W + 0.3 * torch.randn_like(cur_W)  # training between events
    cur_bias = cur_bias + 0.3 * torch.randn_like(cur_bias)
    m = cur_W.shape[0]
    y_before = ln_last(x_prev @ cur_W.T + cur_bias, cur_g, cur_b, cur_eps)
    rho = m / (m + k)
    cur_W = torch.cat([cur_W, cur_W.mean(0, keepdim=True).repeat(k, 1)])
    cur_bias = torch.cat([cur_bias, cur_bias.mean().repeat(k)])
    cur_g, cur_b = grow_ln_params(cur_g, cur_b, k, rho, torch.randn(k), torch.zeros(k))
    cur_eps = cur_eps * rho
    y = ln_last(x_prev @ cur_W.T + cur_bias, cur_g, cur_b, cur_eps)
    print(f"  event {step}: width {m}->{cur_W.shape[0]}, pre-event channels err {maxerr(y[:, :m], y_before):.1e}, first-gen gains g/g0 = {(cur_g[:n]/g0).mean().item():.6f} (sqrt(n0/n_t)={(n/cur_W.shape[0])**0.5:.6f}), eps_t*n_t/(eps0*n0)={cur_eps*cur_W.shape[0]/(eps*n):.12f}")

header("M3  affine=False (gromo DAG nodes): no gain to compensate")
n, k, d = 6, 2, 5
x_prev = torch.randn(40, d)
W, bias = torch.randn(n, d), torch.randn(n)
pre = x_prev @ W.T + bias
rho = n / (n + k)
mean_ext = torch.cat([pre, pre.mean(-1, keepdim=True).repeat(1, k)], -1)
print(f"  mean neuron, eps*rho, no gain: old outputs err {maxerr(ln_last(mean_ext, None, None, 1e-5*rho)[:, :n], ln_last(pre, None, None, 1e-5)):.3f} (pure factor 1/sqrt(rho)={1/rho**0.5:.4f})")
dup = torch.cat([pre, pre], -1)
print(f"  duplicate all channels (k=n): old outputs err {maxerr(ln_last(dup)[:, :n], ln_last(pre)):.1e}")
# orthogonal Q with Q 1 = 1, k = n: z = Q x
A = torch.randn(n, n)
ones = torch.ones(n, 1) / n**0.5
basis, _ = torch.linalg.qr(torch.cat([ones, torch.randn(n, n - 1)], 1))
R, _ = torch.linalg.qr(torch.randn(n - 1, n - 1))
Q = basis @ torch.block_diag(torch.eye(1), R) @ basis.T  # orthogonal, Q 1 = 1
print(f"  Q orthogonal with Q1=1: |Q1-1|={maxerr(Q @ torch.ones(n), torch.ones(n)):.1e}; old outputs err with z = Qx: {maxerr(ln_last(torch.cat([pre, pre @ Q.T], -1))[:, :n], ln_last(pre)):.1e}")
# k < n mixing with rows summing to 1 is not enough
A = torch.rand(k, n)
A = A / A.sum(1, keepdim=True)
print(f"  k<n, z = A x with A1=1 (random): old outputs err {maxerr(ln_last(torch.cat([pre, pre @ A.T], -1))[:, :n], ln_last(pre)):.3f}")
