"""Independent checks of section 1 and toolbox A (RMSNorm zeros, LayerNorm mean neuron)."""
import math
import torch
import torch.nn.functional as F
from vcommon import ln_last, rms_last, ln_channels_first, maxabs

torch.manual_seed(1234)
print("== 1. sum-form identity: g~ x / sqrt(sum x^2 + eps~) equals usual RMS with g sqrt(rho), eps rho")
for (n, k, eps) in [(12, 3, 1e-5), (12, 1, 0.5), (7, 20, 0.0)]:
    x = torch.randn(50, n) * 3 + 0.7
    g = torch.randn(n)
    old = rms_last(x, 1, eps, g)
    rho = n / (n + k)
    xg = torch.cat([x, torch.zeros(50, k)], 1)
    gg = torch.cat([g * math.sqrt(rho), torch.randn(k)])
    new = rms_last(xg, 1, eps * rho, gg)[:, :n]
    # sum form with fixed n0
    sumform = g * math.sqrt(n) * xg[:, :n] / torch.sqrt((xg ** 2).sum(1, keepdim=True) + n * eps)
    unc = rms_last(xg, 1, eps, torch.cat([g, torch.ones(k)]))[:, :n]
    print(f"  n={n} k={k} eps={eps}: compensated {maxabs(new, old):.2e}, sum-form {maxabs(sumform, old):.2e}, uncompensated {maxabs(unc, old):.3f}")

print("== 2. RMSNorm over joint shapes, torch F.rms_norm, compensated")
for (shape, k, eps) in [((4, 16, 16), 4, 1e-5), ((5, 7, 7), 2, 0.0), ((5, 7, 7), 1, 0.5), ((3, 5), 2, 1e-3)]:
    x = torch.randn(8, *shape) + 0.3
    N = math.prod(shape)
    newshape = (shape[0] + k, *shape[1:])
    Nn = math.prod(newshape)
    rho = N / Nn
    g = torch.randn(*shape)
    old = F.rms_norm(x, shape, g, eps)
    xg = torch.cat([x, torch.zeros(8, k, *shape[1:])], 1)
    gg = torch.cat([g * math.sqrt(rho), torch.randn(k, *shape[1:])], 0)
    new = F.rms_norm(xg, newshape, gg, eps * rho)[:, : shape[0]]
    unc = F.rms_norm(xg, newshape, torch.cat([g, torch.ones(k, *shape[1:])]), eps)[:, : shape[0]]
    print(f"  {shape} +{k} eps={eps}: compensated {maxabs(new, old):.2e}, uncompensated {maxabs(unc, old):.3f}, new outs max {F.rms_norm(xg, newshape, gg, eps*rho)[:, shape[0]:].abs().max().item():.1e}")

print("== 3. RMSNorm: eps not rescaled, small activations; eps=None semantics")
n, k = 10, 3
x = torch.randn(20, n) * 1e-3
rho = n / (n + k)
g = torch.ones(n)
old = rms_last(x, 1, 1e-5, g)
xg = torch.cat([x, torch.zeros(20, k)], 1)
gg = torch.cat([g * math.sqrt(rho), torch.ones(k)])
print(f"  gain fixed, eps unchanged: {maxabs(rms_last(xg,1,1e-5,gg)[:, :n], old):.3f}; eps*rho: {maxabs(rms_last(xg,1,1e-5*rho,gg)[:, :n], old):.2e}")
m = torch.nn.RMSNorm(n)
print(f"  torch.nn.RMSNorm default eps attribute: {m.eps}; float64 finfo eps {torch.finfo(torch.float64).eps}")
y_none = m(x)
y_feps = rms_last(x, 1, torch.finfo(torch.float64).eps)
print(f"  RMSNorm(eps=None) vs explicit finfo eps: {maxabs(y_none, y_feps):.2e}")

print("== 4. affine=False RMSNorm: uniform 1/sqrt(rho) error; passes ReLU, not SELU")
x = torch.randn(30, n)
old = rms_last(x, 1, 1e-5)
new = rms_last(torch.cat([x, torch.zeros(30, k)], 1), 1, 1e-5 * rho)[:, :n]
print(f"  ratio new/old - 1/sqrt(rho): {(new/old - 1/math.sqrt(rho)).abs().max().item():.2e}")
print(f"  relu(new)*sqrt(rho) vs relu(old): {maxabs(F.relu(new)*math.sqrt(rho), F.relu(old)):.2e}; selu: {maxabs(F.selu(new)*math.sqrt(rho), F.selu(old)):.3f}")

print("== 5. repeated RMS growth, gains perturbed between events")
n0 = 6
x = torch.randn(40, n0)
g = torch.randn(n0)
eps = 1e-3
W = torch.randn(n0, 5)
inp = torch.randn(40, 5)
pre = inp @ W.T
cur_g, cur_eps, cur_n = g.clone(), eps, n0
Wcur = W.clone()
for step, k in enumerate([2, 3, 1]):
    out_before = rms_last(inp @ Wcur.T, 1, cur_eps, cur_g)
    rho = cur_n / (cur_n + k)
    Wcur = torch.cat([Wcur, torch.zeros(k, 5)], 0)
    cur_g = torch.cat([cur_g * math.sqrt(rho), torch.randn(k)])
    cur_eps = cur_eps * rho
    cur_n += k
    out_after = rms_last(inp @ Wcur.T, 1, cur_eps, cur_g)[:, : cur_n - k]
    print(f"  event {step}: err {maxabs(out_after, out_before):.2e}, eps*n const ratio {cur_eps*cur_n/(eps*n0):.15f}")
    # train-like perturbation of everything
    Wcur = Wcur + 0.3 * torch.randn_like(Wcur)
    cur_g = cur_g + 0.1 * torch.randn_like(cur_g)

print("== 6. LayerNorm, zeros appended: counterexample with constant tokens")
n, k, eps = 4, 1, 1e-5
g = torch.tensor([1.0, -0.5, 2.0, 0.7])
b = torch.randn(n)
rho = n / (n + k)
for gscale in [1.0, math.sqrt(rho)]:
    for e2 in [eps, eps * rho, 1.0]:
        outs = []
        for c in [1.0, -1.0]:
            xg = torch.cat([c * torch.ones(1, n), torch.zeros(1, k)], 1)
            y = ln_last(xg, 1, e2, torch.cat([g * gscale, torch.ones(k)]), torch.cat([b, torch.zeros(k)]))[:, :n]
            outs.append(y)
        print(f"  gscale={gscale:.3f} eps'={e2:.1e}: out(+1)-out(-1) = {[round(v,4) for v in (outs[0]-outs[1]).flatten().tolist()]} (old network gives 0)")

print("== 7. LayerNorm per token, mean neuron (mean row + mean bias), sqrt(rho)/rho")
for (n, k, eps) in [(6, 1, 1e-5), (6, 4, 0.0), (32, 9, 0.1), (5, 12, 1e-5)]:
    din = 7
    W = torch.randn(n, din)
    bb = torch.randn(n)
    g = torch.randn(n); be = torch.randn(n)
    inp = torch.randn(64, din) * 2 + 1
    old = ln_last(inp @ W.T + bb, 1, eps, g, be)
    rho = n / (n + k)
    Wn = torch.cat([W, W.mean(0, keepdim=True).repeat(k, 1)], 0)
    bn = torch.cat([bb, bb.mean().repeat(k)])
    gn = torch.cat([g * math.sqrt(rho), torch.randn(k)])
    ben = torch.cat([be, torch.zeros(k)])
    y = ln_last(inp @ Wn.T + bn, 1, eps * rho, gn, ben)
    # no gain (affine=False) but eps rescaled
    y_nog = ln_last(inp @ Wn.T + bn, 1, eps * rho)
    old_nog = ln_last(inp @ W.T + bb, 1, eps)
    print(f"  n={n} k={k} eps={eps}: old err {maxabs(y[:, :n], old):.2e}; new outputs - b_new {y[:, n:].abs().max().item():.2e}; affine=False ratio-1/sqrt(rho) {(y_nog[:, :n]/old_nog - 1/math.sqrt(rho)).abs().max().item():.2e}")

print("== 8. eps not rescaled with LN mean neuron (small activations)")
n, k = 8, 2
W = torch.randn(n, 5) * 1e-3; inp = torch.randn(30, 5)
rho = n / (n + k)
old = ln_last(inp @ W.T, 1, 1e-5)
Wn = torch.cat([W, W.mean(0, keepdim=True).repeat(k, 1)])
print(f"  gain only: {maxabs(math.sqrt(rho)*ln_last(inp @ Wn.T, 1, 1e-5)[:, :n], old):.3f}; gain+eps: {maxabs(math.sqrt(rho)*ln_last(inp @ Wn.T, 1, 1e-5*rho)[:, :n], old):.2e}")

print("== 9. per-position LN on convs: k=3 kernels, padding modes, strides, two summed edges (one bias), SELU inputs")
for pm in ["zeros", "reflect", "circular", "replicate"]:
    for stride in [1, 2]:
        C, k, eps = 5, 2, 1e-4
        a1 = F.selu(torch.randn(3, 4, 9, 9)); a2 = F.selu(torch.randn(3, 6, 9, 9))
        e1 = torch.nn.Conv2d(4, C, 3, stride=stride, padding=1, padding_mode=pm, bias=True)
        e2 = torch.nn.Conv2d(6, C, 3, stride=stride, padding=1, padding_mode=pm, bias=False)
        g = torch.randn(C); be = torch.randn(C)
        with torch.no_grad():
            x = e1(a1) + e2(a2)
            old = ln_channels_first(x, eps, g, be)
            rho = C / (C + k)
            f1 = torch.nn.Conv2d(4, C + k, 3, stride=stride, padding=1, padding_mode=pm, bias=True)
            f2 = torch.nn.Conv2d(6, C + k, 3, stride=stride, padding=1, padding_mode=pm, bias=False)
            f1.weight.copy_(torch.cat([e1.weight, e1.weight.mean(0, keepdim=True).repeat(k, 1, 1, 1)]))
            f1.bias.copy_(torch.cat([e1.bias, e1.bias.mean().repeat(k)]))
            f2.weight.copy_(torch.cat([e2.weight, e2.weight.mean(0, keepdim=True).repeat(k, 1, 1, 1)]))
            xn = f1(a1) + f2(a2)
            y = ln_channels_first(xn, eps * rho, torch.cat([g * math.sqrt(rho), torch.randn(k)]), torch.cat([be, torch.zeros(k)]))
            # mean kernel on edge 1 only (edge 2 zero rows)
            f2.weight[C:].zero_()
            y1 = ln_channels_first(f1(a1) + f2(a2), eps * rho, torch.cat([g * math.sqrt(rho), torch.randn(k)]), torch.cat([be, torch.zeros(k)]))
        print(f"  pad={pm:9s} stride={stride}: old err {maxabs(y[:, :C], old):.2e}, new outs {y[:, C:].abs().max().item():.1e}, mean kernel on one edge only {maxabs(y1[:, :C], old):.3f}")

print("== 10. two LN growth events in a row, batch size 1, weights trained in between")
n, eps = 5, 1e-3
din = 4
W = torch.randn(n, din); bb = torch.randn(n); g = torch.randn(n); be = torch.randn(n)
inp = torch.randn(1, din)
for step, k in enumerate([2, 1, 3]):
    old = ln_last(inp @ W.T + bb, 1, eps, g, be)
    rho = n / (n + k)
    W = torch.cat([W, W.mean(0, keepdim=True).repeat(k, 1)]); bb = torch.cat([bb, bb.mean().repeat(k)])
    g = torch.cat([g * math.sqrt(rho), torch.randn(k)]); be = torch.cat([be, torch.zeros(k)])
    eps = eps * rho
    new = ln_last(inp @ W.T + bb, 1, eps, g, be)
    print(f"  event {step} (n={n}->{n+k}): old err {maxabs(new[:, :n], old):.2e}, new outs {new[:, n:].abs().max().item():.1e}")
    n += k
    W = W + 0.2 * torch.randn_like(W); bb = bb + 0.2 * torch.randn_like(bb); g = g + 0.1 * torch.randn_like(g)

print("== 11. pruning a nonzero channel from RMSNorm cannot be compensated by a constant")
n = 6
x = torch.randn(200, n)
old = rms_last(x, 1, 1e-5)[:, :n-1]
# best constant factor c and eps' for old channels after removing channel n-1, least squares
pr = rms_last(x[:, :n-1], 1, 1e-5)
c = (old * pr).sum() / (pr * pr).sum()
print(f"  best constant gain fit after prune: max err {maxabs(c*pr, old):.3f}")
