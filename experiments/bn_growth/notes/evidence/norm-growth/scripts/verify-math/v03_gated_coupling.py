"""Independent checks of gated statistics (B) and coupling orders (A selection claims)."""
import math
import torch
import torch.nn.functional as F
from vcommon import ln_last, rms_last, maxabs

torch.manual_seed(11)


def gated_norm(x, newmask, lam, eps, kind="ln", centring="standard", dims=(1, 2, 3)):
    """Gated statistics: new elements weighted by lam. newmask broadcastable to x (1 for new)."""
    w = (1 - newmask) + lam * newmask
    w = w.expand_as(x)
    ws = w.sum(dim=dims, keepdim=True)
    if kind == "rms":
        ms = (w * x ** 2).sum(dim=dims, keepdim=True) / ws
        return x / torch.sqrt(ms + eps)
    mu = (w * x).sum(dim=dims, keepdim=True) / ws
    var = (w * (x - mu) ** 2).sum(dim=dims, keepdim=True) / ws
    if centring == "standard":
        cen = x - mu
    else:  # gated centring: new channels centred by lam*mu
        cen = x - mu * ((1 - newmask) + lam * newmask)
    return cen / torch.sqrt(var + eps)


print("== 1. gated statistics at lambda = 0 / 1, LN [C,H,W], RMS [C,H,W], GN G=2 with interleaved new channels")
N, C, k, H, eps = 5, 4, 3, 6, 1e-3
x = torch.randn(N, C, H, H) + 0.4
z = 100 * torch.randn(N, k, H, H) + 5
xg = torch.cat([x, z], 1)
mask = torch.cat([torch.zeros(C), torch.ones(k)]).view(1, -1, 1, 1)
old_ln = ln_last(x, 3, eps)
print(f"  LN[CHW] lam=0 old vs old norm (new values x100): {maxabs(gated_norm(xg, mask, 0.0, eps)[:, :C], old_ln):.2e}")
print(f"  LN[CHW] lam=1 vs torch LN on grown: {maxabs(gated_norm(xg, mask, 1.0, eps), F.layer_norm(xg, (C+k, H, H), eps=eps)):.2e}")
print(f"  RMS[CHW] lam=0: {maxabs(gated_norm(xg, mask, 0.0, eps, 'rms')[:, :C], rms_last(x,3,eps)):.2e}; lam=1: {maxabs(gated_norm(xg, mask, 1.0, eps, 'rms'), F.rms_norm(xg,(C+k,H,H),eps=eps)):.2e}")
# GN with 2 groups, old 3+3 channels, add 2 new to each group interleaved: layout [o o o n n | o o o n n]
xo = torch.randn(N, 6, H, H) + 0.2
zn = torch.randn(N, 4, H, H) * 50
lay = torch.cat([xo[:, :3], zn[:, :2], xo[:, 3:], zn[:, 2:]], 1)
gmask = torch.tensor([0, 0, 0, 1, 1, 0, 0, 0, 1, 1.0]).view(1, -1, 1, 1)
outs0 = []; outs1 = []
for gidx in range(2):
    sl = slice(5 * gidx, 5 * gidx + 5)
    outs0.append(gated_norm(lay[:, sl], gmask[:, sl], 0.0, eps))
    outs1.append(gated_norm(lay[:, sl], gmask[:, sl], 1.0, eps))
o0 = torch.cat(outs0, 1); o1 = torch.cat(outs1, 1)
oldgn = F.group_norm(xo, 2, eps=eps)
print(f"  GN lam=0 old: {maxabs(torch.cat([o0[:, :3], o0[:, 5:8]],1), oldgn):.2e}; lam=1 vs torch GN: {maxabs(o1, F.group_norm(lay, 2, eps=eps)):.2e}")

print("== 2. first order in lambda: d(old outputs)/dlambda at 0 is nonzero; closed form for dmu/dlam")
lam = torch.tensor(0.0, requires_grad=True)
xs = torch.randn(1, 3, 2, 2); zs = torch.randn(1, 2, 2, 2) + 1.0
xgs = torch.cat([xs, zs], 1)
msk = torch.cat([torch.zeros(3), torch.ones(2)]).view(1, -1, 1, 1)
f = lambda l: gated_norm(xgs, msk, l, eps)[:, :3]
J = torch.autograd.functional.jacobian(f, torch.tensor(0.0))
h = 1e-6
fd = (f(torch.tensor(h)) - f(torch.tensor(-h))) / (2 * h)
print(f"  |d old/dlambda| max {J.abs().max().item():.3f}; autograd vs central diff {maxabs(J, fd):.1e}")
Nold = 3 * 4; Nnew = 2 * 4
mu = xs.mean(); dmu = (zs.sum() - Nnew * mu) / Nold
w = lambda l: (xs.sum() + l * zs.sum()) / (Nold + l * Nnew)
print(f"  closed-form dmu/dlam {dmu.item():.6f} vs fd {((w(h)-w(-h))/(2*h)).item():.6f}")

print("== 3. new-channel outputs at zero amplitude: standard centring -mu/sigma, gated centring 0")
zero_new = torch.cat([x, torch.zeros(N, k, H, H)], 1)
std_out = gated_norm(zero_new, mask, 0.0, eps)[:, C:]
gc_out = gated_norm(zero_new, mask, 0.0, eps, centring="gated")[:, C:]
pred = -x.mean((1, 2, 3), keepdim=True) / torch.sqrt(x.var((1, 2, 3), unbiased=False, keepdim=True) + eps)
print(f"  standard: max |new out| {std_out.abs().max().item():.3f}, vs -mu/sigma {maxabs(std_out, pred.expand_as(std_out)):.1e}; gated centring: {gc_out.abs().max().item():.1e}")
zr = torch.randn(N, k, H, H)
gc = gated_norm(torch.cat([x, zr], 1), mask, 0.0, eps, centring="gated")[:, C:]
print(f"  gated centring with random z vs z/sigma_old: {maxabs(gc, zr / torch.sqrt(x.var((1,2,3),unbiased=False,keepdim=True)+eps)):.1e}")
print(f"  gated centring at lam=1 vs torch LN: {maxabs(gated_norm(xg, mask, 1.0, eps, centring='gated'), F.layer_norm(xg,(C+k,H,H),eps=eps)):.1e}")

print("== 4. coupling order on old outputs vs amplitude s (ratio of change per decade of s)")
n, k, eps = 7, 3, 1e-3
h0 = torch.randn(40, n) * 1.5 + 0.8
din = 5
inp = torch.randn(40, din)
alpha = torch.randn(k, din); beta = torch.randn(k)
v = inp @ alpha.T + beta
rho = n / (n + k)
g = torch.randn(n)
def old_rms(s):
    return rms_last(torch.cat([h0, s * v], 1), 1, eps * rho, torch.cat([g * math.sqrt(rho), torch.ones(k)]))[:, :n]
def old_ln(s, vv):
    base = h0.mean(1, keepdim=True).repeat(1, k)
    return ln_last(torch.cat([h0, base + s * vv], 1), 1, eps * rho, torch.cat([g * math.sqrt(rho), torch.ones(k)]))[:, :n]
ref_rms = rms_last(h0, 1, eps, g); ref_ln = ln_last(h0, 1, eps, g)
vc = v - v.mean(1, keepdim=True)  # sum-zero over new neurons (alpha, beta centred over j)
assert (vc.sum(1)).abs().max() < 1e-12
for name, fn, ref in [("RMS zero base", old_rms, ref_rms), ("LN mean base, free v", lambda s: old_ln(s, v), ref_ln), ("LN mean base, sum-zero v", lambda s: old_ln(s, vc), ref_ln)]:
    d = [maxabs(fn(s), ref) for s in [1e-2, 1e-3, 1e-4]]
    print(f"  {name:26s}: change {d[0]:.2e}, {d[1]:.2e}, {d[2]:.2e}; ratio/decade {d[0]/d[1]:.1f}, {d[1]/d[2]:.1f}")
# closed-form first derivative for LN: -g_i S/((n+k) sqrt(sigma^2+eps))
S = v.sum(1, keepdim=True)
sig2 = h0.var(1, unbiased=False, keepdim=True)
pred = -g * S / ((n + k) * torch.sqrt(sig2 + eps))
t = 1e-6
fd = (old_ln(t, v) - old_ln(-t, v)) / (2 * t)
print(f"  LN first derivative vs closed form: {maxabs(fd, pred):.1e} (max |J| {pred.abs().max().item():.3f})")
print("  sum-zero for k=1 forces v = 0: v - mean_j(v) over a single neuron is identically 0 ->", (v[:, :1] - v[:, :1].mean(1, keepdim=True)).abs().max().item())
