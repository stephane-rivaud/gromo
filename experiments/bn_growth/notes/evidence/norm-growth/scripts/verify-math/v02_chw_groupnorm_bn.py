"""Independent checks: LN over [C,H,W], copies, GroupNorm groups, BatchNorm, dead single-feature LN."""
import math
import sys
import torch
import torch.nn.functional as F
from vcommon import ln_last, rms_last, maxabs, rel_rms

torch.manual_seed(7)

print("== 1. LN over [C,H,W], per-position channel-mean neuron: mean kept, variance factor (C+k r)/(C+k)")
C, k, H, eps = 4, 1, 16, 1e-5
a = F.selu(torch.randn(16, 3, H, H))
conv = torch.nn.Conv2d(3, C, 3, padding=1)
with torch.no_grad():
    x = conv(a)
    m = x.mean(1, keepdim=True)  # per position channel mean
    xg = torch.cat([x, m.repeat(1, k, 1, 1)], 1)
    mu = x.mean((1, 2, 3)); mug = xg.mean((1, 2, 3))
    V = x.var((1, 2, 3), unbiased=False); Vg = xg.var((1, 2, 3), unbiased=False)
    r = m.var((1, 2, 3), unbiased=False) / V
    print(f"  |mean'-mean| {(mug-mu).abs().max().item():.1e}; |Vg/V - (C+kr)/(C+k)| {(Vg/V - (C + k*r)/(C + k)).abs().max().item():.1e}; r range [{r.min().item():.3f},{r.max().item():.3f}]")
    old = ln_last(x, 3, eps)
    rho = C / (C + k)
    new_sqrt = math.sqrt(rho) * ln_last(xg, 3, eps * rho)[:, :C]
    new_nog = ln_last(xg, 3, eps * rho)[:, :C]
    print(f"  mean neuron + sqrt(rho) buffer: max {maxabs(new_sqrt, old):.3f}, rel RMS {rel_rms(new_sqrt, old):.4f}; predicted rel ~ 1-(1+kr/C)^-1/2 mean {(1-(1+k*r/C)**-0.5).mean().item():.4f}")
    print(f"  no gain: max {maxabs(new_nog, old):.3f}, rel RMS {rel_rms(new_nog, old):.4f}")
    # predicted relative error for small r
    for rr in [0.009, 0.25]:
        print(f"  analytic rel err for r={rr}, C=4, k=1: {1-(1+k*rr/C)**-0.5:.4f}")
    # duplication k=C exact
    xd = torch.cat([x, x], 1)
    print(f"  duplicate all channels (k=C): {maxabs(ln_last(xd, 3, eps)[:, :C], old):.2e}")
    # orthogonal Q with Q1=1/... (Q 1 = 1)
    # build Q orthogonal with Q 1 = 1: Householder that maps e1 -> 1/sqrt(C), then any rotation of the complement
    u = torch.ones(C) / math.sqrt(C)
    R = torch.linalg.qr(torch.randn(C, C))[0]
    # make R map u to u: R' = H R0 where we build basis with first vector u
    B = torch.linalg.qr(torch.cat([u[:, None], torch.randn(C, C - 1)], 1))[0]
    if B[:, 0] @ u < 0:
        B[:, 0] = -B[:, 0]
    Rsub = torch.linalg.qr(torch.randn(C - 1, C - 1))[0]
    Mblk = torch.eye(C); Mblk[1:, 1:] = Rsub
    Q = B @ Mblk @ B.T
    print(f"  Q orthogonal: {maxabs(Q@Q.T, torch.eye(C)):.1e}, Q1-1: {(Q@torch.ones(C)-1).abs().max().item():.1e}")
    xq = torch.cat([x, torch.einsum('jc,nchw->njhw', Q, x)], 1)
    print(f"  orthogonal Q with Q1=1 (k=C): {maxabs(ln_last(xq, 3, eps)[:, :C], old):.2e}")
    # random A with A1=1, k=C-1
    A = torch.randn(C - 1, C); A = A - A.mean(1, keepdim=True) + 1.0 / C
    xa = torch.cat([x, torch.einsum('jc,nchw->njhw', A, x)], 1)
    print(f"  random A with A1=1, k=C-1 (no comp): {maxabs(ln_last(xa, 3, eps)[:, :C], old):.3f}")
    # per-position LN (channels only) is exact with mean neuron
    from vcommon import ln_channels_first
    oldp = ln_channels_first(x, eps)
    newp = math.sqrt(rho) * ln_channels_first(xg, eps * rho)[:, :C]
    print(f"  per-position LN, mean neuron + sqrt(rho): {maxabs(newp, oldp):.2e}")

print("== 2. GroupNorm")
N, C, H = 6, 8, 5
x = torch.randn(N, C, H, H) + 0.5
w = torch.randn(C); b = torch.randn(C)
old = F.group_norm(x, 2, w, b, 1e-5)
xn_rand = torch.cat([x, 3 * torch.randn(N, 4, H, H) + 2], 1)
new = F.group_norm(xn_rand, 3, torch.cat([w, torch.randn(4)]), torch.cat([b, torch.randn(4)]), 1e-5)[:, :C]
print(f"  whole new group (8->12, G 2->3), random new values: {maxabs(new, old):.2e}")
newz = F.group_norm(torch.cat([x, torch.zeros(N, 2, H, H)], 1), 2, torch.cat([w, torch.ones(2)]), torch.cat([b, torch.zeros(2)]), 1e-5)[:, :C]
per_ch = (newz - old).abs().amax((0, 2, 3))
print(f"  fixed G=2, 8->10 zero channels: per-old-channel max err {[round(v,3) for v in per_ch.tolist()]}")
# with gromo's GrowingGroupNorm
sys.path.insert(0, "/private/tmp/claude-1188235592/s/874500987710/scratchpad/norm-growth/code/gromo-118be45b/src")
import gromo
from gromo.modules.growing_normalisation import GrowingGroupNorm, GrowingLayerNorm, GrowingBatchNorm2d
print(f"  gromo from {gromo.__file__}")
gn = GrowingGroupNorm(2, C, dtype=torch.float64)
with torch.no_grad():
    gn.weight.copy_(w); gn.bias.copy_(b)
    o1 = gn(x)
    gn.grow(2)
    o2 = gn(torch.cat([x, torch.zeros(N, 2, H, H)], 1))[:, :C]
print(f"  gromo GrowingGroupNorm(2,8).grow(2): num_groups={gn.num_groups}, old-channel max err {maxabs(o1, o2):.3f}")
gn = GrowingGroupNorm(2, C, dtype=torch.float64)
with torch.no_grad():
    o1 = gn(x)
    gn.grow(4, new_num_groups=3)
    o2 = gn(xn_rand)[:, :C]
print(f"  gromo grow(4, new_num_groups=3) with random new values: {maxabs(o1, o2):.2e}")
gn = GrowingGroupNorm(2, C, dtype=torch.float64)
try:
    gn.grow(1)
    print("  grow(1) with G=2: no error")
except ValueError as e:
    print(f"  grow(1) with G=2 (9 channels): ValueError raised; num_channels still {gn.num_channels}")
gn = GrowingGroupNorm(1, C, dtype=torch.float64)
with torch.no_grad():
    o1 = gn(x); gn.grow(C, new_num_groups=2); o2 = gn(torch.cat([x, torch.randn(N, C, H, H)], 1))[:, :C]
print(f"  G=1 doubling as a new group (8->16, G=2): {maxabs(o1, o2):.2e}")
gn = GrowingGroupNorm(1, C, dtype=torch.float64)
with torch.no_grad():
    o1 = gn(x); gn.grow(2 * C, new_num_groups=3); o2 = gn(torch.cat([x, torch.randn(N, 2 * C, H, H)], 1))[:, :C]
print(f"  G=1 tripling as two new groups (8->24, G=3): {maxabs(o1, o2):.2e}")
# unequal k_g with single eps (custom variable group norm): groups sizes 4,4 -> 5,6
def var_group_norm(x, sizes, eps):
    outs = []; s = 0
    for sz in sizes:
        blk = x[:, s:s + sz]; s += sz
        mu = blk.mean((1, 2, 3), keepdim=True); v = blk.var((1, 2, 3), unbiased=False, keepdim=True)
        outs.append((blk - mu) / torch.sqrt(v + eps))
    return torch.cat(outs, 1)
# features version (H=W=1) so that the mean neuron is exact inside groups
xf = torch.randn(N, C, 1, 1) * 1e-3
g0 = xf[:, :4]; g1 = xf[:, 4:]
old = var_group_norm(xf, [4, 4], 1e-5)
k0, k1 = 1, 2
r0, r1 = 4 / 5, 4 / 6
xg = torch.cat([g0, g0.mean(1, keepdim=True).repeat(1, k0, 1, 1), g1, g1.mean(1, keepdim=True).repeat(1, k1, 1, 1)], 1)
y = var_group_norm(xg, [5, 6], 1e-5 * r0)  # one eps, scaled by group 0's rho
y_old = torch.cat([math.sqrt(r0) * y[:, :4], math.sqrt(r1) * y[:, 5:9]], 1)
print(f"  unequal k_g (1,2), one eps (rho_0), small activations: {maxabs(y_old, old):.3f}; equal k_g would be exact")

print("== 3. BatchNorm train mode: new channel s*v, amplitude erased; gain = s linear")
B = 64
v = torch.randn(B, 1) * 0.7 + 0.3
beta = 0.4
eps = 1e-5
def bn_train(z, eps):
    m = z.mean(0, keepdim=True); var = z.var(0, unbiased=False, keepdim=True)
    return (z - m) / torch.sqrt(var + eps)
sfree = (v - v.mean()) / v.std(unbiased=False)
sstar = math.sqrt(eps) / v.std(unbiased=False).item()
print(f"  s* = sqrt(eps)/std = {sstar:.2e}")
for s in [0.0, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0]:
    out = bn_train(s * v + s * beta, eps)
    print(f"    s={s:<7g} |BN(s v + s beta) - s-free| = {maxabs(out, sfree):.2e}")
s = 1e-7
lin = s * (v - v.mean()) / math.sqrt(eps)
print(f"  linear regime at s=1e-7: rel err {((bn_train(s*v, eps)-lin).abs().max()/lin.abs().max()).item():.1e}")
for s in [0.0, 0.3, 2.0]:
    out = s * bn_train(v, eps)
    ref = s * (v - v.mean()) / torch.sqrt(v.var(unbiased=False) + eps)
    print(f"  gain=s: s={s}: {maxabs(out, ref):.1e}")
bn = torch.nn.BatchNorm1d(3)
bn.train()
try:
    bn(torch.randn(1, 3))
    print("  BN1d train on (1,C): ok")
except ValueError as e:
    print(f"  BN1d train on (1,C): ValueError: {str(e)[:60]}")
bn2 = torch.nn.BatchNorm2d(3); bn2.train()
o = bn2(torch.randn(1, 3, 4, 4))
print(f"  BN2d train on (1,C,H,W): ok, output std {o.std().item():.3f}")
# BN with batch size 1 and (1,C,H,W): new channel scale-invariance still per spatial map
z = torch.randn(1, 1, 4, 4)
o1 = F.batch_norm(1e-1 * z, None, None, training=True, eps=1e-5); o2 = F.batch_norm(z, None, None, training=True, eps=1e-5)
print(f"  BN2d batch 1: s=0.1 vs s=1 output diff {maxabs(o1, o2):.1e} (s erased)")
# eval mode: grown with running mean 0, var 1 -> z/sqrt(1+eps)
gbn = GrowingBatchNorm2d(3, dtype=torch.float64)
gbn.eval()
gbn.grow(2)
zz = torch.randn(4, 5, 3, 3)
out = gbn(zz)[:, 3:]
print(f"  gromo GrowingBatchNorm2d eval after grow(2): new = z/sqrt(1+eps)? {maxabs(out, zz[:, 3:]/math.sqrt(1+1e-5)):.1e}; rel diff vs pass-through {(1-1/math.sqrt(1+1e-5)):.2e}")

print("== 4. LN over one new feature is dead; LN over new channels only erases s")
for s in [1e-5, 1e-3, 1e-2, 0.1, 1.0]:
    vv = torch.randn(10, 5)
    print(f"    k=5 s={s:<6g} |LN(s v) - LN(v)| = {maxabs(ln_last(s*vv,1,1e-5), ln_last(vv,1,1e-5)):.2e}")
alpha = torch.randn(1, 4, requires_grad=True)
inp = torch.randn(10, 4)
out = F.selu(ln_last(inp @ alpha.T, 1, 1e-5))
out.sum().backward()
print(f"  k=1 LN then SELU: max |out| {out.abs().max().item():.1e}, max |grad alpha| {alpha.grad.abs().max().item():.1e}")
gl = GrowingLayerNorm(0, elementwise_affine=False, dtype=torch.float64)
print(f"  gromo GrowingLayerNorm(0) on (3,0): output shape {tuple(gl(torch.zeros(3,0)).shape)}")
gl2 = GrowingLayerNorm([0, 4, 4], elementwise_affine=False, dtype=torch.float64)
print(f"  gromo GrowingLayerNorm([0,4,4]) on (3,0,4,4): output shape {tuple(gl2(torch.zeros(3,0,4,4)).shape)}")
# conv node of size [1,H,W] is not dead
zc = torch.randn(3, 1, 4, 4)
print(f"  LN over [1,H,W]: output std {ln_last(zc,3,1e-5).std().item():.3f} (not dead)")
