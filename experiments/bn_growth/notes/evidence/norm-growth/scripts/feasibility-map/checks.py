"""Numerical checks for the neutral-point / gated / whole-group / post-norm-amplitude ideas."""
import math
import torch
import torch.nn.functional as F
import gromo
from gromo.modules.growing_normalisation import GrowingGroupNorm, GrowingLayerNorm, GrowingBatchNorm2d

print("gromo file:", gromo.__file__)
torch.manual_seed(0)
dt = torch.float64
B, n, k, d_in = 64, 8, 3, 5
eps = 1e-5

def report(name, a, b):
    print(f"{name:70s} max|diff| = {(a-b).abs().max().item():.3e}")

# ---------- 1. RMSNorm neutral point: new channels at 0, gain*sqrt(n/(n+k)), eps*n/(n+k)
x_in = torch.randn(B, d_in, dtype=dt)
W = torch.randn(n, d_in, dtype=dt)
g = torch.rand(n, dtype=dt) + 0.5
y_old = F.rms_norm(x_in @ W.T, (n,), weight=g, eps=eps)
D = torch.randn(k, d_in, dtype=dt)  # direction of new rows
for s in [0.0, 1e-3, 1e-1]:
    pre = torch.cat([x_in @ W.T, s * (x_in @ D.T)], dim=1)
    r = n / (n + k)
    g_new = torch.cat([g * math.sqrt(r), torch.ones(k, dtype=dt)])
    y_new = F.rms_norm(pre, (n + k,), weight=g_new, eps=eps * r)
    report(f"RMSNorm compensated, old channels, s={s}", y_new[:, :n], y_old)
    if s == 0.0:
        report("RMSNorm compensated, new channels at s=0 (should be 0)", y_new[:, n:], torch.zeros(B, k, dtype=dt))
# without compensation
pre = torch.cat([x_in @ W.T, torch.zeros(B, k, dtype=dt)], dim=1)
report("RMSNorm NOT compensated, old channels, s=0", F.rms_norm(pre, (n + k,), weight=torch.cat([g, torch.ones(k, dtype=dt)]), eps=eps)[:, :n], y_old)
# second-order effect in s on old channels
errs = []
for s in [1e-1, 1e-2]:
    pre = torch.cat([x_in @ W.T, s * (x_in @ D.T)], dim=1)
    r = n / (n + k)
    y_new = F.rms_norm(pre, (n + k,), weight=torch.cat([g * math.sqrt(r), torch.ones(k, dtype=dt)]), eps=eps * r)
    errs.append((y_new[:, :n] - y_old).abs().max().item())
print(f"RMSNorm old-channel perturbation ratio s=0.1 vs 0.01: {errs[0]/errs[1]:.1f} (100 => O(s^2))")

# ---------- 2. Per-position LayerNorm (linear), new rows = mean of old rows + s*direction, scalar gain
bvec = torch.randn(n, dtype=dt)
pre_old = x_in @ W.T + bvec
y_old = F.layer_norm(pre_old, (n,), eps=eps)  # elementwise_affine=False as in the DAG
for s in [0.0, 1e-2]:
    W_new = W.mean(0, keepdim=True).repeat(k, 1) + s * D
    b_new = bvec.mean().repeat(k)
    pre = torch.cat([pre_old, x_in @ W_new.T + b_new], dim=1)
    r = n / (n + k)
    y = math.sqrt(r) * F.layer_norm(pre, (n + k,), eps=eps * r)  # scalar gain sqrt(n/(n+k))
    report(f"LayerNorm(linear) mean-row init + scalar gain, old channels, s={s}", y[:, :n], y_old)
    if s == 0.0:
        report("LayerNorm(linear) new channels at s=0 (should be 0)", y[:, n:], torch.zeros(B, k, dtype=dt))
# first-order mean shift without zero-sum directions
e = []
for s in [1e-2, 1e-3]:
    W_new = W.mean(0, keepdim=True).repeat(k, 1) + s * D
    pre = torch.cat([pre_old, x_in @ W_new.T + bvec.mean()], dim=1)
    r = n / (n + k)
    y = math.sqrt(r) * F.layer_norm(pre, (n + k,), eps=eps * r)
    e.append((y[:, :n] - y_old).abs().max().item())
print(f"LayerNorm(linear) old-channel perturbation ratio s=1e-2 vs 1e-3 (free directions): {e[0]/e[1]:.1f} (10 => O(s))")
e = []
for s in [1e-2, 1e-3]:
    Dk = torch.randn(k - 1, d_in, dtype=dt)
    Dz = torch.cat([Dk, -Dk.sum(0, keepdim=True)])  # directions sum to zero
    W_new = W.mean(0, keepdim=True).repeat(k, 1) + s * Dz
    pre = torch.cat([pre_old, x_in @ W_new.T + bvec.mean()], dim=1)
    r = n / (n + k)
    y = math.sqrt(r) * F.layer_norm(pre, (n + k,), eps=eps * r)
    e.append((y[:, :n] - y_old).abs().max().item())
print(f"LayerNorm(linear) old-channel perturbation ratio (zero-sum directions):         {e[0]/e[1]:.1f} (100 => O(s^2))")

# ---------- 3. Joint [C,H,W] LayerNorm with mean-filter init: not exact
C, H, Wd, Cin = 4, 8, 8, 3
xc = torch.randn(B, Cin, H, Wd, dtype=dt)
Kc = torch.randn(C, Cin, 3, 3, dtype=dt)
pre_old = F.conv2d(xc, Kc, padding=1)
y_old = F.layer_norm(pre_old, (C, H, Wd), eps=eps)
K_new = Kc.mean(0, keepdim=True).repeat(k, 1, 1, 1)
pre = torch.cat([pre_old, F.conv2d(xc, K_new, padding=1)], dim=1)
r = C / (C + k)
y = math.sqrt(r) * F.layer_norm(pre, (C + k, H, Wd), eps=eps * r)
report("LayerNorm over [C,H,W], mean-filter init + scalar gain, old channels, s=0", y[:, :C], y_old)
y_pp = F.layer_norm(pre_old.permute(0, 2, 3, 1), (C,), eps=eps)
y_pp_new = math.sqrt(r) * F.layer_norm(pre.permute(0, 2, 3, 1), (C + k,), eps=eps * r)
report("per-position (channel-only) LayerNorm, conv, mean-filter init, old channels, s=0", y_pp_new[..., :C], y_pp)
# joint [C,H,W] with old-channel-mean *constant* map would be exact; check the mean is preserved but the variance is not
mu_old = pre_old.mean(dim=(1, 2, 3)); mu_new = pre.mean(dim=(1, 2, 3))
report("  joint LN: per-sample mean preserved by mean-filter init", mu_new, mu_old)

# ---------- 4. GroupNorm: append channels with same num_groups vs whole groups
gn = GrowingGroupNorm(num_groups=2, num_channels=8, affine=True).double()
with torch.no_grad():
    gn.weight.uniform_(0.5, 1.5); gn.bias.normal_()
xg = torch.randn(B, 8, 4, 4, dtype=dt)
y_old = gn(xg)
gn_a = GrowingGroupNorm(num_groups=2, num_channels=8, affine=True).double(); gn_a.load_state_dict(gn.state_dict())
gn_a.grow(2)  # 10 channels, still 2 groups -> group size 5: channel 4 moves group
ext = 0.0 * torch.randn(B, 2, 4, 4, dtype=dt)
report("GroupNorm grow(2), G=2 kept (membership reshuffled), old ch, new ch = 0", gn_a(torch.cat([xg, ext], 1))[:, :8], y_old)
gn_b = GrowingGroupNorm(num_groups=2, num_channels=8, affine=True).double(); gn_b.load_state_dict(gn.state_dict())
gn_b.grow(4, new_num_groups=3)  # whole group of size 4 appended
ext = torch.randn(B, 4, 4, 4, dtype=dt) * 3.0
report("GroupNorm grow(4, new_num_groups=3) whole group, old ch, arbitrary new ch", gn_b(torch.cat([xg, ext], 1))[:, :8], y_old)
out_b = gn_b(torch.cat([xg, 1e-3 * ext], 1))[:, 8:]; out_b2 = gn_b(torch.cat([xg, 1.0 * ext], 1))[:, 8:]
report("  new group output at s=1e-3 vs s=1 (scale invariance of the new group)", out_b, out_b2)

# ---------- 5. Brand-new norm erases amplitude; k=1 LayerNorm is dead
z = torch.randn(B, k, dtype=dt)
for s in [1e-4, 1e-2, 1.0]:
    print(f"brand-new LN over k={k}: ||LN(s z)|| / ||LN(z)|| at s={s:g}: "
          f"{(F.layer_norm(s*z,(k,),eps=eps).norm()/F.layer_norm(z,(k,),eps=eps).norm()).item():.4f}")
print("LayerNorm over one feature, max |output|:", F.layer_norm(torch.randn(B, 1, dtype=dt), (1,), eps=eps).abs().max().item())
try:
    ln0 = GrowingLayerNorm(0, elementwise_affine=False)
    print("GrowingLayerNorm(0) on (B,0):", tuple(ln0(torch.randn(B, 0)).shape))
    ln0c = GrowingLayerNorm([0, 4, 4], elementwise_affine=False)
    print("GrowingLayerNorm([0,4,4]) on (B,0,4,4):", tuple(ln0c(torch.randn(B, 0, 4, 4)).shape))
except Exception as exc:
    print("GrowingLayerNorm(0) failed:", type(exc).__name__, exc)

# ---------- 6. Gated statistics: lambda weights new channels in the stats
def gated_ln(x, n_old, lam, eps):
    w = torch.cat([torch.ones(n_old, dtype=x.dtype), lam * torch.ones(x.shape[1] - n_old, dtype=x.dtype)])
    mu = (x * w).sum(1, keepdim=True) / w.sum()
    var = (((x - mu) ** 2) * w).sum(1, keepdim=True) / w.sum()
    return (x - mu) / torch.sqrt(var + eps)
pre_old = x_in @ W.T + bvec
y_old = F.layer_norm(pre_old, (n,), eps=eps)
for s in [0.0, 1.0]:
    pre = torch.cat([pre_old, x_in @ (W.mean(0, keepdim=True).repeat(k, 1) + s * D).T + bvec.mean()], 1)
    report(f"gated LN lambda=0, old channels, s={s}", gated_ln(pre, n, 0.0, eps)[:, :n], y_old)
    if s == 0.0:
        report("gated LN lambda=0, new channels at s=0 with mean-row init (should be 0)", gated_ln(pre, n, 0.0, eps)[:, n:], torch.zeros(B, k, dtype=dt))
report("gated LN lambda=1 equals plain LN over n+k", gated_ln(pre, n, 1.0, eps), F.layer_norm(pre, (n + k,), eps=eps))

# ---------- 7. BatchNorm in batch-stat mode: amplitude after the norm
bn = GrowingBatchNorm2d(4, track_running_stats=False).double()
xb = torch.randn(B, 4, 4, 4, dtype=dt); eb = torch.randn(B, 2, 4, 4, dtype=dt)
y_old = bn(xb)
bn.grow(2, new_weights=torch.zeros(2, dtype=dt))  # new gain = s = 0
y = bn(torch.cat([xb, eb], 1))
report("BatchNorm (batch stats) grow with new gain 0, old channels", y[:, :4], y_old)
report("BatchNorm (batch stats) grow with new gain 0, new channels (0)", y[:, 4:], torch.zeros_like(y[:, 4:]))
bn2 = GrowingBatchNorm2d(4, track_running_stats=False).double(); bn2.grow(2)
a = bn2(torch.cat([xb, 1e-3 * eb], 1))[:, 4:]; b = bn2(torch.cat([xb, eb], 1))[:, 4:]
report("BatchNorm (batch stats) new channels: s=1e-3 vs s=1 on the incoming side", a, b)
