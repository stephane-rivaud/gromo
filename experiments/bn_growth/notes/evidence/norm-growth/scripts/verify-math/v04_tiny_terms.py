"""Independent re-derivation of the loss expansion L(s) for each construction (float64).

Toy: x -> h = W x + b (n) -> norm -> act -> U a + c (o), MSE (mean over batch, 0.5 sum over outputs).
New neurons: incoming v = alpha x + beta (k), outgoing omega (o x k), both scaled by s (gromo convention),
unless stated otherwise.
"""
import math
import torch
import torch.nn.functional as F
from vcommon import ln_last, rms_last

torch.manual_seed(5)
B, din, n, o, k, eps = 256, 5, 6, 3, 2, 1e-3
X = torch.randn(B, din)
W = torch.randn(n, din); b = torch.randn(n) + 0.5
U = torch.randn(o, n); c = torch.randn(o)
T = torch.randn(B, o)
alpha = torch.randn(k, din); beta = torch.randn(k)
omega = torch.randn(o, k)
g = torch.randn(n) * 0.5 + 1.0; bn_b = torch.randn(n) * 0.1
gnew = torch.rand(k) + 0.5
H = X @ W.T + b
V = X @ alpha.T + beta
rho = n / (n + k)


def loss(out):
    return 0.5 * ((out - T) ** 2).sum(1).mean()


def old_net(norm, act):
    y = norm(H)
    return y, U @ act(y).T


def fit_derivs(Lfun, h=1e-4):
    """One-sided polynomial fit for L1, L2 at s=0+ (using s>0 only)."""
    ss = torch.tensor([h * i for i in range(1, 8)])
    Ls = torch.tensor([Lfun(s.item()) for s in ss])
    L0 = Lfun(0.0)
    A = torch.stack([ss, ss ** 2, ss ** 3, ss ** 4], 1)
    coef = torch.linalg.lstsq(A, (Ls - L0)[:, None]).solution.flatten()
    return L0, coef[0].item(), 2 * coef[1].item()


for act_name, act, dact_pos, dact_neg in [("tanh", torch.tanh, 1.0, 1.0), ("selu", F.selu, 1.0507009873554805, 1.0507009873554805 * 1.6732632423543772)]:
    print(f"==== activation {act_name}")
    leaky = lambda u: torch.where(u > 0, dact_pos * u, dact_neg * u)

    # ---------- RMS, zero base, compensated
    norm_old = lambda h: rms_last(h, 1, eps, g)
    y0 = norm_old(H)
    out0 = y0 @ U.T + c if False else act(y0) @ U.T + c
    Lold = loss(out0)
    Gout = (out0 - T) / B  # dL/dout per sample
    Gy = (Gout @ U) * torch.autograd.functional.jvp(act, y0, torch.ones_like(y0))[1]

    def L_rms(s):
        hg = torch.cat([H, s * V], 1)
        yg = rms_last(hg, 1, eps * rho, torch.cat([g * math.sqrt(rho), gnew]))
        out = act(yg[:, :n]) @ U.T + c + s * act(yg[:, n:]) @ omega.T
        return loss(out).item()
    L0, L1, L2 = fit_derivs(L_rms)
    ms = (H ** 2).mean(1, keepdim=True)
    ynew_p = gnew * V / torch.sqrt(rho * (ms + eps))
    Bt = (Gout * (leaky(ynew_p) @ omega.T)).sum()
    Q = -((Gy * y0).sum(1, keepdim=True) * (V ** 2).sum(1, keepdim=True) / (n * (ms + eps))).sum()
    print(f"  RMS zero+comp: L0-Lold {L0-Lold.item():.1e}, L1 {L1:.1e}, L2 {L2:.5f} vs 2B~+Q {2*Bt.item()+Q.item():.5f} (2B~ {2*Bt.item():.5f}, Q {Q.item():.5f})")

    # ---------- LN joint, zero base, no compensation (option (a) as prototyped)
    norm_ln = lambda h: ln_last(h, 1, eps, g, bn_b)
    yl = norm_ln(H); outl = act(yl) @ U.T + c; Lold_ln = loss(outl)
    Gout_l = (outl - T) / B
    Gy_l = (Gout_l @ U) * torch.autograd.functional.jvp(act, yl, torch.ones_like(yl))[1]
    def L_ln_zero(s):
        hg = torch.cat([H, s * V], 1)
        yg = ln_last(hg, 1, eps, torch.cat([g, torch.ones(k)]), torch.cat([bn_b, torch.zeros(k)]))
        return loss(act(yg[:, :n]) @ U.T + c + s * act(yg[:, n:]) @ omega.T).item()
    print(f"  LN zero joint (a): L(0)-Lold {L_ln_zero(0.0)-Lold_ln.item():+.4f}")

    # ---------- LN mean base + comp, free v
    def L_ln_mean(s, VV):
        base = H.mean(1, keepdim=True).repeat(1, k)
        hg = torch.cat([H, base + s * VV], 1)
        yg = ln_last(hg, 1, eps * rho, torch.cat([g * math.sqrt(rho), gnew]), torch.cat([bn_b, torch.zeros(k)]))
        return loss(act(yg[:, :n]) @ U.T + c + s * act(yg[:, n:]) @ omega.T).item()
    L0, L1, L2 = fit_derivs(lambda s: L_ln_mean(s, V))
    sig2 = H.var(1, unbiased=False, keepdim=True)
    S = V.sum(1, keepdim=True)
    L1pred = -((Gy_l * g).sum(1, keepdim=True) * S / ((n + k) * torch.sqrt(sig2 + eps))).sum()
    print(f"  LN mean+comp: L0-Lold {L0-Lold_ln.item():.1e}, L1 {L1:.5f} vs pred {L1pred.item():.5f}")
    Vc = V - V.mean(1, keepdim=True)
    L0, L1, L2 = fit_derivs(lambda s: L_ln_mean(s, Vc))
    xhat = (H - H.mean(1, keepdim=True)) / torch.sqrt(sig2 + eps)
    Bt = (Gout_l * (leaky(gnew * Vc / (math.sqrt(rho) * torch.sqrt(sig2 + eps))) @ omega.T)).sum()
    Q = -((Gy_l * g * xhat).sum(1, keepdim=True) * (Vc ** 2).sum(1, keepdim=True) / (n * (sig2 + eps))).sum()
    print(f"  LN mean+comp, sum-zero: L1 {L1:.1e}, L2 {L2:.5f} vs 2B~+Q {2*Bt.item()+Q.item():.5f}")

    # ---------- gated LN lambda=0, standard centring and gated centring
    mu = H.mean(1, keepdim=True); sd = torch.sqrt(sig2 + eps)
    def L_gated(s, gated_centring):
        newpre = s * V
        ynew = gnew * (newpre - (0 if gated_centring else mu)) / sd
        return loss(act(yl) @ U.T + c + s * act(ynew) @ omega.T).item()
    L0, L1, L2 = fit_derivs(lambda s: L_gated(s, False))
    L1pred = (Gout_l * (act(-gnew * mu / sd) @ omega.T)).sum()
    print(f"  gated lam=0, standard centring: L1 {L1:.5f} vs pred {L1pred.item():.5f}")
    L0, L1, L2 = fit_derivs(lambda s: L_gated(s, True))
    Bt = (Gout_l * (leaky(gnew * V / sd) @ omega.T)).sum()
    print(f"  gated lam=0, gated centring: L0-Lold {L0-Lold_ln.item():.1e}, L1 {L1:.1e}, L2 {L2:.5f} vs 2B (1/sigma-weighted) {2*Bt.item():.5f}")

    # ---------- BatchNorm on the new channels (train-mode batch stats), gain=s vs incoming=s
    def bn(z):
        m = z.mean(0, keepdim=True); var = z.var(0, unbiased=False, keepdim=True)
        return (z - m) / torch.sqrt(var + eps)
    yb = bn(H) * g + bn_b
    outb = act(yb) @ U.T + c
    Gout_b = (outb - T) / B
    def L_bn_gain(s):
        return loss(outb + s * act(s * gnew * bn(V)) @ omega.T).item()
    def L_bn_in(s):
        return loss(outb + s * act(gnew * bn(s * V)) @ omega.T).item()
    _, L1g, L2g = fit_derivs(L_bn_gain)
    _, L1i, L2i = fit_derivs(L_bn_in, h=1e-6)
    pred_g = 2 * (Gout_b * (leaky(gnew * bn(V)) @ omega.T)).sum()
    Vm = V - V.mean(0, keepdim=True)
    pred_i = 2 * (Gout_b * (leaky(gnew * Vm / math.sqrt(eps)) @ omega.T)).sum()
    print(f"  BN gain=s: L1 {L1g:.1e}, L2 {L2g:.5f} vs centred bilinear {pred_g.item():.5f}")
    print(f"  BN incoming=s: L2(0+) {L2i:.3f} vs pred {pred_i.item():.3f}; per-neuron sqrt((var+eps)/eps) = {[round(v,1) for v in torch.sqrt((V.var(0,unbiased=False)+eps)/eps).tolist()]}; s* = {[round(v,4) for v in (math.sqrt(eps)/V.std(0,unbiased=False)).tolist()]}")

print("==== centred TINY for BN with gain s: max_alpha |E[G n(alpha x)]| = top singular value of N_c Cov^-1/2")
torch.manual_seed(3)
Bn, d, oo = 400, 4, 3
Xs = torch.randn(Bn, d) @ torch.randn(d, d) + torch.randn(d)
Gs = torch.randn(Bn, oo) + 0.3 * Xs[:, :oo]
Xc = Xs - Xs.mean(0)
Cov = Xc.T @ Xc / Bn
Nc = Gs.T @ Xc / Bn
ev, evec = torch.linalg.eigh(Cov)
Cm12 = evec @ torch.diag(ev ** -0.5) @ evec.T
sv = torch.linalg.svdvals(Nc @ Cm12)
best = 0.0
for trial in range(20):
    a = torch.randn(d, requires_grad=True)
    opt = torch.optim.LBFGS([a], max_iter=200, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        nfeat = (Xc @ a) / torch.sqrt(a @ Cov @ a)
        val = -torch.linalg.norm(Gs.T @ nfeat / Bn)
        val.backward()
        return val
    opt.step(closure)
    with torch.no_grad():
        nfeat = (Xc @ a) / torch.sqrt(a @ Cov @ a)
        best = max(best, torch.linalg.norm(Gs.T @ nfeat / Bn).item())
print(f"  LBFGS max {best:.6f} vs top singular value {sv[0].item():.6f}")
# k-neuron least-squares version: min E|| Vgoal - Omega n(A x) ||^2 equals rank-k centred TINY
Vgoal = Gs  # target
kk = 2
best_res = 1e9
for trial in range(10):
    A = torch.randn(kk, d, requires_grad=True); Om = torch.randn(oo, kk, requires_grad=True)
    opt = torch.optim.LBFGS([A, Om], max_iter=500, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        feats = (Xc @ A.T) / torch.sqrt(torch.einsum('kd,de,ke->k', A, Cov, A))
        res = ((Vgoal - Vgoal.mean(0) - feats @ Om.T) ** 2).sum(1).mean()
        res.backward()
        return res
    opt.step(closure)
    with torch.no_grad():
        feats = (Xc @ A.T) / torch.sqrt(torch.einsum('kd,de,ke->k', A, Cov, A))
        best_res = min(best_res, ((Vgoal - Vgoal.mean(0) - feats @ Om.T) ** 2).sum(1).mean().item())
Vcen = Vgoal - Vgoal.mean(0)
tot = (Vcen ** 2).sum(1).mean().item()
svk = torch.linalg.svdvals(Nc @ Cm12)
pred_res = tot - (svk[:kk] ** 2).sum().item()
print(f"  k=2 least squares with per-neuron BN normalisation: residual {best_res:.6f} vs rank-2 centred SVD prediction {pred_res:.6f}")
