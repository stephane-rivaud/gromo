"""First-order (TINY-style) structure of growth through each norm construction.

Network: x (B,d) -> Linear(d,n) -> Norm -> act -> Linear(n,o) -> MSE.  k new neurons with incoming
direction v = alpha x + beta (pre-norm), outgoing omega, gromo convention: both scaled by s
(new pre-norm s*v on top of the construction's base value, new outgoing weights s*omega).
L(s) = L0 + s L1 + s^2/2 L2 + ...; L1, L2 estimated by a one-sided polynomial fit (act may have a
kink at 0, e.g. SELU) and compared with closed forms built from the OLD network's gradients:
    G_out = dL/d(output),  G_y = dL/d(norm output, after affine, before act).
"""

import torch
import torch.nn.functional as F

from common import gated_norm, header

torch.manual_seed(0)
B, D, N, K, O = 256, 5, 6, 2, 3
EPS = 1e-3
RHO = N / (N + K)
X = torch.randn(B, D) + 0.5
W1, B1 = torch.randn(N, D), torch.randn(N)
G_OLD, BETA_OLD = torch.rand(N) + 0.5, 0.1 * torch.randn(N)
W2, B2 = torch.randn(O, N) * 0.5, torch.randn(O) * 0.1
TARGET = torch.randn(B, O)
ALPHA, BETA_NEW = torch.randn(K, D), torch.randn(K)
OMEGA = torch.randn(O, K)
G_NEW = torch.rand(K) + 0.5
SELU_SCALE, SELU_ALPHA = 1.0507009873554805, 1.6732632423543772


def act_lin(a, act):
    """Directional derivative of act at 0 along a (handles the SELU kink)."""
    if act is torch.tanh:
        return a
    return torch.where(a > 0, SELU_SCALE * a, SELU_SCALE * SELU_ALPHA * a)


def loss_from(out):
    return 0.5 * ((out - TARGET) ** 2).sum() / B


def poly_fit(fun, h=2e-4, h1=1e-7):
    """Return (L0, L1, L2): L2 from a cubic through s = 0, h, 2h, 3h (one-sided); L1 from a
    one-sided difference with a tiny step h1 (a kink of SELU near an old unit spoils larger steps)."""
    s = torch.tensor([0.0, h, 2 * h, 3 * h])
    vals = torch.stack([fun(si.item()) for si in s])
    V = torch.stack([torch.ones(4), s, s**2 / 2, s**3 / 6], 1)
    coef = torch.linalg.solve(V, vals)
    l1 = ((fun(h1) - vals[0]) / h1).item()
    return coef[0].item(), l1, coef[2].item()


def old_network(norm_kind, act):
    """Old-network loss and gradients wrt outputs and norm outputs."""
    pre = X @ W1.T + B1
    if norm_kind == "rms":
        y = F.rms_norm(pre, (N,), G_OLD, EPS)
    elif norm_kind == "bn":
        y = F.batch_norm(pre, None, None, G_OLD, BETA_OLD, True, 0.0, EPS)
    else:
        y = F.layer_norm(pre, (N,), G_OLD, BETA_OLD, EPS)
    y = y.detach().requires_grad_(True)
    h = act(y)
    out = (h @ W2.T + B2).detach().requires_grad_(True)
    loss = loss_from(out)
    g_out, = torch.autograd.grad(loss, out)
    out2 = act(y) @ W2.T + B2
    g_y, = torch.autograd.grad(loss_from(out2), y)
    return loss.item(), pre, y.detach(), g_out, g_y


def grown_loss(s, construction, act):
    """Loss of the grown network at amplitude s for one construction."""
    pre = X @ W1.T + B1
    v = X @ ALPHA.T + BETA_NEW
    if construction == "rms_zero":
        z = s * v
        y = F.rms_norm(torch.cat([pre, z], 1), (N + K,), torch.cat([G_OLD * RHO**0.5, G_NEW]), EPS * RHO)
    elif construction == "ln_zero_joint":
        z = s * v
        y = F.layer_norm(torch.cat([pre, z], 1), (N + K,), torch.cat([G_OLD, G_NEW]), torch.cat([BETA_OLD, torch.zeros(K)]), EPS)
    elif construction in ("ln_mean", "ln_mean_sumzero"):
        vv = v - v.mean(1, keepdim=True) if construction == "ln_mean_sumzero" else v
        z = pre.mean(1, keepdim=True) + s * vv
        y = F.layer_norm(torch.cat([pre, z], 1), (N + K,), torch.cat([G_OLD * RHO**0.5, G_NEW]), torch.cat([BETA_OLD, torch.zeros(K)]), EPS * RHO)
    elif construction in ("gated0", "gated0_centring"):
        z = s * v
        ext = torch.cat([pre, z], 1)
        mask = torch.zeros_like(ext, dtype=torch.bool)
        mask[:, N:] = True
        y = gated_norm(ext, mask, 0.0, (1,), torch.cat([G_OLD, G_NEW]), torch.cat([BETA_OLD, torch.zeros(K)]), EPS,
                       gate_new_centering=(construction == "gated0_centring"))
    elif construction == "bn_pre":
        z = s * v
        y = F.batch_norm(torch.cat([pre, z], 1), None, None, torch.cat([G_OLD, G_NEW]), torch.cat([BETA_OLD, torch.zeros(K)]), True, 0.0, EPS)
    elif construction == "bn_post":
        z = v  # incoming at unit scale, amplitude in the new gain
        y = F.batch_norm(torch.cat([pre, z], 1), None, None, torch.cat([G_OLD, s * G_NEW]), torch.cat([BETA_OLD, torch.zeros(K)]), True, 0.0, EPS)
    else:
        raise ValueError(construction)
    h = act(y)
    out = h @ torch.cat([W2, s * OMEGA], 1).T + B2
    return loss_from(out)


for act_name, act in (("tanh", torch.tanh), ("selu", F.selu)):
    header(f"TINY terms, activation = {act_name}")
    v = X @ ALPHA.T + BETA_NEW

    # RMSNorm, zero new channels, compensated
    L_old, pre, y, g_out, g_y = old_network("rms", act)
    L0, L1, L2 = poly_fit(lambda s: grown_loss(s, "rms_zero", act))
    ms = pre.pow(2).mean(1, keepdim=True)
    rms_new = torch.sqrt(RHO * (ms + EPS))
    bil = 2 * (g_out * (act_lin(G_NEW * v / rms_new, act) @ OMEGA.T)).sum()
    stat = -(g_y * y * v.pow(2).sum(1, keepdim=True) / (N * (ms + EPS))).sum()
    print(f"RMS zero+comp : L0-Lold={L0-L_old:+.1e}  L1={L1:+.2e} (pred 0)  L2={L2:+.5f} pred bilinear+stat = {bil.item():+.5f} {stat.item():+.5f} = {(bil+stat).item():+.5f}")

    # LayerNorm
    L_old, pre, y, g_out, g_y = old_network("ln", act)
    L0, L1, L2 = poly_fit(lambda s: grown_loss(s, "ln_zero_joint", act))
    print(f"LN zero joint : L0-Lold={L0-L_old:+.3e}  (not function preserving at s=0)")
    mu = pre.mean(1, keepdim=True)
    var = pre.var(1, unbiased=False, keepdim=True)
    sd = torch.sqrt(var + EPS)
    L0, L1, L2 = poly_fit(lambda s: grown_loss(s, "ln_mean", act))
    S = v.sum(1, keepdim=True)
    first = -(g_y * G_OLD * S / ((N + K) * sd)).sum()
    print(f"LN mean neuron: L0-Lold={L0-L_old:+.1e}  L1={L1:+.5f} pred -sum_b sum_i G_y g_i S/((n+k) sd) = {first.item():+.5f}")
    L0, L1, L2 = poly_fit(lambda s: grown_loss(s, "ln_mean_sumzero", act))
    vc = v - v.mean(1, keepdim=True)
    xh = (y - BETA_OLD) / G_OLD
    bil = 2 * (g_out * (act_lin(G_NEW * vc / (sd * RHO**0.5), act) @ OMEGA.T)).sum()  # new gain not compensated
    stat = -(g_y * G_OLD * xh * vc.pow(2).sum(1, keepdim=True) / (N * (var + EPS))).sum()
    print(f"LN mean, sum-0: L0-Lold={L0-L_old:+.1e}  L1={L1:+.1e} (pred 0)  L2={L2:+.5f} pred bilinear+stat = {bil.item():+.5f} {stat.item():+.5f} = {(bil+stat).item():+.5f}")
    L0, L1, L2 = poly_fit(lambda s: grown_loss(s, "gated0", act))
    first = (g_out * (act(-G_NEW * mu / sd) @ OMEGA.T)).sum()
    print(f"gated lam=0   : L0-Lold={L0-L_old:+.1e}  L1={L1:+.5f} pred sum G_out.omega act(-g_new mu/sd) = {first.item():+.5f}  (first order in omega alone)")
    L0, L1, L2 = poly_fit(lambda s: grown_loss(s, "gated0_centring", act))
    bil = 2 * (g_out * (act_lin(G_NEW * v / sd, act) @ OMEGA.T)).sum()
    print(f"gated+centring: L0-Lold={L0-L_old:+.1e}  L1={L1:+.1e} (pred 0)  L2={L2:+.5f} pred pure bilinear = {bil.item():+.5f}")

    # BatchNorm (training mode, per channel)
    L_old, pre, y, g_out, g_y = old_network("bn", act)
    vn = (v - v.mean(0)) / torch.sqrt(v.var(0, unbiased=False) + EPS)
    L0, L1, L2 = poly_fit(lambda s: grown_loss(s, "bn_post", act))
    bil = 2 * (g_out * (act_lin(G_NEW * vn, act) @ OMEGA.T)).sum()
    print(f"BN gain=s     : L0-Lold={L0-L_old:+.1e}  L1={L1:+.1e} (pred 0)  L2={L2:+.5f} pred centred bilinear = {bil.item():+.5f}")
    s_star = (EPS / v.var(0, unbiased=False)).sqrt()
    L0, L1, L2 = poly_fit(lambda s: grown_loss(s, "bn_pre", act), h=1e-4)
    vn0 = (v - v.mean(0)) / v.var(0, unbiased=False).sqrt()
    lin_big = (g_out * (act(G_NEW * vn0) @ OMEGA.T)).sum()
    quad = ((act(G_NEW * vn0) @ OMEGA.T) ** 2).sum() / B
    for s_big in (0.1, 0.3):
        exact = grown_loss(s_big, "bn_pre", act) - L_old
        print(f"BN incoming=s : s*={s_star.numpy().round(4)}; L1(0)={L1:+.1e}; L2(0)={L2:+.2f} (pred 2 G.omega act'(0) g (v-m)/sqrt(eps) = {(2*(g_out*(act_lin(G_NEW*(v-v.mean(0))/EPS**0.5, act)@OMEGA.T)).sum()).item():+.2f});"
              f" at s={s_big}: L-Lold={exact.item():+.5f} vs s*lin + s^2/2*quad with s-free n(v) = {(s_big*lin_big + s_big**2/2*quad*2/2).item():+.5f}")

header("BN with amplitude after the norm: TINY on centred statistics (check of the maximiser)")
torch.manual_seed(1)
Gr = torch.randn(400, 3) + torch.tensor([0.5, -0.2, 0.1])
Xr = torch.randn(400, 4) @ torch.randn(4, 4) + torch.tensor([1.0, -2.0, 0.5, 0.0])
Xc = Xr - Xr.mean(0)
cov = Xc.T @ Xc / 400
Nc = Gr.T @ Xc / 400  # E[G (x - xbar)^T]
evals, evecs = torch.linalg.eigh(cov)
cov_mhalf = evecs @ torch.diag(evals**-0.5) @ evecs.T
sv = torch.linalg.svdvals(Nc @ cov_mhalf)[0]
a = torch.randn(4, requires_grad=True)
opt = torch.optim.LBFGS([a], max_iter=500, line_search_fn="strong_wolfe")


def closure():
    opt.zero_grad()
    nz = (Xr @ a - (Xr @ a).mean()) / (Xr @ a).var(unbiased=False).sqrt()
    val = -torch.linalg.norm(Gr.T @ nz / 400)
    val.backward()
    return val


opt.step(closure)
nz = (Xr @ a - (Xr @ a).mean()) / (Xr @ a).var(unbiased=False).sqrt()
print(f"  max_alpha |E[G n(alpha x)]| by LBFGS = {torch.linalg.norm(Gr.T @ nz / 400).item():.6f}; top singular value of E[G(x-xbar)^T] Cov^-1/2 = {sv.item():.6f}")
