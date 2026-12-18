"""M4: LayerNorm jointly over [C, H, W] (Demeter cell, gromo conv DAG node).

New channel z(p) = m(p) = per-position mean of the old channels (mean kernel):
    mean' = mu (exact),  var' = V (C + k r)/(C + k),  r = Var_p(m)/V in [0, 1], input dependent.
Exact family among per-position channel mixings z = A x (A in R^{k x C}):
    A 1 = 1 and A^T A = (k/C) I, which needs k >= C; then var' = V (no compensation).
"""

import torch
import torch.nn.functional as F

from common import header, ln_chw, maxerr, smooth_field

torch.manual_seed(0)
C, K_NEW, CIN, H, W = 4, 1, 3, 16, 16
EPS = 1e-5


def mean_neuron_ext(pre: torch.Tensor, k: int) -> torch.Tensor:
    """Append k channels equal to the per-position channel mean (= mean-kernel conv output)."""
    return torch.cat([pre, pre.mean(1, keepdim=True).repeat(1, k, 1, 1)], 1)


def stats_report(label: str, pre: torch.Tensor, k: int) -> None:
    """Print r statistics and the errors of fixed compensations for one feature family."""
    c = pre.shape[1]
    rho = c / (c + k)
    ext = mean_neuron_ext(pre, k)
    flat, flat_ext = pre.flatten(1), ext.flatten(1)
    mean_err = maxerr(flat_ext.mean(1), flat.mean(1))
    V = flat.var(1, unbiased=False)
    m = pre.mean(1).flatten(1)
    r = m.var(1, unbiased=False) / V
    factor = flat_ext.var(1, unbiased=False) / V
    pred = (c + k * r) / (c + k)
    y_old = ln_chw(pre, None, None, EPS)
    # (i) affine=False, eps scaled: no compensation possible
    y_nc = ln_chw(ext, None, None, EPS * rho)[:, :c]
    # (ii) gains times sqrt(rho) (exact if r = 0)
    y_rho = y_nc * rho**0.5  # g' = sqrt(rho) on old channels, same as scaling the output
    y_rho = ln_chw(ext, None, None, EPS * rho)[:, :c] * rho**0.5
    # (iii) best fixed factor: scale by sqrt(factor) using the batch-mean r
    fixed = ((c + k * r.mean()) / (c + k)).item()
    y_fix = ln_chw(ext, None, None, EPS * fixed)[:, :c] * fixed**0.5
    rel = lambda a: ((a - y_old).pow(2).mean() / y_old.pow(2).mean()).sqrt().item()
    print(
        f"{label:34s} r: mean {r.mean().item():.3f} min {r.min().item():.3f} max {r.max().item():.3f};"
        f" |factor-pred| {maxerr(factor, pred):.1e}; |mean'-mean| {mean_err:.1e}\n"
        f"{'':34s} old-output max|err| / rel RMS: no gain {maxerr(y_nc, y_old):.3f}/{rel(y_nc):.3f};"
        f" sqrt(rho) {maxerr(y_rho, y_old):.3f}/{rel(y_rho):.3f}; best fixed {maxerr(y_fix, y_old):.3f}/{rel(y_fix):.4f}"
    )


def train_tiny_net(steps: int = 400) -> torch.nn.Module:
    """Train conv-LN[CHW]-SELU-conv-LN[CHW]-SELU-pool-linear on oriented gratings (4 classes)."""
    torch.manual_seed(3)
    net = torch.nn.ModuleDict(
        {
            "c1": torch.nn.Conv2d(1, 8, 3, padding=1),
            "c2": torch.nn.Conv2d(8, C, 3, padding=1),
            "fc": torch.nn.Linear(C, 4),
        }
    )
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float64), torch.arange(W, dtype=torch.float64), indexing="ij")

    def batch(bsz: int):
        label = torch.randint(0, 4, (bsz,))
        theta = label.double() * torch.pi / 4 + 0.15 * torch.randn(bsz)
        freq = 0.5 + 0.5 * torch.rand(bsz)
        phase = 2 * torch.pi * torch.rand(bsz)
        proj = xx[None] * torch.cos(theta)[:, None, None] + yy[None] * torch.sin(theta)[:, None, None]
        img = torch.sin(freq[:, None, None] * proj + phase[:, None, None]) + 0.3 * torch.randn(bsz, H, W)
        return img[:, None], label

    def forward(img):
        h = F.selu(ln_chw(net["c1"](img), None, None, EPS))
        pre2 = net["c2"](h)
        h2 = F.selu(ln_chw(pre2, None, None, EPS))
        return net["fc"](h2.mean((2, 3))), pre2

    for step in range(steps):
        img, label = batch(64)
        logits, _ = forward(img)
        loss = F.cross_entropy(logits, label)
        opt.zero_grad()
        loss.backward()
        opt.step()
    img, label = batch(512)
    with torch.no_grad():
        logits, pre2 = forward(img)
    acc = (logits.argmax(1) == label).double().mean().item()
    print(f"  trained tiny net: final loss {loss.item():.3f}, accuracy {acc:.3f}")
    return pre2


header("M4  variance factor (C + k r)/(C + k) and error of fixed compensation, C=4, k=1, 16x16")
conv = torch.nn.Conv2d(CIN, C, 3, padding=1)
with torch.no_grad():
    stats_report("iid N(0,1) input, random conv", conv(torch.randn(256, CIN, H, W)), K_NEW)
    stats_report("smooth field (sigma=2), random conv", conv(smooth_field(256, CIN, H, W, 2.0)), K_NEW)
    stats_report("smooth field (sigma=4), random conv", conv(smooth_field(256, CIN, H, W, 4.0)), K_NEW)
    c1 = torch.nn.Conv2d(CIN, 16, 3, padding=1)
    feats = F.relu(c1(smooth_field(256, CIN, H, W, 2.0)))
    c2 = torch.nn.Conv2d(16, C, 3, padding=1)
    stats_report("conv-ReLU-conv on smooth field", c2(feats), K_NEW)
    stats_report("same, k=4 (doubling with mean neurons)", c2(feats), 4)
pre_trained = train_tiny_net()
stats_report("trained net, 2nd LN input", pre_trained, K_NEW)
stats_report("trained net, 2nd LN input, k=2", pre_trained, 2)

header("M4  exact constructions for [C,H,W]: per-position mixings with A1=1, A^T A=(k/C)I (k>=C)")
pre = pre_trained
y_old = ln_chw(pre, None, None, EPS)
eye = torch.eye(C)
ones = torch.ones(C, 1) / C**0.5
basis, _ = torch.linalg.qr(torch.cat([ones, torch.randn(C, C - 1)], 1))
R, _ = torch.linalg.qr(torch.randn(C - 1, C - 1))
Q = basis @ torch.block_diag(torch.eye(1), R) @ basis.T
for label, A in [
    ("duplicate all (A=I, k=C)", eye),
    ("A=[I;I], k=2C", torch.cat([eye, eye])),
    ("A=Q orthogonal, Q1=1, k=C", Q),
    ("A=[I; Q]/... k=2C", torch.cat([eye, Q])),
    ("random A with A1=1, k=C-1", (lambda M: M / M.sum(1, keepdim=True))(torch.rand(C - 1, C))),
    ("random A with A1=1, k=C", (lambda M: M / M.sum(1, keepdim=True))(torch.rand(C, C))),
]:
    k = A.shape[0]
    z = torch.einsum("jc,bchw->bjhw", A, pre)
    y = ln_chw(torch.cat([pre, z], 1), None, None, EPS)[:, :C]
    cond = maxerr(A.T @ A, (k / C) * eye)
    print(f"  {label:30s} |A1-1|={maxerr(A.sum(1), torch.ones(k)):.1e} |A^TA-(k/C)I|={cond:.2e}: old outputs err {maxerr(y, y_old):.1e} (eps unchanged, no gain)")

# eps: with var' = V the eps needs no change; check eps = 0.1
y01 = ln_chw(pre, None, None, 0.1)
print(f"  duplicate all, eps=0.1: err {maxerr(ln_chw(torch.cat([pre, pre], 1), None, None, 0.1)[:, :C], y01):.1e}")
# Net2Wider: duplicate, copy gains/biases, halve outgoing weights -> function preserved after SELU and next conv
nxt = torch.nn.Conv2d(C, 5, 3, padding=1)
with torch.no_grad():
    out_old = nxt(F.selu(y_old))
    y2 = ln_chw(torch.cat([pre, pre], 1), None, None, EPS)
    w2 = torch.cat([nxt.weight / 2, nxt.weight / 2], 1)
    out_new = F.conv2d(F.selu(y2), w2, nxt.bias, padding=1)
print(f"  Net2Wider (duplicate, halve outgoing) through SELU + next conv: err {maxerr(out_new, out_old):.1e}")
with torch.no_grad():
    yq = ln_chw(torch.cat([pre, torch.einsum('jc,bchw->bjhw', Q, pre)], 1), None, None, EPS)
    out_q = F.conv2d(F.selu(yq), torch.cat([nxt.weight / 2, torch.einsum('ojhw,jc->ochw', nxt.weight / 2, Q)], 1), nxt.bias, padding=1)
print(f"  same with a rotation Q (outgoing W Q / 2): err {maxerr(out_q, out_old):.3f} (SELU does not commute with Q)")

header("M4  global-mean channel z = mu (constant over positions): exact with sqrt(rho), rho*eps")
mu = pre.flatten(1).mean(1)[:, None, None, None]
for k in (1, 3):
    rho = C / (C + k)
    ext = torch.cat([pre, mu.expand(-1, k, H, W)], 1)
    print(f"  k={k}: err {maxerr(ln_chw(ext, None, None, EPS * rho)[:, :C] * rho**0.5, y_old):.1e}  (needs global pooling, not a local conv)")

header("M4  best single 3x3 conv neurons with a free global scale (eps fixed), fitted by LBFGS")
torch.manual_seed(5)
cin = 3
conv = torch.nn.Conv2d(cin, C, 3, padding=1)
x_prev = smooth_field(128, cin, 8, 8, 1.5)
with torch.no_grad():
    pre = conv(x_prev)
    y_old = ln_chw(pre, None, None, EPS)
for k in (1, C):
    rho = C / (C + k)
    with torch.no_grad():
        z_mean = pre.mean(1, keepdim=True).repeat(1, k, 1, 1)
        y_mn = ln_chw(torch.cat([pre, z_mean], 1), None, None, EPS)[:, :C]
        best_scale = ((y_mn * y_old).sum() / (y_mn * y_mn).sum()).item()
        rel_mn = ((y_mn * best_scale - y_old).pow(2).mean() / y_old.pow(2).mean()).sqrt().item()
    print(f"  k={k}: baseline mean neuron + best global scale: max err {maxerr(y_mn * best_scale, y_old):.2e}, rel RMS {rel_mn:.2e}")
    best = None
    for trial in range(4):
        wk = (conv.weight.mean(0, keepdim=True).repeat(k, 1, 1, 1) + 0.05 * torch.randn(k, cin, 3, 3)).detach().requires_grad_(True)
        bk = conv.bias.mean().repeat(k).detach().requires_grad_(True)
        log_scale = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([wk, bk, log_scale], max_iter=2000, line_search_fn="strong_wolfe", tolerance_grad=1e-14, tolerance_change=1e-16)

        def closure():
            opt.zero_grad()
            z = F.conv2d(x_prev, wk, bk, padding=1)
            y = ln_chw(torch.cat([pre, z], 1), None, None, EPS)[:, :C] * log_scale.exp()
            loss = ((y - y_old) ** 2).mean()
            loss.backward()
            return loss

        for _ in range(5):
            opt.step(closure)
        with torch.no_grad():
            z = F.conv2d(x_prev, wk, bk, padding=1)
            yfit = ln_chw(torch.cat([pre, z], 1), None, None, EPS)[:, :C] * log_scale.exp()
            err = (maxerr(yfit, y_old), ((yfit - y_old).pow(2).mean() / y_old.pow(2).mean()).sqrt().item())
        best = err if best is None or err[1] < best[1] else best
    print(f"  k={k}: fitted 3x3 conv neurons + global scale: max err {best[0]:.2e}, rel RMS {best[1]:.2e}")
