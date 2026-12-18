"""M1: LayerNorm over a feature vector, k zero-valued new features.

Closed form (rho = n/(n+k), mu, sigma^2 old per-token mean / biased variance):
    mu'      = rho mu
    sigma'^2 = rho sigma^2 + rho (1 - rho) mu^2
    y'_i     = g_i (x_i - rho mu) / sqrt(rho sigma^2 + rho (1-rho) mu^2 + eps') + b_i
"""

import torch

from common import header, ln_last, maxerr

torch.manual_seed(0)
header("M1  closed form of the change (torch LayerNorm on [x, 0_k] vs formula)")
for n, k, eps in [(6, 1, 1e-5), (6, 3, 1e-5), (16, 5, 0.0), (16, 5, 0.1)]:
    rho = n / (n + k)
    x = torch.randn(200, n) * 2 + torch.randn(200, 1) * 3  # nonzero per-token mean
    g, b = torch.randn(n), torch.randn(n)
    g_ext, b_ext = torch.cat([g, torch.ones(k)]), torch.cat([b, torch.zeros(k)])
    y_old = ln_last(x, g, b, eps)
    y_new = ln_last(torch.cat([x, torch.zeros(200, k)], -1), g_ext, b_ext, eps)[:, :n]
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    formula = g * (x - rho * mu) / torch.sqrt(rho * var + rho * (1 - rho) * mu**2 + eps) + b
    # best input-independent repair valid when mu == 0: g*sqrt(rho), eps*rho
    repaired = ln_last(
        torch.cat([x, torch.zeros(200, k)], -1),
        torch.cat([g * rho**0.5, torch.ones(k)]),
        b_ext,
        eps * rho,
    )[:, :n]
    x0 = x - mu  # zero-mean inputs
    rep0 = ln_last(
        torch.cat([x0, torch.zeros(200, k)], -1),
        torch.cat([g * rho**0.5, torch.ones(k)]),
        b_ext,
        eps * rho,
    )[:, :n]
    print(
        f"n={n:2d} k={k} eps={eps:g}: |closed form - torch| = {maxerr(formula, y_new):.2e}; "
        f"change of old outputs = {maxerr(y_new, y_old):.3f}; "
        f"after (g*sqrt(rho), eps*rho): mean!=0 -> {maxerr(repaired, y_old):.3f}, "
        f"mean==0 -> {maxerr(rep0, ln_last(x0, g, b, eps)):.2e}"
    )

header("M1  counterexample: no input-independent (g', b', eps') restores old outputs")
n, k, eps = 4, 1, 1e-5
rho = n / (n + k)
g = torch.tensor([1.0, -0.5, 2.0, 0.7])
b = torch.tensor([0.1, 0.2, -0.3, 0.0])
for c in (+1.0, -1.0):
    x = torch.full((1, n), c)
    old = ln_last(x, g, b, eps)
    print(f"x = {c:+.0f}*ones: old output {old.numpy().round(6)} (= b, independent of c)")
print(
    "With zeros appended, old outputs are g'(1-rho)c/sqrt(rho(1-rho)c^2+eps') + b':"
    " an odd function of c plus b', so c=+1 and c=-1 give equal outputs only if g'=0;"
    " g'=0 then fails on any zero-mean non-constant x (old output depends on x)."
)
for g_scale, eps_new in [(1.0, eps), (rho**0.5, rho * eps), (0.3, 1.0)]:
    outs = []
    for c in (+1.0, -1.0):
        x = torch.cat([torch.full((1, n), c), torch.zeros(1, k)], -1)
        outs.append(ln_last(x, torch.cat([g * g_scale, torch.ones(k)]), torch.cat([b, torch.zeros(k)]), eps_new)[:, :n])
    print(f"  g'={g_scale:.3f}g eps'={eps_new:g}: output(+1) - output(-1) = {(outs[0]-outs[1]).numpy().round(4)}")

header("M1  numerical search over per-channel (g', b') and eps' >= 0 on random inputs")
torch.manual_seed(1)
n, k, eps = 8, 2, 1e-5
x = torch.randn(4000, n) + 1.5 * torch.randn(4000, 1)
g, b = torch.randn(n), torch.randn(n)
target = ln_last(x, g, b, eps)
for label, inputs, tgt in [("nonzero-mean inputs", x, target), ("zero-mean inputs", x - x.mean(-1, keepdim=True), ln_last(x - x.mean(-1, keepdim=True), g, b, eps))]:
    gp = (g * (n / (n + k)) ** 0.5).clone().requires_grad_(True)
    bp = b.clone().requires_grad_(True)
    log_eps = torch.tensor(-11.0, requires_grad=True)
    opt = torch.optim.LBFGS([gp, bp, log_eps], max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        ext = torch.cat([inputs, torch.zeros(len(inputs), k)], -1)
        out = torch.nn.functional.layer_norm(ext, (n + k,), torch.cat([gp, torch.ones(k)]), torch.cat([bp, torch.zeros(k)]), log_eps.exp().item() * 0 + torch.exp(log_eps).item())
        loss = ((out[:, :n] - tgt) ** 2).mean()
        loss.backward()
        return loss

    # eps enters F.layer_norm as a python float; optimise g', b' for a grid of eps'
    best = None
    for eps_try in [0.0, 1e-6, rho * eps, eps, 1e-3, 1e-2, 1e-1, 1.0]:
        gp.data = g * (n / (n + k)) ** 0.5
        bp.data = b.clone()
        opt = torch.optim.LBFGS([gp, bp], max_iter=500, line_search_fn="strong_wolfe")

        def closure2():
            opt.zero_grad()
            ext = torch.cat([inputs, torch.zeros(len(inputs), k)], -1)
            out = torch.nn.functional.layer_norm(ext, (n + k,), torch.cat([gp, torch.ones(k)]), torch.cat([bp, torch.zeros(k)]), eps_try)
            loss = ((out[:, :n] - tgt) ** 2).mean()
            loss.backward()
            return loss

        opt.step(closure2)
        with torch.no_grad():
            ext = torch.cat([inputs, torch.zeros(len(inputs), k)], -1)
            out = torch.nn.functional.layer_norm(ext, (n + k,), torch.cat([gp, torch.ones(k)]), torch.cat([bp, torch.zeros(k)]), eps_try)
            err = maxerr(out[:, :n], tgt)
        if best is None or err < best[0]:
            best = (err, eps_try)
    print(f"  {label}: best max |error| over fitted g', b' and eps' grid = {best[0]:.3e} (eps'={best[1]:g})")
