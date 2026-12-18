"""Extensions of M2/M3 (not in the original claim list, checked because they bear on scale):

(a) Sum-form LayerNorm y = g~ (x - mu) / sqrt(sum (x - mu)^2 + eps~) is invariant under appending
    mean-valued channels with NO change of gains or eps (the sqrt(rho), rho*eps compensation of the
    standard parameterisation is exactly this bookkeeping).
(b) Width growth of a pre-norm residual stream (Transformer-style, d_model grows): with LayerNorm,
    new residual dims = per-token mean of the old dims at every layer (embedding rows and every
    write-back projection get new rows = mean of old rows); with RMSNorm, new dims = 0. Every norm in
    the stack sees a neutral element, so the network is exactly preserved with gains*sqrt(rho),
    eps*rho in every norm, whatever the new read-in columns are (they multiply b_new = 0).
(c) torch F.rms_norm default eps.
"""

import torch
import torch.nn.functional as F

from common import header, ln_last, maxerr

torch.manual_seed(0)

header("(a) sum-form LayerNorm with mean neurons")
x = torch.randn(20, 7) * 2 + 1
gt, et = torch.randn(7), 0.3


def sum_ln(t, gain, eps_sum):
    mu = t.mean(-1, keepdim=True)
    return gain * (t - mu) / torch.sqrt((t - mu).pow(2).sum(-1, keepdim=True) + eps_sum)


ext = torch.cat([x, x.mean(-1, keepdim=True).repeat(1, 4)], -1)
print(f"  err = {maxerr(sum_ln(ext, torch.cat([gt, torch.ones(4)]), et)[:, :7], sum_ln(x, gt, et)):.1e}")
print(f"  equals standard LN with g = g~/sqrt(n), eps = eps~/n: err {maxerr(sum_ln(x, gt, et), ln_last(x, gt / 7**0.5, None, et / 7)):.1e}")

header("(b) pre-norm residual stream, d_model 8 -> 11, 3 blocks, LayerNorm and RMSNorm")
V_IN, D, HID, L, K = 5, 8, 16, 3, 3
inp = torch.randn(4, 10, V_IN)  # (batch, tokens, features)


def make_params(d):
    return {
        "E": torch.randn(d, V_IN),
        "blocks": [
            {"g": torch.rand(d) + 0.5, "b": 0.1 * torch.randn(d), "W1": torch.randn(HID, d) / d**0.5,
             "W2": torch.randn(d, HID) / HID**0.5, "c2": 0.1 * torch.randn(d)}
            for _ in range(L)
        ],
        "gf": torch.rand(d) + 0.5, "bf": 0.1 * torch.randn(d), "U": torch.randn(3, d),
        "eps": 1e-3,
    }


def forward(p, kind):
    def norm(t, g, b):
        if kind == "rms":
            return F.rms_norm(t, (t.shape[-1],), g, p["eps"])
        return F.layer_norm(t, (t.shape[-1],), g, b, p["eps"])

    h = inp @ p["E"].T
    for blk in p["blocks"]:
        h = h + F.gelu(norm(h, blk["g"], blk["b"]) @ blk["W1"].T) @ blk["W2"].T + blk["c2"]
    return norm(h, p["gf"], p["bf"]) @ p["U"].T


def grow(p, kind):
    rho = D / (D + K)

    def new_rows(M):  # rows written into the residual stream
        return M.mean(0, keepdim=True).repeat(K, 1) if kind == "ln" else torch.zeros(K, M.shape[1])

    def new_vec(v):
        return v.mean().repeat(K) if kind == "ln" else torch.zeros(K)

    q = {"E": torch.cat([p["E"], new_rows(p["E"])]), "eps": p["eps"] * rho, "blocks": []}
    for blk in p["blocks"]:
        q["blocks"].append({
            "g": torch.cat([blk["g"] * rho**0.5, torch.rand(K) + 0.5]),
            "b": torch.cat([blk["b"], torch.zeros(K)]),
            "W1": torch.cat([blk["W1"], torch.randn(HID, K)], 1),  # arbitrary read-in columns
            "W2": torch.cat([blk["W2"], new_rows(blk["W2"])]),
            "c2": torch.cat([blk["c2"], new_vec(blk["c2"])]),
        })
    q["gf"] = torch.cat([p["gf"] * rho**0.5, torch.rand(K) + 0.5])
    q["bf"] = torch.cat([p["bf"], torch.zeros(K)])
    q["U"] = torch.cat([p["U"], torch.randn(3, K)], 1)
    return q


for kind in ("ln", "rms"):
    p = make_params(D)
    out_old = forward(p, kind)
    out_new = forward(grow(p, kind), kind)
    print(f"  {kind}: output err after growth = {maxerr(out_new, out_old):.1e}")
p = make_params(D)
q = grow(p, "ln")
q["c2_bad"] = None
for blk in q["blocks"]:
    blk["c2"][D:] = 0.0  # forgetting the bias mean on the write-back breaks it
print(f"  ln with write-back bias of new dims = 0 instead of mean: err {maxerr(forward(q, 'ln'), forward(p, 'ln')):.3f}")

header("(c) torch F.rms_norm default eps")
t = torch.full((1, 4), 1e-9)
print(f"  F.rms_norm(eps=None) on 1e-9 entries -> {F.rms_norm(t, (4,)).flatten()[0].item():.6e}; with eps=finfo(float64).eps -> "
      f"{F.rms_norm(t, (4,), None, torch.finfo(torch.float64).eps).flatten()[0].item():.6e}")
