"""M9: a norm whose statistics see ONLY the new channels (new DAG node's LayerNorm, a new GroupNorm
group, BatchNorm per channel). An amplitude s applied before it is removed for s >> sqrt(eps)/std;
LayerNorm over a single feature (k = 1, per token) outputs its bias for every input.
"""

import torch
import torch.nn.functional as F

from common import header, ln_chw, ln_last, maxerr

torch.manual_seed(0)
EPS = 1e-5

header("M9  LayerNorm of a brand-new node, per token, amplitude s on the incoming weights")
v = torch.randn(32, 5) * 0.8 + 0.2
ref = ln_last(v, None, None, 0.0)
for s in (1e-5, 1e-3, 1e-2, 0.1, 1.0):
    y = ln_last(s * v, None, None, EPS)
    print(f"  k=5 s={s:<6g}: max|LN(s v) - LN(v)| = {maxerr(y, ref):.2e}; max|LN(s v)| = {y.abs().max().item():.3f}")
for s in (1e-3, 1.0, 100.0):
    print(f"  k=1 s={s:<6g}: max|LN(s v)| over the batch = {ln_last(s * v[:, :1], None, None, EPS).abs().max().item():.1e} (dead feature)")
w_in = torch.randn(1, 4, requires_grad=True)
out = F.selu(ln_last(torch.randn(16, 4) @ w_in.T, None, None, EPS)).sum()
(grad,) = torch.autograd.grad(out, w_in)
print(f"  k=1 node, affine=False then SELU: gradient wrt incoming weights max |.| = {grad.abs().max().item():.1e}")

header("M9  LayerNorm [k,H,W] of a new conv node and a new GroupNorm group")
vc = torch.randn(4, 2, 6, 6)
for s in (1e-3, 0.1, 1.0):
    print(f"  conv node [2,6,6] s={s:<5g}: max|LN(s v) - LN(v)| = {maxerr(ln_chw(s * vc, None, None, EPS), ln_chw(vc, None, None, 0.0)):.2e}")
old = torch.randn(4, 4, 6, 6)
for s in (1e-3, 1.0):
    y = F.group_norm(torch.cat([old, s * vc[:, :2].repeat(1, 2, 1, 1)], 1), 2, None, None, EPS)
    y_ref = F.group_norm(torch.cat([old, vc[:, :2].repeat(1, 2, 1, 1)], 1), 2, None, None, EPS)
    print(f"  new GN group, s={s:<5g}: max |new-group output - its s=1 value| = {maxerr(y[:, 4:], y_ref[:, 4:]):.2e}")

header("M9  amplitude after the norm (gain s): exact zero at s = 0, linear in s")
for s in (0.0, 0.5):
    y = ln_last(v, torch.full((5,), s), None, EPS)
    print(f"  s={s}: |LN_g=s(v) - s LN(v)| = {maxerr(y, s * ln_last(v, None, None, EPS)):.1e}")
