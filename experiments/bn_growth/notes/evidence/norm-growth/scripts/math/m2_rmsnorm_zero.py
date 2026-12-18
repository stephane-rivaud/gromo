"""M2: RMSNorm with k zero-valued new elements.

ms' = (sum x^2 + 0)/(N + K) = rho ms, so rms' = sqrt(rho) rms (exactly, eps aside), and
g' = sqrt(rho) g, eps' = rho eps gives sqrt(rho) g x / sqrt(rho (ms + eps)) = g x / sqrt(ms + eps).
Equivalent 'sum form': y = g~ x / sqrt(sum x^2 + eps~) with g~ = g sqrt(N), eps~ = N eps is
invariant under appending zeros with no reparameterisation at all.
"""

import torch

from common import header, maxerr, rms

torch.manual_seed(0)
header("M2  RMSNorm per token [n] and jointly over [C,H,W], zero new channels")
for shape_label, old_shape, new_shape, ndims in [
    ("[n]=[12] -> [15]", (64, 12), (64, 3), 1),
    ("[n]=[12] -> [13]", (64, 12), (64, 1), 1),
    ("[C,H,W]=[4,16,16] -> [8,16,16]", (8, 4, 16, 16), (8, 4, 16, 16), 3),
    ("[C,H,W]=[5,7,7] -> [7,7,7]", (8, 5, 7, 7), (8, 2, 7, 7), 3),
]:
    x = torch.randn(*old_shape) * 3 + 1.0
    zeros = torch.zeros(*new_shape)
    ext = torch.cat([x, zeros], 1)
    n_old = x[0].numel()
    n_new = ext[0].numel()
    rho = n_old / n_new
    for eps in (1e-5, 0.0, 0.5):
        g = torch.randn(*old_shape[1:])
        g_ext = torch.cat([g * rho**0.5, torch.ones(*new_shape[1:])], 0)
        y_old = rms(x, ndims, g, eps)
        y_comp = rms(ext, ndims, g_ext, eps * rho)[:, : old_shape[1]]
        y_naive = rms(ext, ndims, torch.cat([g, torch.ones(*new_shape[1:])], 0), eps)[:, : old_shape[1]]
        rms_ratio = (ext.flatten(1).pow(2).mean(1).sqrt() / x.flatten(1).pow(2).mean(1).sqrt())
        print(
            f"{shape_label:32s} eps={eps:<6g} rms'/rms - sqrt(rho) = {maxerr(rms_ratio, torch.full_like(rms_ratio, rho**0.5)):.1e};"
            f" compensated err = {maxerr(y_comp, y_old):.1e}; uncompensated err = {maxerr(y_naive, y_old):.3f}"
        )

header("M2  eps must scale with rho: compensating the gain only")
x = torch.randn(64, 12) * 1e-3  # small activations make eps matter
g = torch.randn(12)
ext = torch.cat([x, torch.zeros(64, 4)], -1)
rho = 12 / 16
for eps_new_label, eps_new in [("eps (unchanged)", 1e-5), ("rho*eps", rho * 1e-5)]:
    y = rms(ext, 1, torch.cat([g * rho**0.5, torch.ones(4)]), eps_new)[:, :12]
    print(f"  g'=sqrt(rho)g, eps'={eps_new_label:16s}: err = {maxerr(y, rms(x, 1, g, 1e-5)):.2e}")

header("M2  repeated growth: g_t = g_0 sqrt(N_0/N_t), eps_t = eps_0 N_0/N_t")
x = torch.randn(32, 10) + 0.5
g0, eps0 = torch.randn(10), 1e-3
y0 = rms(x, 1, g0, eps0)
cur_x, cur_g, cur_eps, n0 = x, g0, eps0, 10
for step, k in enumerate([3, 1, 7], start=1):
    n_old = cur_x.shape[-1]
    rho = n_old / (n_old + k)
    new_vals = torch.zeros(32, k)
    cur_x = torch.cat([cur_x, new_vals], -1)
    cur_g = torch.cat([cur_g * rho**0.5, torch.randn(k)])  # new gains arbitrary: zero inputs
    cur_eps = cur_eps * rho
    y = rms(cur_x, 1, cur_g, cur_eps)[:, :10]
    print(f"  after event {step} (N={cur_x.shape[-1]}): err={maxerr(y, y0):.1e}; eps_t*N_t/(eps0*N0)={cur_eps*cur_x.shape[-1]/(eps0*n0):.12f}")

header("M2  affine=False: no gain to rescale")
x = torch.randn(64, 12) + 0.3
ext = torch.cat([x, torch.zeros(64, 4)], -1)
rho = 12 / 16
y_old = rms(x, 1, None, 1e-5)
y_new = rms(ext, 1, None, 1e-5 * rho)[:, :12]
print(f"  uncompensated (eps scaled) err = {maxerr(y_new, y_old):.3f}; y_new*sqrt(rho) vs old err = {maxerr(y_new * rho**0.5, y_old):.1e}")
selu = torch.nn.functional.selu
print(
    "  the uniform factor 1/sqrt(rho) can be absorbed downstream only through a positively"
    f" homogeneous op: |selu(c y) - c selu(y)| max = {maxerr(selu(y_old / rho**0.5), selu(y_old) / rho**0.5):.3f},"
    f" relu: {maxerr(torch.relu(y_old / rho**0.5), torch.relu(y_old) / rho**0.5):.1e}"
)

header("M2  sum-form RMSNorm y = g~ x / sqrt(sum x^2 + eps~): invariant with no change")
x = torch.randn(16, 9)
gt, et = torch.randn(9), 1e-2


def sum_rms(t, gain, eps_sum):
    return gain * t / torch.sqrt(t.pow(2).sum(-1, keepdim=True) + eps_sum)


ext = torch.cat([x, torch.zeros(16, 5)], -1)
print(f"  err = {maxerr(sum_rms(ext, torch.cat([gt, torch.ones(5)]), et)[:, :9], sum_rms(x, gt, et)):.1e}")
print(f"  equals torch RMSNorm with g=g~/sqrt(N), eps=eps~/N: err = {maxerr(sum_rms(x, gt, et), rms(x, 1, gt / 9**0.5, et / 9)):.1e}")
