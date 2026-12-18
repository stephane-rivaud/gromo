"""d_model growth through a residual stream: Pre-LN / Pre-RMS (note's claim) and Post-LN / Post-RMS probes."""
import math
import torch
import torch.nn.functional as F
from vcommon import ln_last, rms_last, maxabs

torch.manual_seed(21)
B, din, d, dff, L, k, eps = 32, 5, 8, 12, 3, 3, 1e-3


def make_params():
    P = {"E": torch.randn(d, din), "Eb": torch.randn(d), "blocks": [], "Uf": torch.randn(4, d)}
    for _ in range(L):
        P["blocks"].append({
            "g": torch.rand(d) + 0.5, "bb": 0.1 * torch.randn(d),
            "Win": torch.randn(dff, d) / math.sqrt(d), "bin": torch.randn(dff) * 0.1,
            "Wout": torch.randn(d, dff) / math.sqrt(dff), "bout": torch.randn(d) * 0.1,
        })
    P["gf"] = torch.rand(d) + 0.5; P["bf"] = 0.1 * torch.randn(d)
    return P


def norm(h, kind, eps_, g, bb):
    if kind == "ln":
        return ln_last(h, 1, eps_, g, bb)
    return rms_last(h, 1, eps_, g)


def forward(P, X, kind, post, eps_):
    h = X @ P["E"].T + P["Eb"]
    for blk in P["blocks"]:
        if post:
            u = h
            h = norm(h + (F.gelu(u @ blk["Win"].T + blk["bin"]) @ blk["Wout"].T + blk["bout"]), kind, eps_, blk["g"], blk["bb"])
        else:
            u = norm(h, kind, eps_, blk["g"], blk["bb"])
            h = h + F.gelu(u @ blk["Win"].T + blk["bin"]) @ blk["Wout"].T + blk["bout"]
    return norm(h, kind, eps_, P["gf"], P["bf"]) @ P["Uf"].T


def grow(P, kind, rho):
    """Neutral construction: writers give mean rows (LN) or zero rows (RMS); norms get sqrt(rho) gains."""
    def newrows(Wm, bv):
        if kind == "ln":
            return torch.cat([Wm, Wm.mean(0, keepdim=True).repeat(k, 1)]), torch.cat([bv, bv.mean().repeat(k)])
        return torch.cat([Wm, torch.zeros(k, Wm.shape[1])]), torch.cat([bv, torch.zeros(k)])
    Q = {"blocks": []}
    Q["E"], Q["Eb"] = newrows(P["E"], P["Eb"])
    for blk in P["blocks"]:
        nb = {}
        nb["g"] = torch.cat([blk["g"] * math.sqrt(rho), torch.rand(k) + 0.5])
        nb["bb"] = torch.cat([blk["bb"], torch.zeros(k)])
        nb["Win"] = torch.cat([blk["Win"], torch.randn(dff, k)], 1)  # read-in columns arbitrary
        nb["bin"] = blk["bin"]
        nb["Wout"], nb["bout"] = newrows(blk["Wout"], blk["bout"])
        Q["blocks"].append(nb)
    Q["gf"] = torch.cat([P["gf"] * math.sqrt(rho), torch.rand(k) + 0.5]); Q["bf"] = torch.cat([P["bf"], torch.zeros(k)])
    Q["Uf"] = torch.cat([P["Uf"], torch.randn(4, k)], 1)
    return Q


X = torch.randn(B, din)
rho = d / (d + k)
for post in [False, True]:
    for kind in ["ln", "rms"]:
        P = make_params()
        before = forward(P, X, kind, post, eps)
        after = forward(grow(P, kind, rho), X, kind, post, eps * rho)
        print(f"  {'Post' if post else 'Pre'}-{kind.upper()}: max |after - before| = {maxabs(after, before):.2e}")

# Post-LN with uniform gains: is it exact then?
P = make_params()
for blk in P["blocks"]:
    blk["g"] = torch.full((d,), 1.3)
before = forward(P, X, "ln", True, eps)
after = forward(grow(P, "ln", rho), X, "ln", True, eps * rho)
print(f"  Post-LN with uniform gains: {maxabs(after, before):.2e}")
# Post-LN, nonuniform gains: diagnose -- mean over old coordinates of the LN output is input-dependent
P = make_params()
y = ln_last(torch.randn(B, d), 1, eps, P["blocks"][0]["g"], P["blocks"][0]["bb"])
print(f"  Post-LN diagnosis: per-token mean of LN output (old coords) varies with input: std {y.mean(1).std().item():.3f}; new coords output b_new constant")

print("== sum-form LN g~ (x-mu)/sqrt(sum (x-mu)^2 + eps~) is invariant to appended mean channels")
x = torch.randn(10, 6) + 1
gt = torch.randn(6)
sf = lambda z, nn: gt * (z[:, :6] - z.mean(1, keepdim=True)) / torch.sqrt(((z - z.mean(1, keepdim=True)) ** 2).sum(1, keepdim=True) + 6 * eps)
xg = torch.cat([x, x.mean(1, keepdim=True).repeat(1, 4)], 1)
print(f"  {maxabs(sf(x, 6), sf(xg, 10)):.2e}; equals standard LN with g~/sqrt(n), eps~/n: {maxabs(sf(x,6), ln_last(x,1,eps, gt/math.sqrt(6))*1):.2e}")

print("== Post-LN: uniform gains AND new LN bias = mean of old LN biases")
P = make_params()
for blk in P["blocks"]:
    blk["g"] = torch.full((d,), 1.3)
before = forward(P, X, "ln", True, eps)
Q = grow(P, "ln", rho)
for nb, blk in zip(Q["blocks"], P["blocks"]):
    nb["bb"] = torch.cat([blk["bb"], blk["bb"].mean().repeat(k)])
print(f"  uniform g, b_new = mean(b_old): {maxabs(forward(Q, X, 'ln', True, eps*rho), before):.2e}")
P = make_params()
before = forward(P, X, "ln", True, eps)
Q = grow(P, "ln", rho)
for nb, blk in zip(Q["blocks"], P["blocks"]):
    nb["bb"] = torch.cat([blk["bb"], blk["bb"].mean().repeat(k)])
print(f"  non-uniform g, b_new = mean(b_old): {maxabs(forward(Q, X, 'ln', True, eps*rho), before):.2e}")

print("== Post-LN/RMS with zero read-in columns (the MLP reads the raw stream in Post-norm)")
for gains in ["uniform", "random"]:
    for kind in ["ln", "rms"]:
        P = make_params()
        if gains == "uniform":
            for blk in P["blocks"]:
                blk["g"] = torch.full((d,), 1.3)
        before = forward(P, X, kind, True, eps)
        Q = grow(P, kind, rho)
        for nb, blk in zip(Q["blocks"], P["blocks"]):
            nb["Win"][:, d:] = 0.0
            if kind == "ln":
                nb["bb"] = torch.cat([blk["bb"], blk["bb"].mean().repeat(k)])
        print(f"  Post-{kind.upper()} {gains} gains, zero read-in, b_new=mean(b_old): {maxabs(forward(Q, X, kind, True, eps*rho), before):.2e}")
