"""Misc edge cases on a linear block (V3 unless stated).

Usage: python check_misc.py <gromo src>
 1. GrowingBatchNorm NOT first in the mid activation (Sequential(ReLU, BN)).
 2. momentum=None (cumulative running averages).
 3. negative amplitude s=-0.5.
 4. dtype change after the candidate is computed (model.to(float32)).
 5. Adam / SGD step on a block, amplitude measured on a held-out batch.
"""
import sys, warnings
import torch, torch.nn as nn
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, "/private/tmp/claude-1188235592/s/874500987710/scratchpad/bn-proto/verify-indep")
torch.set_default_dtype(torch.float64)
import vlib
from gromo.containers.growing_block import LinearGrowingBlock
from gromo.modules.growing_normalisation import GrowingBatchNorm1d
vlib.banner()

def custom_block(mid_fn, seed=0):
    torch.manual_seed(seed)
    return LinearGrowingBlock(5, 3, hidden_features=2, mid_activation=mid_fn(), downsample=nn.Linear(5, 3))

def grow(block, x, y):
    block.train(); block.init_computation(); block.zero_grad()
    (((block(x) - y) ** 2).sum() / x.shape[0]).backward(); block.update_computation()
    block.compute_optimal_updates(maximum_added_neurons=2, dtype=torch.float64); block.reset_computation()

def score_install(block, x, s):
    block.set_scaling_factor(s)
    sc = {}
    with torch.no_grad():
        for m in ("eval", "train"):
            block.train(m == "train"); snap = vlib.bn_buffer_snapshot(block)
            sc[m] = block.extended_forward(x)
            for k_, v_ in snap.items():
                mod, buf = k_.rsplit(".", 1); getattr(block.get_submodule(mod), buf).copy_(v_)
    block.apply_change(); block.delete_update()
    d = {}
    with torch.no_grad():
        snap = vlib.bn_buffer_snapshot(block)
        for m in ("eval", "train"):
            block.train(m == "train"); d[m] = (block(x) - sc[m]).abs().max().item()
        for k_, v_ in snap.items():  # undo the train-mode update of running stats
            mod, buf = k_.rsplit(".", 1); getattr(block.get_submodule(mod), buf).copy_(v_)
    return d

x, y = vlib.block_data("linear", 0, 32)
for v in ("baseline", "V1", "V3"):
    vlib.set_variant(v)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        b = custom_block(lambda: nn.Sequential(nn.ReLU(), GrowingBatchNorm1d(2))); grow(b, x, y)
        d = score_install(b, x, 1.0)
    print(f"[1] BN second in Sequential  {v:8s} scored-installed eval {d['eval']:.2e} train {d['train']:.2e} | GROMO warnings {sum('GROMO' in str(i.message) for i in w)}")
for v in ("baseline", "V1", "V2", "V3"):
    vlib.set_variant(v)
    b = custom_block(lambda: nn.Sequential(GrowingBatchNorm1d(2, momentum=None), nn.ReLU())); grow(b, x, y)
    d = score_install(b, x, 1.0)
    print(f"[2] momentum=None            {v:8s} scored-installed eval {d['eval']:.2e} train {d['train']:.2e}")
for v in ("baseline", "V1", "V2", "V3"):
    vlib.set_variant(v)
    b = vlib.prepare_block_growth("linear", 0, 2, True, None, x, y)
    norm = vlib.growing_norm_of_block(b)
    with torch.no_grad():
        z = b.first_layer.extended_output_layer(x).clone()
    d = score_install(b, x, -0.5)
    cap = vlib.NewChannelCapture(norm, 2)
    with torch.no_grad():
        b.eval(); b(x); e_eval = ((cap.value - (-0.5) * z).norm() / (0.5 * z).norm()).item()
        b.train(); b(x); e_train = ((cap.value - (-0.5) * z).norm() / (0.5 * z).norm()).item()
    print(f"[3] s=-0.5                   {v:8s} scored-installed eval {d['eval']:.2e} train {d['train']:.2e} | new channels vs s*z relerr eval {e_eval:.2e} train {e_train:.2e} gain {[round(g, 4) for g in norm.weight[2:].tolist()]}")
for v in (("V1", "V3") if vlib.IS_PATCHED else ("base",)):
    vlib.set_variant(None if v == "base" else v)
    b = vlib.prepare_block_growth("linear", 0, 2, True, None, x, y)
    b = b.to(torch.float32)
    x32 = x.float()
    try:
        d = score_install(b, x32, 1.0)
        print(f"[4] .to(float32) after candidate {v:4s} scored-installed eval {d['eval']:.2e} train {d['train']:.2e} | moments dtype {getattr(b.first_layer, '_extension_moments', None)}")
    except Exception as e:
        print(f"[4] .to(float32) after candidate {v:4s} ERROR {e!r}"[:300])

# 5. optimiser step on the block: amplitude on a held-out batch
xh, yh = vlib.block_data("linear", 1, 32)  # different seed = held-out batch
for opt_name in ("sgd", "adam"):
    for v in ("baseline", "V3"):
        for s in (0.03, 1.0):
            vlib.set_variant(v)
            b = vlib.prepare_block_growth("linear", 0, 2, True, None, x, y)
            norm = vlib.growing_norm_of_block(b)
            ext = b.first_layer.extended_output_layer
            ext_w = ext.weight.detach().clone(); ext_b = ext.bias.detach().clone()
            zf = lambda xx: (xx @ ext_w.T + ext_b)
            b.set_scaling_factor(s); b.apply_change(); b.delete_update()
            cap = vlib.NewChannelCapture(norm, 2)
            def amp():
                with torch.no_grad():
                    b.train(); snap = vlib.bn_buffer_snapshot(b); b(xh)
                    for k_, v_ in snap.items():
                        mod, buf = k_.rsplit(".", 1); getattr(b.get_submodule(mod), buf).copy_(v_)
                    r = (vlib.rms(cap.value) / vlib.rms(s * zf(xh))).tolist()
                return [round(t, 3) for t in r]
            before = amp()
            opt = torch.optim.SGD(b.parameters(), lr=0.05) if opt_name == "sgd" else torch.optim.Adam(b.parameters(), lr=1e-3)
            b.train(); opt.zero_grad(); (((b(x) - y) ** 2).sum() / 32).backward(); opt.step()
            after = amp()
            print(f"[5] {opt_name:4s} {v:8s} s={s:<5} held-out train-mode amplitude before {before} after one step {after}")
