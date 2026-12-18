"""Is the previous module's tensor S still usable after reset_computation()? Usage: check_reset.py <src>"""
import sys, warnings
import torch
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, "/private/tmp/claude-1188235592/s/874500987710/scratchpad/bn-proto/verify-indep")
torch.set_default_dtype(torch.float64)
import vlib
vlib.banner(); warnings.simplefilter("ignore")
x, y = vlib.block_data("linear", 0, 32)
b = vlib.build_block("linear", 0, 2, True, None)
b.train(); b.init_computation(); (((b(x) - y) ** 2).sum() / 32).backward(); b.update_computation()
p = b.first_layer
def state(tag):
    try:
        s = p.tensor_s; n = s.samples; v = s() if n > 0 else None
        st = f"tensor_s.samples={n} value={'None' if v is None else tuple(v.shape)}"
    except Exception as e:
        st = f"tensor_s error {e!r}"[:120]
    try:
        inp = p.input; si = f"input {tuple(inp.shape)}"
    except Exception as e:
        si = f"input error {type(e).__name__}"
    print(f"{tag:32s} {st} | {si} | store_input={p.store_input}")
state("after update_computation")
b.compute_optimal_updates(maximum_added_neurons=2, dtype=torch.float64)
state("after compute_optimal_updates")
b.reset_computation()
state("after reset_computation")
b.set_scaling_factor(1.0); b.eval(); b.extended_forward(x)
state("after extended_forward")
