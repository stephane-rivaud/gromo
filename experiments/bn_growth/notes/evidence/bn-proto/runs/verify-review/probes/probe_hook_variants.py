"""Probe 7: does the moments hook (GrowingModule.__setattr__ on extended_output_layer) run under
every variant, including baseline? And does sub-selection with zeros give zeroed channels a gain
of s*sqrt(eps) under V3? float64, CPU."""
import warnings

import torch

from common import installed, linear_block, variant, first_norm
from gromo.modules.growing_normalisation import GrowingBatchNorm1d

torch.set_default_dtype(torch.float64)
warnings.simplefilter("ignore")
for v in ("baseline", "V1", "V2", "V3"):
    with variant(v):
        block, _ = linear_block(torch.nn.Sequential(GrowingBatchNorm1d(2), torch.nn.ReLU()))
        m = block.first_layer._extension_moments
        print(f"{v:8s}: _extension_moments computed = {m is not None} (source {m and m['source']})")

with variant("V3"):
    block, x = linear_block(torch.nn.Sequential(GrowingBatchNorm1d(2), torch.nn.ReLU()))
    block.sub_select_optimal_added_parameters(1, zeros_if_not_enough=True)
    print("after sub_select(1, zeros_if_not_enough=True): moments", {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in block.first_layer._extension_moments.items()})
    s = 0.5
    inst = installed(block, s, extension_size=2)
    norm = first_norm(inst)
    print(f"installed at s={s}: new BN gains {norm.weight[2:].tolist()} (s*sqrt(eps) = {s * norm.eps ** 0.5:.6f}), "
          f"new biases {norm.bias[2:].tolist()}, new running_var {norm.running_var[2:].tolist()}")
