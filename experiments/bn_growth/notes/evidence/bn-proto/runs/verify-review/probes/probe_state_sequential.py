"""Probe 3: state lifetime of _extension_moments, Sequential post-layer functions with
several modules / non-leading BN, and a GrowingBatchNorm in a MergeGrowingModule
post_merge_function. float64, CPU, GROMO_BN_GROWTH=V3 unless stated."""

import copy
import warnings

import torch

from common import detach_stale, first_norm, installed, linear_block, scored, variant
from gromo.modules.growing_normalisation import GrowingBatchNorm1d
from gromo.modules.linear_growing_module import LinearGrowingModule, LinearMergeGrowingModule

torch.set_default_dtype(torch.float64)
warnings.simplefilter("always")

print("== 3a. moments lifetime")
with variant("V3"):
    block, x = linear_block(torch.nn.Sequential(GrowingBatchNorm1d(2), torch.nn.ReLU()))
    fl = block.first_layer
    print("  after compute_optimal_updates + reset_computation: moments is None:", fl._extension_moments is None,
          "source:", fl._extension_moments and fl._extension_moments["source"])
    b = copy.deepcopy(block)
    b.set_scaling_factor(0.5)
    b.apply_change()
    print("  after apply_change (before delete_update): moments kept:", b.first_layer._extension_moments is not None,
          "extended_output_layer kept:", b.first_layer.extended_output_layer is not None)
    b.delete_update()
    print("  after block.delete_update(): moments None:", b.first_layer._extension_moments is None,
          "extended_output_layer None:", b.first_layer.extended_output_layer is None)
    # second growth cycle on the grown block
    torch.manual_seed(5)
    x2, y2 = torch.randn(32, 5), torch.randn(32, 3)
    b.train(); b.init_computation(); ((b(x2) - y2) ** 2).sum().backward(); b.update_computation()
    b.compute_optimal_updates(maximum_added_neurons=2, dtype=torch.float64)
    m2 = b.first_layer._extension_moments
    b.reset_computation()
    detach_stale(b)
    print("  2nd cycle moments source:", m2 and m2["source"], "shape:", m2 and tuple(m2["mean"].shape))
    for train in (False, True):
        sc = scored(b, x2, 0.3, train)
        inst = installed(b, 0.3); inst.train(train)
        with torch.no_grad():
            print(f"  2nd cycle {'train' if train else 'eval '} max|installed - scored| = {(inst(x2) - sc).abs().max().item():.3e}")
    # state_dict / deepcopy
    print("  '_extension_moments' in state_dict keys:", any("_extension_moments" in k for k in block.state_dict()))

print("== 3b. post-layer Sequential variants (V3): scored vs installed")
cases = {
    "Sequential(BN, ReLU)": lambda: torch.nn.Sequential(GrowingBatchNorm1d(2), torch.nn.ReLU()),
    "Sequential(ReLU, BN) [BN not leading]": lambda: torch.nn.Sequential(torch.nn.ReLU(), GrowingBatchNorm1d(2)),
    "Sequential(BN, ReLU, BN) [two BNs]": lambda: torch.nn.Sequential(GrowingBatchNorm1d(2), torch.nn.ReLU(), GrowingBatchNorm1d(2)),
    "BN alone": lambda: GrowingBatchNorm1d(2),
    "Sequential(BN(affine=False), ReLU)": lambda: torch.nn.Sequential(GrowingBatchNorm1d(2, affine=False), torch.nn.ReLU()),
    "Sequential(BN(track_running_stats=False), ReLU)": lambda: torch.nn.Sequential(GrowingBatchNorm1d(2, track_running_stats=False), torch.nn.ReLU()),
}
for name, make in cases.items():
    with variant("V3"), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        block, x = linear_block(make())
        worst = {}
        for train in (False, True):
            for s in (0.0, 0.4, 2.0):
                sc = scored(block, x, s, train)
                inst = installed(block, s); inst.train(train)
                with torch.no_grad():
                    worst[(train, s)] = (inst(x) - sc).abs().max().item()
        n_warn = sum("GROMO_BN_GROWTH" in str(w.message) for w in caught)
    print(f"  {name}: max gap eval {max(v for (t, _), v in worst.items() if not t):.2e}, "
          f"train {max(v for (t, _), v in worst.items() if t):.2e}; BN-growth warnings {n_warn}")

print("== 3c. GrowingBatchNorm1d in a MergeGrowingModule post_merge_function (V3)")
with variant("V3"), warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    torch.manual_seed(0)
    l1 = LinearGrowingModule(3, 4, use_bias=True, name="l1")
    merge = LinearMergeGrowingModule(in_features=4, post_merge_function=GrowingBatchNorm1d(4), name="m")
    l2 = LinearGrowingModule(4, 2, use_bias=True, name="l2")
    l1.next_module = merge
    merge.set_previous_modules([l1])
    merge.set_next_modules([l2])
    l2.previous_module = merge
    l1.extended_output_layer = torch.nn.Linear(3, 2)
    print("  moments after assigning l1.extended_output_layer:", l1._extension_moments)
    l1.output_extension_scaling = 0.5
    w_ext = l1.extended_output_layer.weight.detach().clone()
    l1._apply_output_changes(extension_size=2)
    bn = merge.post_merge_function
    print("  post-merge BN grown to", bn.num_features, "new weight", bn.weight[4:].tolist(), "new bias", bn.bias[4:].tolist(),
          "new running_var", bn.running_var[4:].tolist())
    print("  l1 new rows == 0.5 * extension:", torch.allclose(l1.weight[4:], 0.5 * w_ext))
    print("  BN-growth warnings:", [str(w.message)[:80] for w in caught if "GROMO_BN_GROWTH" in str(w.message)])
