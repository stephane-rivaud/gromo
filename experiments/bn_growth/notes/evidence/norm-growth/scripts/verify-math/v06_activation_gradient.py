"""What does gromo's activation_gradient do with a norm in the post-layer Sequential? (118be45b archive)"""
import warnings
import torch
import gromo
from gromo.modules.growing_normalisation import GrowingLayerNorm, GrowingGroupNorm, GrowingBatchNorm1d
from gromo.modules.linear_growing_module import LinearGrowingModule
from gromo.utils.utils import *  # noqa
print("gromo:", gromo.__file__)
from gromo.modules import growing_module as gm
print("GRADIENT_COMPUTATION_EPSILON =", getattr(gm, "GRADIENT_COMPUTATION_EPSILON", None))
print("SELU 0+ entry:", {k.__name__: v for k, v in gm.known_activations_zero_plus_gradient.items()} if hasattr(gm, "known_activations_zero_plus_gradient") else None)
for name, norm in [("BN1d", GrowingBatchNorm1d(4)), ("LN(4) affine", GrowingLayerNorm(4)), ("LN(4) non-affine", GrowingLayerNorm(4, elementwise_affine=False))]:
    l1 = LinearGrowingModule(5, 4, post_layer_function=torch.nn.Sequential(norm, torch.nn.SELU()), name="l1")
    l2 = LinearGrowingModule(4, 3, previous_module=l1, name="l2"); l1.next_module = l2
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            print(f"  {name}: activation_gradient = {l2.activation_gradient.item():.6f}; warnings: {[str(x.message)[:60] for x in w]}")
        except Exception as e:
            print(f"  {name}: raised {type(e).__name__}: {str(e)[:100]}")
