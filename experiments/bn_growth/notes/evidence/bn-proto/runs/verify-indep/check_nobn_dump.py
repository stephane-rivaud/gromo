"""Dump tensors of a full growth step for later bitwise comparison base vs patched.

Usage: python check_nobn_dump.py <gromo src> <out.pt>
(the variant is taken from the environment, GROMO_BN_GROWTH)

Models WITHOUT any GrowingBatchNorm: linear / conv blocks with ReLU, ResNet with
normalization=None and 'group', VGG with normalization=None, GrowingMLP.
Models WITH BN (to compare GROMO_BN_GROWTH=baseline to base): ResNet, VGG, blocks.
For each: scored outputs (eval, train) at s in {0, 1e-4, 0.5, 2}, then install at
s=0.5, outputs (eval, train), every parameter and buffer, and outputs after one
SGD step.
"""

import os
import sys
import warnings

import torch
import torch.nn as nn

sys.path.insert(0, sys.argv[1])
sys.path.insert(0, "/private/tmp/claude-1188235592/s/874500987710/scratchpad/bn-proto/verify-indep")
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
import vlib  # noqa: E402
from gromo.containers.growing_mlp import GrowingMLP  # noqa: E402
from gromo.containers.resnet import init_full_resnet_structure  # noqa: E402
from gromo.containers.vgg import init_full_vgg_structure  # noqa: E402
from gromo.utils.training_utils import compute_statistics  # noqa: E402

vlib.banner()
print("GROMO_BN_GROWTH =", os.environ.get("GROMO_BN_GROWTH"))
warnings.simplefilter("ignore")
CE = nn.CrossEntropyLoss()


def first_out(o):
    return o[0] if isinstance(o, tuple) else o


def container(name):
    torch.manual_seed(0)
    if name.startswith("resnet"):
        norm = {"resnet_none": None, "resnet_group": "group", "resnet_bn": "batch"}[name]
        m = init_full_resnet_structure(
            input_shape=(3, 8, 8), out_features=4, number_of_blocks_per_stage=1,
            hidden_channels=(2, 2), inplanes=4, nb_stages=2, normalization=norm,
        )
        shape = (3, 8, 8)
    elif name.startswith("vgg"):
        norm = {"vgg_none": None, "vgg_bn": "batch"}[name]
        m = init_full_vgg_structure(
            input_shape=(3, 16, 16), out_features=4, nb_stages=2,
            number_of_conv_per_stage=(2, 2), hidden_channels=(4, 8), reduction_factor=0.5,
            number_of_fc_layers=2, fc_layer_width=16, dropout=0.0, normalization=norm,
        )
        shape = (3, 16, 16)
    elif name == "mlp":
        m = GrowingMLP(in_features=6, out_features=4, hidden_size=3, number_hidden_layers=2)
        shape = (6,)
    m = m.to(torch.float64)
    x, y = vlib.make_data(0, 96, shape, 4, classes=True)
    batches = [(x[i : i + 32], y[i : i + 32]) for i in range(0, 96, 32)]
    opt = torch.optim.SGD(m.parameters(), lr=0.05)
    m.train()
    for _ in range(2):
        for xb, yb in batches:
            opt.zero_grad()
            CE(m(xb), yb).backward()
            opt.step()
    if hasattr(m, "set_growing_layers") and not m._growing_layers:
        m.set_growing_layers(index=0)
    compute_statistics(m, batches, loss_function=nn.CrossEntropyLoss(reduction="sum"))
    m.compute_optimal_updates(maximum_added_neurons=2)
    m.reset_computation()
    m.select_update(0)
    return m, x, y, (lambda out, yy: CE(out, yy))


def block(name):
    kind = "linear" if name.startswith("lin") else "conv"
    use_bn = name.endswith("_bn")
    x, y = vlib.block_data(kind, 0, 32)
    b = vlib.prepare_block_growth(kind, 0, 2, True, None, x, y, use_bn=use_bn)
    return b, x, y, (lambda out, yy: ((out - yy) ** 2).sum() / out.shape[0])


def run(name):
    out = {}
    make = block if name.startswith(("lin", "conv")) else container
    for s in (0.0, 1e-4, 0.5, 2.0):
        m, x, y, lf = make(name)
        m.set_scaling_factor(s)
        with torch.no_grad():
            m.eval()
            out[f"scored_eval_{s}"] = first_out(m.extended_forward(x)).clone()
            m.train()
            out[f"scored_train_{s}"] = first_out(m.extended_forward(x)).clone()
    m, x, y, lf = make(name)
    m.set_scaling_factor(0.5)
    m.apply_change()
    with torch.no_grad():
        m.eval()
        out["installed_eval"] = m(x).clone()
        m.train()
        out["installed_train"] = m(x).clone()
    for k, v in m.state_dict().items():
        out[f"state.{k}"] = v.clone()
    opt = torch.optim.SGD(m.parameters(), lr=0.05)
    m.train()
    opt.zero_grad()
    lf(m(x), y).backward()
    opt.step()
    with torch.no_grad():
        m.eval()
        out["after_step_eval"] = m(x).clone()
    return out


names = ["lin_relu", "conv_relu", "resnet_none", "resnet_group", "vgg_none", "mlp",
         "lin_bn", "conv_bn", "resnet_bn", "vgg_bn"]
result = {}
for n in names:
    try:
        result[n] = run(n)
    except Exception as e:
        result[n] = {"error": repr(e)[:300]}
        print(n, "ERROR", repr(e)[:300])
torch.save(result, sys.argv[2])
print("saved", sys.argv[2])
