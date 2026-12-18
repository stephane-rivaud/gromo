"""Probe 1: after a V3 (D') install, are the new rows and BN gain/bias trainable leaf
parameters with the right values, do gradients reach them, does the graph of s leak,
and do dtypes stay consistent (float64 model with float32 default dtype; float32 model)?"""

import sys

import torch

from common import first_norm, linear_block, variant

torch.set_printoptions(precision=6)


def run(label: str, model_dtype: torch.dtype, default_dtype: torch.dtype) -> None:
    torch.set_default_dtype(default_dtype)
    with variant("V3"):
        mid = torch.nn.Sequential(GrowingBatchNorm1d(2), torch.nn.ReLU())
        block, x = linear_block(mid)
        block = block.to(model_dtype)
        x = x.to(model_dtype)
        norm = first_norm(block)
        ext = block.first_layer.extended_output_layer
        unit_w, unit_b = ext.weight.detach().clone(), ext.bias.detach().clone()
        moments = block.first_layer._extension_moments
        s = 0.7
        block.set_scaling_factor(s)
        print(f"[{label}] output_extension_scaling dtype={block.first_layer.output_extension_scaling.dtype}"
              f" model weight dtype={block.first_layer.weight.dtype} moments source={moments['source']}")
        block.apply_change()
        block.delete_update()
        w = block.first_layer.layer.weight
        b = block.first_layer.layer.bias
        print(f"[{label}] rows: is Parameter={isinstance(w, torch.nn.Parameter)} leaf={w.is_leaf} "
              f"requires_grad={w.requires_grad} dtype={w.dtype}; new rows == unit ext: "
              f"{torch.equal(w[2:].detach(), unit_w.to(w.dtype))}, bias {torch.equal(b[2:].detach(), unit_b.to(b.dtype))}")
        expected_gain = s * torch.sqrt(moments["var"] + norm.eps)
        expected_bias = s * moments["mean"]
        print(f"[{label}] BN weight Parameter={isinstance(norm.weight, torch.nn.Parameter)} leaf={norm.weight.is_leaf} "
              f"requires_grad={norm.weight.requires_grad} dtype={norm.weight.dtype}; bias dtype={norm.bias.dtype}; "
              f"running_mean dtype={norm.running_mean.dtype}")
        print(f"[{label}] new gain max|err|={(norm.weight[2:].detach().double() - expected_gain).abs().max().item():.3e} "
              f"new bias max|err|={(norm.bias[2:].detach().double() - expected_bias).abs().max().item():.3e} "
              f"running_mean err={(norm.running_mean[2:].double() - moments['mean']).abs().max().item():.3e} "
              f"running_var err={(norm.running_var[2:].double() - moments['var']).abs().max().item():.3e}")
        print(f"[{label}] output_extension_scaling.grad before backward: {block.first_layer.output_extension_scaling.grad}")
        block.train()
        block.zero_grad()
        y = block(x)
        (y ** 2).sum().backward()
        print(f"[{label}] grad norms: new rows {w.grad[2:].norm().item():.3e}, new BN gain "
              f"{norm.weight.grad[2:].norm().item():.3e}, new BN bias {norm.bias.grad[2:].norm().item():.3e}")
        print(f"[{label}] output_extension_scaling.grad after backward: "
              f"{block.first_layer.output_extension_scaling.grad}")
        names = {n for n, _ in block.named_parameters()}
        print(f"[{label}] BN params registered: {sorted(n for n in names if 'post_layer_function' in n)}")


from gromo.modules.growing_normalisation import GrowingBatchNorm1d  # noqa: E402

run("float64 model, float64 default", torch.float64, torch.float64)
run("float64 model, float32 default", torch.float64, torch.float32)
run("float32 model, float32 default", torch.float32, torch.float32)
