"""Do in-place rescalings of the candidate rows after the moments are taken break D'?

Usage: python check_stale.py <gromo src>

The reference moments are computed once, when extended_output_layer is assigned.
gromo's public normalize_optimal_updates() (default 'legacy_normalization') and
scale_layer_extension() rescale previous_module.extended_output_layer IN PLACE
(weight.data *= c). We check, per variant, on the statistics batch in train mode
(where V2/V3 are exact without the rescaling):
  * stored moments vs a data pass of the (rescaled) rows,
  * scored vs installed (train and eval),
  * installed new-channel BN output vs s * z_unit (z_unit from the rescaled rows).
"""

import sys
import warnings

import torch

sys.path.insert(0, sys.argv[1])
sys.path.insert(0, "/private/tmp/claude-1188235592/s/874500987710/scratchpad/bn-proto/verify-indep")
torch.set_default_dtype(torch.float64)
import vlib  # noqa: E402

vlib.banner()
warnings.simplefilter("ignore")


def run(kind, variant, how, s=1.0):
    vlib.set_variant(variant)
    x, y = vlib.block_data(kind, 0, 32)
    block = vlib.prepare_block_growth(kind, 0, 2, True, None, x, y)
    prev = block.first_layer
    w_before = prev.extended_output_layer.weight.detach().clone()
    if how == "normalize_optimal_updates":
        block.normalize_optimal_updates()
    elif how == "scale_layer_extension(0.1)":
        block.second_layer.scale_layer_extension(scale=None, scale_output=0.1, scale_input=1.0)
    elif how == "none":
        pass
    c = (prev.extended_output_layer.weight.detach().norm() / w_before.norm()).item()
    mom = prev._extension_moments
    with torch.no_grad():
        z = prev.extended_output_layer(block.pre_activation(x))
    m_dp, v_dp = vlib.per_channel_moments(z)
    block.set_scaling_factor(s)
    scored = {}
    with torch.no_grad():
        for mode in ("eval", "train"):
            block.train(mode == "train")
            snap = vlib.bn_buffer_snapshot(block)
            scored[mode] = block.extended_forward(x)
            for k_, v_ in snap.items():
                mod, buf = k_.rsplit(".", 1)
                getattr(block.get_submodule(mod), buf).copy_(v_)
    norm = vlib.growing_norm_of_block(block)
    block.apply_change()
    block.delete_update()
    cap = vlib.NewChannelCapture(norm, 2)
    res = {}
    with torch.no_grad():
        for mode in ("eval", "train"):
            block.train(mode == "train")
            out = block(x)
            new = cap.value
            res[mode] = (
                vlib.mse(scored[mode], y),
                vlib.mse(out, y),
                (scored[mode] - out).abs().max().item(),
                ((new - s * z).norm() / (s * z).norm()).item(),
                (vlib.rms(new) / vlib.rms(s * z)).tolist(),
            )
    print(
        f"{kind:6s} {variant:8s} {how:28s} row scale c={c:.4f} | stored var {[f'{v:.3e}' for v in mom['var'].tolist()]}"
        f" data-pass var {[f'{v:.3e}' for v in v_dp.tolist()]} | stored mean {[f'{v:.3e}' for v in mom['mean'].tolist()]}"
        f" data-pass mean {[f'{v:.3e}' for v in m_dp.tolist()]}"
    )
    for mode in ("eval", "train"):
        sc, ins, d, rel, ratio = res[mode]
        print(f"        {mode:5s}: scored {sc:.6f} installed {ins:.6f} max|out diff| {d:.2e} | new-channel relerr vs s*z {rel:.2e} rms ratio {[round(r, 4) for r in ratio]}")


for kind in ("linear", "conv"):
    for how in ("none", "normalize_optimal_updates", "scale_layer_extension(0.1)"):
        for variant in ("baseline", "V1", "V2", "V3"):
            run(kind, variant, how)
