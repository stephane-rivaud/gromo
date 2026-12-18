"""Module-level checks on growing blocks (linear, restricted conv, full conv).

Usage: python check_block.py <gromo src> <out.json> [float64|float32]

For each (kind, hidden, bias, bn setting, variant, s) a fresh block is prepared
(statistics in train mode on batch X), then:
  * scored loss/output (extended_forward) in eval and train mode, with every BN
    buffer checked before/after scoring,
  * installed loss/output (apply_change) in eval then train mode,
  * new-channel BN output vs s * z_unit (z_unit = unit-scale new pre-activation
    computed from the candidate rows before install),
  * s = 0 exactness against the pre-growth output.
"""

import itertools
import json
import sys
import warnings

import torch

sys.path.insert(0, sys.argv[1])
sys.path.insert(0, "/private/tmp/claude-1188235592/s/874500987710/scratchpad/bn-proto/verify-indep")
DTYPE = {"float64": torch.float64, "float32": torch.float32}[
    sys.argv[3] if len(sys.argv) > 3 else "float64"
]
torch.set_default_dtype(DTYPE)
torch.set_num_threads(1)
import vlib  # noqa: E402

vlib.banner()
warnings.simplefilter("ignore")

BN_SETTINGS = {
    "default": {},
    "nostats": {"track_running_stats": False},
    "noaffine": {"affine": False},
}
S_GRID = [0.0, 1e-4, 0.1, 1.0, 3.0]
VARIANTS = ["baseline", "V1", "V2", "V3"] if vlib.IS_PATCHED else ["base"]


def restore_buffers(model, snap):
    """Copy a bn_buffer_snapshot back into the model."""
    for k_, v_ in snap.items():
        mod, buf = k_.rsplit(".", 1)
        getattr(model.get_submodule(mod) if mod else model, buf).copy_(v_)


def unit_extension(block, x):
    """Unit-scale new pre-activation of the candidate rows."""
    with torch.no_grad():
        return block.first_layer.extended_output_layer(block.pre_activation(x)).clone()


def run_case(kind, hidden, bias, bn_name, variant, s, n_stats=32, n_eval=None):
    vlib.set_variant(None if variant == "base" else variant)
    x, y = vlib.block_data(kind, 0, n_stats)
    block = vlib.prepare_block_growth(kind, 0, hidden, bias, BN_SETTINGS[bn_name], x, y)
    xe, ye = (x, y) if n_eval is None else (x[:n_eval], y[:n_eval])
    norm = vlib.growing_norm_of_block(block)
    c_old = hidden
    rec = dict(kind=kind, hidden=hidden, bias=bias, bn=bn_name, variant=variant, s=s,
               n_eval=xe.shape[0], dtype=str(DTYPE))
    moments = getattr(block.first_layer, "_extension_moments", None)
    rec["moment_source"] = moments["source"] if isinstance(moments, dict) else None
    with torch.no_grad():
        block.eval()
        pre_eval = block(xe)
        block.train()
        snap = vlib.bn_buffer_snapshot(block)
        pre_train = block(xe)
        restore_buffers(block, snap)  # train forward updated stats
    z_unit = unit_extension(block, xe)
    block.set_scaling_factor(s)
    scored, changes = {}, {}
    with torch.no_grad():
        for mode in ("eval", "train"):
            block.train(mode == "train")
            before = vlib.bn_buffer_snapshot(block)
            out = block.extended_forward(xe)
            changes[mode] = vlib.buffer_changes(before, vlib.bn_buffer_snapshot(block))
            scored[mode] = out
            restore_buffers(block, before)  # isolate: baseline/V2 update stats in train
    rec["scoring_buffer_changes"] = {m: {k: v for k, v in c.items()} for m, c in changes.items()}
    k_new = block.second_layer.extended_input_layer.weight.shape[1]
    block.apply_change()
    block.delete_update()
    cap = vlib.NewChannelCapture(norm, c_old) if norm is not None else None
    installed, amp = {}, {}
    with torch.no_grad():
        for mode in ("eval", "train"):
            block.train(mode == "train")
            installed[mode] = block(xe)
            if cap is not None and s != 0:
                new_out = cap.value
                target = s * z_unit
                amp[mode] = dict(
                    rel_err_vs_s_z=((new_out - target).norm() / target.norm()).item(),
                    rms_ratio=(vlib.rms(new_out) / vlib.rms(target)).tolist(),
                )
    if cap is not None:
        cap.remove()
    rec["k_new"] = k_new
    for mode in ("eval", "train"):
        pre = pre_eval if mode == "eval" else pre_train
        rec[f"pre_{mode}"] = vlib.mse(pre, ye)
        rec[f"scored_{mode}"] = vlib.mse(scored[mode], ye)
        rec[f"installed_{mode}"] = vlib.mse(installed[mode], ye)
        rec[f"maxdiff_out_{mode}"] = (scored[mode] - installed[mode]).abs().max().item()
        rec[f"gap_{mode}"] = rec[f"installed_{mode}"] - rec[f"scored_{mode}"]
        if s == 0:
            rec[f"s0_scored_vs_pre_{mode}"] = (scored[mode] - pre).abs().max().item()
            rec[f"s0_installed_vs_pre_{mode}"] = (installed[mode] - pre).abs().max().item()
    rec["amplitude"] = amp
    if norm is not None and norm.affine:
        rec["installed_new_gain"] = norm.weight[c_old:].tolist()
        rec["installed_new_bias"] = norm.bias[c_old:].tolist()
    if norm is not None and norm.track_running_stats:
        rec["installed_new_rm"] = norm.running_mean[c_old:].tolist()
        rec["installed_new_rv"] = norm.running_var[c_old:].tolist()
    return rec


def main():
    out_path = sys.argv[2]
    records = []
    cases = []
    for kind in ("linear", "conv", "fullconv"):
        for hidden in (0, 2):
            if kind == "fullconv" and hidden == 0:
                continue  # FullConv2d block cannot start from 0 hidden channels (base too)
            for bias, bn_name, variant, s in itertools.product(
                (True, False), BN_SETTINGS, VARIANTS, S_GRID
            ):
                cases.append((kind, hidden, bias, bn_name, variant, s, 32, None))
    # batch size 2 in train mode (statistics from 32 samples, scoring/install on 2)
    for kind, variant, s in itertools.product(("linear", "conv"), VARIANTS, (0.1, 1.0)):
        for bn_name in ("default", "nostats"):
            cases.append((kind, 2, True, bn_name, variant, s, 32, 2))
    for c in cases:
        try:
            records.append(run_case(*c))
        except Exception as e:  # record, do not hide
            records.append(dict(case=list(c), error=repr(e)[:300]))
    with open(out_path, "w") as f:
        json.dump(records, f, indent=1)
    print("cases", len(records), "errors", sum("error" in r for r in records))


if __name__ == "__main__":
    main()
