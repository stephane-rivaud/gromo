"""Container-level checks: ResNet (hidden 2 and 0) and VGG with GrowingBatchNorm.

Usage: python check_containers.py <gromo src> <out.json> [float64|float32] [section ...]
Sections: grid (scored vs installed, buffers, amplitude, s=0), optim (one SGD / Adam
step after install), twice (two growth events in a row). Default: all.

Setup (own re-implementation, loosely following the evidence description):
96 random inputs, 4 classes from a fixed random teacher, CE loss, 3 epochs of SGD
(lr 0.05, batch 32, train mode), gromo compute_statistics (eval), 2 new neurons,
select_update(0).
"""

import copy
import json
import sys
import warnings

import torch
import torch.nn as nn

sys.path.insert(0, sys.argv[1])
sys.path.insert(0, "/private/tmp/claude-1188235592/s/874500987710/scratchpad/bn-proto/verify-indep")
DTYPE = {"float64": torch.float64, "float32": torch.float32}[
    sys.argv[3] if len(sys.argv) > 3 else "float64"
]
SECTIONS = sys.argv[4:] or ["grid", "optim", "twice"]
torch.set_default_dtype(DTYPE)
torch.set_num_threads(1)
import vlib  # noqa: E402
from gromo.containers.growing_container import GrowingContainer  # noqa: E402
from gromo.containers.resnet import init_full_resnet_structure  # noqa: E402
from gromo.containers.vgg import init_full_vgg_structure  # noqa: E402
from gromo.utils.training_utils import compute_statistics  # noqa: E402

vlib.banner()
warnings.simplefilter("ignore")

BN = {"default": None, "nostats": {"track_running_stats": False}, "noaffine": {"affine": False}}
VARIANTS = ["baseline", "V1", "V2", "V3"] if vlib.IS_PATCHED else ["base"]
CE = nn.CrossEntropyLoss()


def build(model_name, bn_name, seed=0, normalization="batch"):
    torch.manual_seed(seed)
    if model_name.startswith("resnet"):
        hidden = (0, 0) if model_name == "resnet0" else (2, 2)
        model = init_full_resnet_structure(
            input_shape=(3, 8, 8), out_features=4, number_of_blocks_per_stage=1,
            hidden_channels=hidden, inplanes=4, nb_stages=2,
            normalization=normalization, normalization_kwargs=BN[bn_name],
        )
        in_shape = (3, 8, 8)
    else:
        model = init_full_vgg_structure(
            input_shape=(3, 16, 16), out_features=4, nb_stages=2,
            number_of_conv_per_stage=(2, 2), hidden_channels=(4, 8), reduction_factor=0.5,
            number_of_fc_layers=2, fc_layer_width=16, dropout=0.0,
            normalization=normalization, normalization_kwargs=BN[bn_name],
        )
        in_shape = (3, 16, 16)
    model = model.to(DTYPE)
    x, y = vlib.make_data(seed, 96, in_shape, 4, classes=True)
    batches = [(x[i : i + 32], y[i : i + 32]) for i in range(0, 96, 32)]
    return model, batches


def train_epochs(model, batches, epochs, lr=0.05):
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for xb, yb in batches:
            opt.zero_grad()
            CE(model(xb), yb).backward()
            opt.step()


def compute_candidate(model, batches):
    if not model._growing_layers:
        model.set_growing_layers(index=0)
    compute_statistics(model, batches, loss_function=nn.CrossEntropyLoss(reduction="sum"))
    model.compute_optimal_updates(maximum_added_neurons=2)
    model.reset_computation()
    model.select_update(0)


def prepare(model_name, bn_name, seed=0, normalization="batch"):
    model, batches = build(model_name, bn_name, seed, normalization)
    train_epochs(model, batches, 3)
    compute_candidate(model, batches)
    return model, batches


def grown_parts(model):
    layer = model.currently_updated_layer
    gm = layer.second_layer if isinstance(layer, GrowingContainer) else layer
    prev = gm.previous_module
    if isinstance(layer, GrowingContainer):
        INPUT_SOURCE[id(prev)] = layer
    f = prev.post_layer_function
    norm = f[0] if isinstance(f, nn.Sequential) and len(f) else f
    norm = norm if isinstance(norm, nn.modules.batchnorm._BatchNorm) else None
    return gm, prev, norm


def restore(model, snap):
    for k_, v_ in snap.items():
        mod, buf = k_.rsplit(".", 1)
        getattr(model.get_submodule(mod), buf).copy_(v_)


def loss_over(model, batches, mode, extended=False):
    """Average CE over batches; train-mode passes restore all BN buffers afterwards."""
    snap = vlib.bn_buffer_snapshot(model)
    model.train(mode == "train")
    tot, outs = 0.0, []
    with torch.no_grad():
        for xb, yb in batches:
            out = model.extended_forward(xb) if extended else model(xb)
            out = out[0] if isinstance(out, tuple) else out
            outs.append(out)
            tot += CE(out, yb).item() * xb.shape[0]
    changes = vlib.buffer_changes(snap, vlib.bn_buffer_snapshot(model))
    restore(model, snap)
    return tot / sum(b[0].shape[0] for b in batches), torch.cat(outs), changes


INPUT_SOURCE = {}  # id(prev) -> block containing prev as first layer


class InputCapture:
    """Records the input of the grown module ``prev`` (list per forward).

    For a block, the block's pre_activation output is hooked (a block with 0 hidden
    channels never calls its first layer); otherwise a pre-hook on ``prev``.
    """

    def __init__(self, module):
        self.values = []
        src = INPUT_SOURCE.get(id(module))
        if src is not None:  # src is the block: recompute its pre_activation on its input
            def hook(m, a):
                with torch.no_grad():
                    self.values.append(m.pre_activation(a[0]).detach().clone())
            self.h = src.register_forward_pre_hook(hook)
        else:
            self.h = module.register_forward_pre_hook(lambda m, a: self.values.append(a[0].detach().clone()))

    def remove(self):
        self.h.remove()


def unit_moments_by_data_pass(model, batches, prev, ext, mode):
    cap = InputCapture(prev)
    loss_over(model, batches, mode)
    cap.remove()
    with torch.no_grad():
        z = torch.cat([ext(v) for v in cap.values])
    return vlib.per_channel_moments(z)


def amplitude_installed(model, batches, prev, norm, c_old, ext, s, mode):
    """rms(new BN out) / rms(s * z_unit) per channel, z_unit from the candidate rows."""
    cap_in = InputCapture(prev)
    new_outs = []
    h = norm.register_forward_hook(lambda m, a, o: new_outs.append(o[:, c_old:].detach().clone()))
    loss_over(model, batches, mode)
    h.remove()
    cap_in.remove()
    with torch.no_grad():
        target = torch.cat([s * ext(v) for v in cap_in.values])
        new = torch.cat(new_outs)
    return dict(
        rms_ratio=(vlib.rms(new) / vlib.rms(target)).tolist(),
        rel_err=((new - target).norm() / target.norm()).item(),
    )


# ---------------------------------------------------------------- grid section
def grid_case(model_name, bn_name, variant, s):
    vlib.set_variant(None if variant == "base" else variant)
    model, batches = prepare(model_name, bn_name)
    gm, prev, norm = grown_parts(model)
    c_old = prev.out_channels
    ext = copy.deepcopy(prev.extended_output_layer)
    rec = dict(model=model_name, bn=bn_name, variant=variant, s=s, c_old=c_old,
               k=ext.out_channels)
    mom = getattr(prev, "_extension_moments", None)
    if isinstance(mom, dict):
        rec["moments_source"] = mom["source"]
        rec["moments_mean"] = mom["mean"].tolist()
        rec["moments_var"] = mom["var"].tolist()
    for mode in ("eval", "train"):
        m, v = unit_moments_by_data_pass(model, batches, prev, ext, mode)
        rec[f"datapass_{mode}_mean"] = m.tolist()
        rec[f"datapass_{mode}_var"] = v.tolist()
    pre = {m: loss_over(model, batches, m) for m in ("eval", "train")}
    model.set_scaling_factor(s)
    scored = {m: loss_over(model, batches, m, extended=True) for m in ("eval", "train")}
    model.apply_change()
    installed = {m: loss_over(model, batches, m) for m in ("eval", "train")}
    for m in ("eval", "train"):
        rec[f"pre_{m}"] = pre[m][0]
        rec[f"scored_{m}"] = scored[m][0]
        rec[f"installed_{m}"] = installed[m][0]
        rec[f"out_diff_{m}"] = (scored[m][1] - installed[m][1]).abs().max().item()
        rec[f"scoring_buffer_changes_{m}"] = scored[m][2]
        if s == 0:
            rec[f"s0_scored_minus_pre_{m}"] = (scored[m][1] - pre[m][1]).abs().max().item()
            rec[f"s0_installed_minus_pre_{m}"] = (installed[m][1] - pre[m][1]).abs().max().item()
        if s != 0 and norm is not None:
            rec[f"amp_{m}"] = amplitude_installed(model, batches, prev, norm, c_old, ext, s, m)
    return rec


# --------------------------------------------------------------- optim section
def optim_case(model_name, bn_name, variant, s, opt_name):
    vlib.set_variant(None if variant == "base" else variant)
    model, batches = prepare(model_name, bn_name)
    gm, prev, norm = grown_parts(model)
    c_old = prev.out_channels
    ext = copy.deepcopy(prev.extended_output_layer)
    model.set_scaling_factor(s)
    model.apply_change()
    held_out = batches[1:]  # amplitude measured on batches not used for the step
    rec = dict(model=model_name, bn=bn_name, variant=variant, s=s, opt=opt_name)
    rec["before_train"] = amplitude_installed(model, held_out, prev, norm, c_old, ext, s, "train")
    rec["before_eval"] = amplitude_installed(model, held_out, prev, norm, c_old, ext, s, "eval")
    opt = (torch.optim.SGD(model.parameters(), lr=0.05) if opt_name == "sgd"
           else torch.optim.Adam(model.parameters(), lr=1e-3))
    model.train()
    xb, yb = batches[0]
    opt.zero_grad()
    CE(model(xb), yb).backward()
    if norm.affine:
        rec["gain_before"] = norm.weight[c_old:].tolist()
        rec["gain_grad"] = norm.weight.grad[c_old:].tolist()
    opt.step()
    if norm.affine:
        rec["gain_after"] = norm.weight[c_old:].tolist()
    rec["after_train"] = amplitude_installed(model, held_out, prev, norm, c_old, ext, s, "train")
    rec["after_eval"] = amplitude_installed(model, held_out, prev, norm, c_old, ext, s, "eval")
    return rec


# --------------------------------------------------------------- twice section
def twice_case(model_name, bn_name, variant, s):
    vlib.set_variant(None if variant == "base" else variant)
    model, batches = prepare(model_name, bn_name)
    out = dict(model=model_name, bn=bn_name, variant=variant, s=s, events=[])
    for event in range(2):
        gm, prev, norm = grown_parts(model)
        c_old = prev.out_channels
        ext = copy.deepcopy(prev.extended_output_layer)
        rec = dict(event=event, c_old=c_old, grown=gm.name)
        mom = getattr(prev, "_extension_moments", None)
        if isinstance(mom, dict):
            rec["moments_source"] = mom["source"]
            rec["moments_mean"] = mom["mean"].tolist()
            rec["moments_var"] = mom["var"].tolist()
        m_, v_ = unit_moments_by_data_pass(model, batches, prev, ext, "eval")
        rec["datapass_eval_mean"], rec["datapass_eval_var"] = m_.tolist(), v_.tolist()
        model.set_scaling_factor(s)
        sc = {m: loss_over(model, batches, m, extended=True) for m in ("eval", "train")}
        old_new_params = None
        if norm is not None and norm.affine and event == 1:
            old_new_params = norm.weight.detach().clone()
        model.apply_change()
        rec["moments_after_apply"] = repr(getattr(prev, "_extension_moments", "absent"))
        rec["prev_extended_output_layer_after_apply"] = repr(prev.extended_output_layer)
        ins = {m: loss_over(model, batches, m) for m in ("eval", "train")}
        for m in ("eval", "train"):
            rec[f"scored_{m}"], rec[f"installed_{m}"] = sc[m][0], ins[m][0]
            rec[f"out_diff_{m}"] = (sc[m][1] - ins[m][1]).abs().max().item()
        if norm is not None:
            rec["norm_num_features"] = norm.num_features
            if old_new_params is not None:
                rec["old_channels_gain_unchanged"] = bool(
                    torch.equal(norm.weight[:c_old].detach(), old_new_params)
                )
        rec["amp_train"] = amplitude_installed(model, batches, prev, norm, c_old, ext, s, "train") if norm is not None else None
        out["events"].append(rec)
        if event == 0:
            train_epochs(model, batches, 1)
            compute_candidate(model, batches)
    return out


def main():
    out_path = sys.argv[2]
    result = {"meta": {"gromo": vlib.gromo.__file__, "dtype": str(DTYPE)}}
    if "grid" in SECTIONS:
        recs = []
        for model_name in ("resnet", "resnet0", "vgg"):
            for bn_name in BN:
                for variant in VARIANTS:
                    for s in (0.0, 1e-4, 0.03, 1.0, 3.0):
                        try:
                            recs.append(grid_case(model_name, bn_name, variant, s))
                        except Exception as e:
                            recs.append(dict(model=model_name, bn=bn_name, variant=variant, s=s, error=repr(e)[:400]))
        result["grid"] = recs
    if "optim" in SECTIONS:
        recs = []
        for model_name in ("resnet", "vgg"):
            for bn_name in ("default", "nostats"):
                for variant in VARIANTS:
                    for s in (1e-4, 0.03, 1.0):
                        for opt_name in ("sgd", "adam"):
                            try:
                                recs.append(optim_case(model_name, bn_name, variant, s, opt_name))
                            except Exception as e:
                                recs.append(dict(model=model_name, bn=bn_name, variant=variant, s=s, opt=opt_name, error=repr(e)[:400]))
        result["optim"] = recs
    if "twice" in SECTIONS:
        recs = []
        for model_name in ("resnet", "resnet0", "vgg"):
            for variant in VARIANTS:
                try:
                    recs.append(twice_case(model_name, "default", variant, 1.0))
                except Exception as e:
                    import traceback
                    recs.append(dict(model=model_name, variant=variant, error=traceback.format_exc()[-800:]))
        result["twice"] = recs
    with open(out_path, "w") as f:
        json.dump(result, f, indent=1)
    for sec in ("grid", "optim", "twice"):
        if sec in result:
            print(sec, len(result[sec]), "errors", sum("error" in r for r in result[sec]))


if __name__ == "__main__":
    main()
