#!/usr/bin/env python
"""Measurement harness: growth through a GrowingBatchNorm, scored vs installed.

One gromo growth step is run on
  * a small ResNet (the #305 evidence setup: 2 stages of 1 block, hidden width 2,
    input 3x8x8, 96 teacher-labelled random inputs, 3 epochs of SGD, 2 new neurons),
  * a small VGG (the #305 evidence setup: cfg [2, 4, M, 4, 8, M], input 3x16x16),
  * a tiny LinearGrowingBlock 5 -> 4 -> 3 with GrowingBatchNorm1d + ReLU (train mode),
for BatchNorm with running statistics (gromo default) and without
(``track_running_stats=False``), over several seeds, in float64 on CPU.

For each amplitude s (a fixed grid, gromo's line search optimum s*, and the
tutorial grid optimum) it records the pre-growth loss, the scored loss
(extended_forward), the installed loss (after apply_change) in eval mode and in
train mode (batch statistics, always on deep copies so running statistics are
never touched), and the RMS of the new channels after the norm divided by s. It
then continues training the model installed at s* for one epoch, next to an
un-grown copy, and logs the per-step training loss.

The gromo code under test is whatever ``import gromo`` resolves to: pass
``--gromo-src <snapshot>/src`` (prepended to sys.path) or set PYTHONPATH. The
resolved ``gromo.__file__`` and a SHA-256 of its sources are written to the JSON.

Usage::

    PYTHONDONTWRITEBYTECODE=1 python bn_growth_harness.py \
        --gromo-src <snapshot>/src --out results.json
"""

from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn


# Populated by load_gromo() once sys.path is set.
GROMO: dict[str, Any] = {}

GRID_DEFAULT = (0.0, 0.03, 0.1, 0.3, 0.5, 1.0, 2.0)
TUTORIAL_GRID = (0.0, 0.1, 0.5, 1.0)
GRID_REQUIRED = (0.0, 0.03, 0.1, 0.3, 1.0)
EVIDENCE_POINTS = (0.5, 2.0)

# Values printed by the #305 evidence scripts on 118be45b
# (gromo.worktrees/fix-strategy-opus/docs/plans/evidence/verify/305/sk_bn_batchstats.out
#  and sk_module_level.out).
EVIDENCE_VALUES = [
    # (model, bn_setting, seed, s, field, expected, decimals)
    ("resnet", "batch_stats", 0, None, "pre_eval", 0.8049644912, 10),
    ("resnet", "batch_stats", 0, 0.5, "scored_eval", 0.8049630801, 10),
    ("resnet", "batch_stats", 0, 0.5, "installed_eval", 0.8048673858, 10),
    ("resnet", "batch_stats", 0, 1.0, "scored_eval", 0.8049588495, 10),
    ("resnet", "batch_stats", 0, 1.0, "installed_eval", 0.8046988614, 10),
    ("resnet", "batch_stats", 0, 2.0, "scored_eval", 0.8049418656, 10),
    ("resnet", "batch_stats", 0, 2.0, "installed_eval", 0.8043565051, 10),
    ("resnet", "batch_stats", 1, None, "pre_eval", 0.8021753849, 10),
    ("resnet", "batch_stats", 1, 1.0, "scored_eval", 0.8021673112, 10),
    ("resnet", "batch_stats", 1, 1.0, "installed_eval", 0.8017223909, 10),
    ("vgg", "batch_stats", 0, None, "pre_eval", 0.3121339321, 10),
    ("vgg", "batch_stats", 0, 1.0, "scored_eval", 0.3121083606, 10),
    ("vgg", "batch_stats", 0, 1.0, "installed_eval", 0.3114152598, 10),
    ("vgg", "batch_stats", 1, None, "pre_eval", 0.1787134578, 10),
    ("vgg", "batch_stats", 1, 1.0, "scored_eval", 0.1787010434, 10),
    ("vgg", "batch_stats", 1, 1.0, "installed_eval", 0.1783532494, 10),
    ("linear_block", "running_stats", 0, None, "pre_train", 1.475829, 6),
    ("linear_block", "running_stats", 0, 0.5, "scored_train", 1.181669, 6),
    ("linear_block", "running_stats", 0, 0.5, "installed_train", 1.174204, 6),
]


# --------------------------------------------------------------------------
# Loading the gromo snapshot under test
# --------------------------------------------------------------------------


def load_gromo(gromo_src: str | None) -> None:
    """Import gromo (from ``gromo_src`` if given) and fill the GROMO namespace.

    Parameters
    ----------
    gromo_src : str | None
        directory containing the ``gromo`` package (``<snapshot>/src``); None
        keeps the normal import resolution (PYTHONPATH).
    """
    if gromo_src is not None:
        sys.path.insert(0, str(Path(gromo_src).resolve()))
    import gromo
    from gromo.containers.growing_block import GrowingBlock, LinearGrowingBlock
    from gromo.containers.resnet import init_full_resnet_structure
    from gromo.containers.vgg import init_full_vgg_structure
    from gromo.modules.growing_module import GrowingModule
    from gromo.modules.growing_normalisation import (
        GrowingBatchNorm,
        GrowingBatchNorm1d,
    )
    from gromo.utils.training_utils import compute_statistics, evaluate_model
    from gromo.utils.utils import line_search

    GROMO.update(
        gromo=gromo,
        GrowingBlock=GrowingBlock,
        LinearGrowingBlock=LinearGrowingBlock,
        init_full_resnet_structure=init_full_resnet_structure,
        init_full_vgg_structure=init_full_vgg_structure,
        GrowingModule=GrowingModule,
        GrowingBatchNorm=GrowingBatchNorm,
        GrowingBatchNorm1d=GrowingBatchNorm1d,
        compute_statistics=compute_statistics,
        evaluate_model=evaluate_model,
        line_search=line_search,
    )


def gromo_source_digest() -> dict[str, Any]:
    """SHA-256 over the sorted ``*.py`` files of the imported gromo package.

    Returns
    -------
    dict[str, Any]
        package path, number of files and hex digest
    """
    package_dir = Path(GROMO["gromo"].__file__).resolve().parent
    digest = hashlib.sha256()
    files = sorted(package_dir.rglob("*.py"))
    for file_path in files:
        digest.update(str(file_path.relative_to(package_dir)).encode())
        digest.update(file_path.read_bytes())
    return {
        "package_dir": str(package_dir),
        "n_files": len(files),
        "sha256": digest.hexdigest(),
    }


# --------------------------------------------------------------------------
# Data, training and small utilities
# --------------------------------------------------------------------------


def make_teacher_data(
    seed: int, shape: tuple[int, int, int], n_samples: int = 96, n_classes: int = 4
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random inputs labelled by a random conv teacher (the #305 evidence data).

    The inputs come from a seeded generator; the teacher is initialised from the
    global RNG, so the call order relative to the model build matters (it is the
    evidence script's order: seed, build model, make data).

    Parameters
    ----------
    seed : int
        seed of the input generator
    shape : tuple[int, int, int]
        input shape (C, H, W)
    n_samples : int
        number of inputs
    n_classes : int
        number of classes

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        inputs (n_samples, C, H, W) and integer labels (n_samples,)
    """
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.randn(n_samples, *shape, generator=generator)
    teacher = nn.Sequential(
        nn.Conv2d(shape[0], 6, 3, padding=1),
        nn.Tanh(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(6, n_classes),
    )
    with torch.no_grad():
        labels = teacher(inputs).argmax(dim=1)
    return inputs, labels


def make_loader(
    inputs: torch.Tensor, targets: torch.Tensor, batch_size: int
) -> torch.utils.data.DataLoader:
    """Deterministic (unshuffled) DataLoader over in-memory tensors."""
    dataset = torch.utils.data.TensorDataset(inputs, targets)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)


def train_sgd(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    loss_function: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    epochs: int,
    learning_rate: float,
) -> list[float]:
    """Plain SGD in train mode; returns the per-step training loss.

    The loss of a step is the train-mode loss of its batch before the update.
    """
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    model.train()
    step_losses: list[float] = []
    for _ in range(epochs):
        for batch_inputs, batch_targets in loader:
            optimizer.zero_grad()
            loss = loss_function(model(batch_inputs), batch_targets)
            loss.backward()
            optimizer.step()
            step_losses.append(float(loss.detach()))
    return step_losses


def detach_stale_tensors(model: nn.Module) -> list[str]:
    """Replace non-leaf tensors cached on modules by detached copies.

    gromo keeps the last ``_pre_activity`` (part of an autograd graph) after
    ``reset_computation``, which makes ``copy.deepcopy`` fail. Detaching it does
    not change any computation.

    Returns
    -------
    list[str]
        ``module.attribute`` names that were detached
    """
    detached: list[str] = []
    for module_name, module in model.named_modules():
        for attribute_name, value in list(vars(module).items()):
            if isinstance(value, torch.Tensor) and not value.is_leaf:
                module.__dict__[attribute_name] = value.detach()
                detached.append(f"{module_name}.{attribute_name}")
    return detached


def ratio_or_none(numerator: float | None, denominator: float | None) -> float | None:
    """numerator / denominator, or None when undefined."""
    if numerator is None or denominator is None or denominator == 0.0:
        return None
    return numerator / denominator


class ChannelMoments:
    """Per-channel first and second moments over batch and spatial positions."""

    def __init__(self) -> None:
        self.sum: torch.Tensor | None = None
        self.sum_squares: torch.Tensor | None = None
        self.count = 0

    def update(self, values: torch.Tensor) -> None:
        """Accumulate a tensor of shape (N, C) or (N, C, *spatial)."""
        values = values.detach().to(torch.float64)
        channels_last = values.transpose(0, 1).reshape(values.shape[1], -1)
        batch_sum = channels_last.sum(dim=1)
        batch_sum_squares = (channels_last**2).sum(dim=1)
        if self.sum is None:
            self.sum, self.sum_squares = batch_sum, batch_sum_squares
        else:
            self.sum = self.sum + batch_sum
            self.sum_squares = self.sum_squares + batch_sum_squares
        self.count += channels_last.shape[1]

    def summary(self) -> dict[str, list[float]] | None:
        """Mean, (population) variance and RMS per channel, or None if empty."""
        if self.sum is None or self.count == 0:
            return None
        mean = self.sum / self.count
        mean_square = self.sum_squares / self.count
        return {
            "mean": mean.tolist(),
            "var": (mean_square - mean**2).clamp_min(0.0).tolist(),
            "rms": mean_square.sqrt().tolist(),
        }


# --------------------------------------------------------------------------
# Forward passes on deep copies, with observation of the grown norm
# --------------------------------------------------------------------------


def predict(model: nn.Module, inputs: torch.Tensor, extended: bool) -> torch.Tensor:
    """Forward or extended forward; returns the prediction tensor."""
    if not extended:
        return model(inputs)
    output = model.extended_forward(inputs)
    if isinstance(output, tuple):
        output = output[0]
    return output


def observed_forward_loss(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    loss_function: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    extended: bool,
    train_mode: bool,
    norm_name: str | None = None,
    old_channels: int | None = None,
) -> tuple[float, dict[str, Any]]:
    """Mean loss of a deep copy of ``model`` in the given mode, without grad.

    The copy keeps the original's running statistics untouched. When
    ``norm_name`` is given, the new channels at the grown norm are observed:
    for the extended forward, the extension entering and leaving the norm's
    ``extended_forward``; for the plain forward, channels ``old_channels:`` of
    the norm's input and output.

    Returns
    -------
    tuple[float, dict[str, Any]]
        sample-weighted mean of the per-batch mean loss (gromo's AverageMeter),
        and the moments ``{"norm_in": ..., "norm_out": ...}`` of the new channels
    """
    model_copy = copy.deepcopy(model)
    model_copy.train(train_mode)
    moments_in, moments_out = ChannelMoments(), ChannelMoments()
    hook_handle = None
    if norm_name is not None:
        norm = model_copy.get_submodule(norm_name)
        if extended:
            original_extended_forward = norm.extended_forward

            def observing_extended_forward(
                main: torch.Tensor | None, extension: torch.Tensor | None,
                *args: Any, **kwargs: Any,
            ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
                # patched copy: forwards the extra arguments of the prototype
                # (extension_scale, extension_moments); norm_in is then the
                # unit-scale extension when extension_scale is given
                if extension is not None:
                    moments_in.update(extension)
                main_out, extension_out = original_extended_forward(
                    main, extension, *args, **kwargs
                )
                if extension_out is not None:
                    moments_out.update(extension_out)
                return main_out, extension_out

            norm.extended_forward = observing_extended_forward
        else:
            assert old_channels is not None

            def observing_hook(
                _module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor
            ) -> None:
                if inputs[0].shape[1] > old_channels:
                    moments_in.update(inputs[0][:, old_channels:])
                    moments_out.update(output[:, old_channels:])

            hook_handle = norm.register_forward_hook(observing_hook)

    weighted_loss_sum, sample_count = 0.0, 0
    with torch.no_grad():
        for batch_inputs, batch_targets in loader:
            prediction = predict(model_copy, batch_inputs, extended)
            batch_loss = float(loss_function(prediction, batch_targets))
            weighted_loss_sum += batch_loss * batch_inputs.shape[0]
            sample_count += batch_inputs.shape[0]
    if hook_handle is not None:
        hook_handle.remove()
    return weighted_loss_sum / sample_count, {
        "norm_in": moments_in.summary(),
        "norm_out": moments_out.summary(),
    }


def raw_unit_new_preactivation(
    base: nn.Module,
    loader: torch.utils.data.DataLoader,
    previous_name: str,
    train_mode: bool,
) -> dict[str, list[float]] | None:
    """Moments of alpha.x (+ b), the unit-scale new pre-activation.

    Computed as ``previous.extended_output_layer(input of previous)`` on a deep
    copy of the model holding the candidate, in the given mode (the input of the
    previous module depends on the mode when there are norms upstream).
    """
    model_copy = copy.deepcopy(base)
    model_copy.train(train_mode)
    previous = model_copy.get_submodule(previous_name)
    moments = ChannelMoments()

    def capture_hook(_module: nn.Module, inputs: tuple[torch.Tensor, ...], _output: Any) -> None:
        moments.update(previous.extended_output_layer(inputs[0]))

    handle = previous.register_forward_hook(capture_hook)
    with torch.no_grad():
        for batch_inputs, _ in loader:
            model_copy(batch_inputs)
    handle.remove()
    return moments.summary()


def locate_growth(container: nn.Module) -> dict[str, Any]:
    """Names of the grown module, its previous module and the grown norm.

    Must be called after ``select_update`` (containers) or on a block.
    """
    growing_module_class = GROMO["GrowingModule"]
    growing_block_class = GROMO["GrowingBlock"]
    if isinstance(container, growing_block_class):
        updated_layer = container
    else:
        updated_layer = container.currently_updated_layer
    grown = (
        updated_layer.second_layer
        if isinstance(updated_layer, growing_block_class)
        else updated_layer
    )
    assert isinstance(grown, growing_module_class)
    previous = grown.previous_module
    assert isinstance(previous, growing_module_class)
    norm = next(
        module
        for module in previous.post_layer_function.modules()
        if isinstance(module, GROMO["GrowingBatchNorm"])
    )
    names = {id(module): name for name, module in container.named_modules()}
    stored_moments = getattr(previous, "_extension_moments", None)
    return {
        "reference_moments": (
            None if stored_moments is None else {
                "mean": stored_moments["mean"].tolist(),
                "var": stored_moments["var"].tolist(),
                "source": stored_moments["source"],
            }
        ),
        "grown_name": names[id(grown)],
        "previous_name": names[id(previous)],
        "norm_name": names[id(norm)],
        "old_channels": int(norm.num_features),
        "new_channels": int(previous.extended_output_layer.weight.shape[0]),
        "previous_extension_has_bias": previous.extended_output_layer.bias is not None,
        "norm_affine": bool(norm.affine),
        "norm_track_running_stats": bool(norm.track_running_stats),
        "first_order_improvement": float(grown.first_order_improvement),
        "eigenvalues_extension": (
            grown.eigenvalues_extension.tolist()
            if grown.eigenvalues_extension is not None
            else None
        ),
    }


# --------------------------------------------------------------------------
# Measurements at one amplitude
# --------------------------------------------------------------------------


def rms_over_s(
    moments: dict[str, Any] | None, amplitude: float
) -> list[float] | None:
    """Per-channel RMS divided by the amplitude (None at s = 0)."""
    if moments is None or amplitude == 0.0:
        return None
    return [value / amplitude for value in moments["rms"]]


def per_channel_ratio(
    values: list[float] | None, reference: dict[str, Any] | None
) -> list[float] | None:
    """Element-wise values / reference RMS."""
    if values is None or reference is None:
        return None
    return [
        value / ref if ref != 0.0 else None
        for value, ref in zip(values, reference["rms"], strict=True)
    ]


def measure_amplitude(
    base: nn.Module,
    amplitude: float,
    tags: list[str],
    loader: torch.utils.data.DataLoader,
    loss_function: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    growth: dict[str, Any],
    pre_losses: dict[str, float],
    raw_unit: dict[str, Any],
    gromo_eval_loss_function: Callable | None,
) -> dict[str, Any]:
    """Scored and installed losses, and new-channel RMS, at amplitude s.

    ``base`` holds the selected candidate and is never modified: the scaling
    factor is set on a deep copy, which is then installed with apply_change.
    """
    candidate = copy.deepcopy(base)
    candidate.set_scaling_factor(amplitude)
    norm_name, old_channels = growth["norm_name"], growth["old_channels"]

    scored_eval, scored_eval_moments = observed_forward_loss(
        candidate, loader, loss_function, extended=True, train_mode=False,
        norm_name=norm_name,
    )
    scored_train, scored_train_moments = observed_forward_loss(
        candidate, loader, loss_function, extended=True, train_mode=True,
        norm_name=norm_name,
    )
    record: dict[str, Any] = {"s": amplitude, "tags": tags}
    if gromo_eval_loss_function is not None:
        gromo_scored, _ = GROMO["evaluate_model"](
            copy.deepcopy(candidate), loader, gromo_eval_loss_function,
            use_extended_model=True,
        )
        record["scored_eval_gromo_evaluate_model"] = gromo_scored

    candidate.apply_change()
    installed_eval, installed_eval_moments = observed_forward_loss(
        candidate, loader, loss_function, extended=False, train_mode=False,
        norm_name=norm_name, old_channels=old_channels,
    )
    installed_train, installed_train_moments = observed_forward_loss(
        candidate, loader, loss_function, extended=False, train_mode=True,
        norm_name=norm_name, old_channels=old_channels,
    )
    if gromo_eval_loss_function is not None:
        gromo_installed, _ = GROMO["evaluate_model"](
            copy.deepcopy(candidate), loader, gromo_eval_loss_function
        )
        record["installed_eval_gromo_evaluate_model"] = gromo_installed

    record.update(
        scored_eval=scored_eval,
        scored_train=scored_train,
        installed_eval=installed_eval,
        installed_train=installed_train,
        gap_eval=installed_eval - scored_eval,
        gap_train=installed_train - scored_train,
        scored_gain_eval=pre_losses["eval"] - scored_eval,
        installed_gain_eval=pre_losses["eval"] - installed_eval,
        scored_gain_train=pre_losses["train"] - scored_train,
        installed_gain_train=pre_losses["train"] - installed_train,
    )
    record["gap_over_scored_gain_eval"] = ratio_or_none(
        abs(record["gap_eval"]), abs(record["scored_gain_eval"])
    )
    record["gap_over_scored_gain_train"] = ratio_or_none(
        abs(record["gap_train"]), abs(record["scored_gain_train"])
    )

    observations = {
        "scored_eval": (scored_eval_moments, raw_unit["eval"]),
        "scored_train": (scored_train_moments, raw_unit["train"]),
        "installed_eval": (installed_eval_moments, raw_unit["eval"]),
        "installed_train": (installed_train_moments, raw_unit["train"]),
    }
    record["new_channel_rms_after_norm_over_s"] = {}
    record["new_channel_rms_after_norm_over_s_relative_to_raw"] = {}
    record["new_channel_moments"] = {}
    for key, (moments, reference) in observations.items():
        out_over_s = rms_over_s(moments["norm_out"], amplitude)
        record["new_channel_rms_after_norm_over_s"][key] = out_over_s
        record["new_channel_rms_after_norm_over_s_relative_to_raw"][key] = (
            per_channel_ratio(out_over_s, reference)
        )
        record["new_channel_moments"][key] = moments
    return record


# --------------------------------------------------------------------------
# Model builders
# --------------------------------------------------------------------------


def norm_kwargs(bn_setting: str) -> dict[str, Any] | None:
    """gromo normalization_kwargs for a BN setting name."""
    if bn_setting == "running_stats":
        return None
    if bn_setting == "batch_stats":
        return {"track_running_stats": False}
    raise ValueError(f"unknown bn setting {bn_setting!r}")


def build_resnet(bn_setting: str) -> nn.Module:
    """The #305 evidence ResNet: 2 stages x 1 block, hidden width 2, 3x8x8."""
    return GROMO["init_full_resnet_structure"](
        input_shape=(3, 8, 8),
        out_features=4,
        number_of_blocks_per_stage=1,
        hidden_channels=(2, 2),
        inplanes=4,
        nb_stages=2,
        normalization="batch",
        normalization_kwargs=norm_kwargs(bn_setting),
        device=torch.device("cpu"),
    )


def build_vgg(bn_setting: str) -> nn.Module:
    """The #305 evidence VGG: cfg [2, 4, M, 4, 8, M], 2 FC layers, 3x16x16."""
    return GROMO["init_full_vgg_structure"](
        input_shape=(3, 16, 16),
        out_features=4,
        nb_stages=2,
        number_of_conv_per_stage=(2, 2),
        hidden_channels=(4, 8),
        reduction_factor=0.5,
        normalization="batch",
        normalization_kwargs=norm_kwargs(bn_setting),
        number_of_fc_layers=2,
        fc_layer_width=16,
        dropout=0.0,
        device=torch.device("cpu"),
    )


CONTAINER_SPECS: dict[str, dict[str, Any]] = {
    "resnet": {
        "build": build_resnet,
        "input_shape": (3, 8, 8),
        "config": "init_full_resnet_structure(input_shape=(3,8,8), out_features=4, "
        "number_of_blocks_per_stage=1, hidden_channels=(2,2), inplanes=4, "
        "nb_stages=2, normalization='batch', use_preactivation=True)",
    },
    "vgg": {
        "build": build_vgg,
        "input_shape": (3, 16, 16),
        "config": "init_full_vgg_structure(input_shape=(3,16,16), out_features=4, "
        "nb_stages=2, number_of_conv_per_stage=(2,2), hidden_channels=(4,8), "
        "reduction_factor=0.5, normalization='batch', number_of_fc_layers=2, "
        "fc_layer_width=16, dropout=0.0)",
    },
}


# --------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------


def line_search_amplitude(
    cost_function: Callable[[float], float],
) -> dict[str, Any]:
    """gromo.utils.utils.line_search on a scored-loss function, with history."""
    history_amplitudes, history_losses = GROMO["line_search"](
        cost_function, return_history=True
    )
    best_index = min(range(len(history_losses)), key=history_losses.__getitem__)
    return {
        "s_star": float(history_amplitudes[best_index]),
        "scored_at_s_star": float(history_losses[best_index]),
        "n_evaluations": len(history_losses),
        "max_amplitude_tried": float(max(history_amplitudes)),
    }


def amplitude_schedule(
    grid: list[float], s_star_line_search: float | None, s_star_tutorial: float
) -> list[tuple[float, list[str]]]:
    """Amplitudes to measure with their tags (grid / evidence / s* kinds)."""
    tags_by_amplitude: dict[float, list[str]] = {}
    for amplitude in grid:
        tag = "evidence_point" if amplitude in EVIDENCE_POINTS else "grid"
        tags_by_amplitude.setdefault(float(amplitude), []).append(tag)
    if s_star_line_search is not None:
        tags_by_amplitude.setdefault(float(s_star_line_search), []).append(
            "s_star_line_search"
        )
    tags_by_amplitude.setdefault(float(s_star_tutorial), []).append(
        "s_star_tutorial_grid"
    )
    return sorted(tags_by_amplitude.items())


def continuation(
    grown: nn.Module,
    ungrown: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    loss_function: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    batch_size: int,
    learning_rate: float,
    n_logged_steps: int,
) -> dict[str, Any]:
    """One epoch of SGD after growth, for the grown model and an un-grown copy."""
    loader = make_loader(inputs, targets, batch_size)
    full_loader = make_loader(inputs, targets, inputs.shape[0])
    result: dict[str, Any] = {
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "optimizer": "SGD (fresh, no momentum)",
        "steps_per_epoch": len(loader),
        "n_logged_steps": n_logged_steps,
    }
    for label, model in (("grown", grown), ("ungrown", ungrown)):
        model_copy = copy.deepcopy(model)
        eval_before, _ = observed_forward_loss(
            model_copy, full_loader, loss_function, extended=False, train_mode=False
        )
        step_losses = train_sgd(
            model_copy, loader, loss_function, epochs=1, learning_rate=learning_rate
        )
        eval_after, _ = observed_forward_loss(
            model_copy, full_loader, loss_function, extended=False, train_mode=False
        )
        result[label] = {
            "step_losses": step_losses,
            "first_steps": step_losses[:n_logged_steps],
            "eval_loss_full_data_before": eval_before,
            "eval_loss_full_data_after_epoch": eval_after,
        }
    result["step_loss_difference_grown_minus_ungrown"] = [
        grown_loss - ungrown_loss
        for grown_loss, ungrown_loss in zip(
            result["grown"]["step_losses"], result["ungrown"]["step_losses"], strict=True
        )
    ]
    return result


def run_container_case(
    model_kind: str, bn_setting: str, seed: int, args: argparse.Namespace
) -> dict[str, Any]:
    """One growth step on a ResNet or VGG container (gromo's own pipeline).

    Pipeline (as the #305 evidence script and the container tutorial):
    train 3 epochs in train mode; ``set_growing_layers(index=0)`` when no layer
    is scheduled (ResNet); ``compute_statistics`` (eval mode, summed CE);
    ``compute_optimal_updates(maximum_added_neurons=k)``;
    ``reset_computation``; ``select_update(0)``; scoring with
    ``evaluate_model(use_extended_model=True)`` (eval mode); ``apply_change``.
    """
    spec = CONTAINER_SPECS[model_kind]
    started = time.perf_counter()
    torch.manual_seed(seed)
    model = spec["build"](bn_setting)
    inputs, targets = make_teacher_data(seed, spec["input_shape"])
    loader = make_loader(inputs, targets, args.batch_size)
    mean_ce = nn.CrossEntropyLoss(reduction="mean")
    sum_ce = nn.CrossEntropyLoss(reduction="sum")
    training_losses = train_sgd(model, loader, mean_ce, args.epochs, args.lr)

    layer_index = 0
    if len(model._growing_layers) == 0:  # ResNet schedules no layer by default
        model.set_growing_layers(index=layer_index)
    pre_eval_gromo, _ = GROMO["evaluate_model"](model, loader, mean_ce)
    ungrown = copy.deepcopy(model)
    GROMO["compute_statistics"](model, loader, loss_function=sum_ce)
    update_kwargs: dict[str, Any] = {"maximum_added_neurons": args.new_neurons}
    if args.solver_dtype != "default":
        update_kwargs["dtype"] = getattr(torch, args.solver_dtype)
    model.compute_optimal_updates(**update_kwargs)
    model.reset_computation()
    model.select_update(layer_index)
    detached = detach_stale_tensors(model)
    base = model
    growth = locate_growth(base)

    pre_eval, _ = observed_forward_loss(ungrown, loader, mean_ce, False, False)
    pre_train, _ = observed_forward_loss(ungrown, loader, mean_ce, False, True)
    pre_losses = {"eval": pre_eval, "train": pre_train}
    raw_unit = {
        "eval": raw_unit_new_preactivation(base, loader, growth["previous_name"], False),
        "train": raw_unit_new_preactivation(base, loader, growth["previous_name"], True),
    }

    def scored_eval_gromo(amplitude: float) -> float:
        candidate = copy.deepcopy(base)
        candidate.set_scaling_factor(float(amplitude))
        loss, _ = GROMO["evaluate_model"](
            candidate, loader, mean_ce, use_extended_model=True
        )
        return loss

    line_search = line_search_amplitude(scored_eval_gromo) if args.line_search else None
    tutorial_scores = [scored_eval_gromo(amplitude) for amplitude in TUTORIAL_GRID]
    tutorial_best = min(range(len(TUTORIAL_GRID)), key=tutorial_scores.__getitem__)
    tutorial = {
        "grid": list(TUTORIAL_GRID),
        "scored_eval": tutorial_scores,
        "s_star": TUTORIAL_GRID[tutorial_best],
    }

    amplitudes = [
        measure_amplitude(
            base, amplitude, tags, loader, mean_ce, growth, pre_losses, raw_unit,
            gromo_eval_loss_function=mean_ce,
        )
        for amplitude, tags in amplitude_schedule(
            args.grid,
            line_search["s_star"] if line_search else None,
            tutorial["s_star"],
        )
    ]

    continuations = {}
    continuation_amplitudes = {"s_star_tutorial_grid": tutorial["s_star"]}
    if line_search is not None:
        continuation_amplitudes["s_star_line_search"] = line_search["s_star"]
    for label, amplitude in continuation_amplitudes.items():
        grown = copy.deepcopy(base)
        grown.set_scaling_factor(amplitude)
        grown.apply_change()
        continuations[label] = {"s": amplitude} | continuation(
            grown, ungrown, inputs, targets, mean_ce, args.continue_batch_size,
            args.lr, args.continue_logged_steps,
        )

    return {
        "model": model_kind,
        "bn_setting": bn_setting,
        "seed": seed,
        "config": spec["config"],
        "data": {
            "n_samples": int(inputs.shape[0]),
            "input_shape": list(spec["input_shape"]),
            "labels": "argmax of a random Conv-Tanh-Pool-Linear teacher, 4 classes",
            "batch_size": args.batch_size,
        },
        "training": {
            "epochs": args.epochs,
            "optimizer": f"SGD lr={args.lr}",
            "loss": "CrossEntropy",
            "step_losses": training_losses,
        },
        "growth_pipeline": {
            "statistics_mode": "eval (compute_statistics)",
            "scoring_mode": "eval (evaluate_model use_extended_model=True)",
            "compute_optimal_updates_kwargs": {
                key: str(value) for key, value in update_kwargs.items()
            },
            "layer_index": layer_index,
            "detached_stale_tensors": detached,
        },
        "growth": growth,
        "pre_growth": {
            "eval": pre_eval,
            "train": pre_train,
            "eval_gromo_evaluate_model": pre_eval_gromo,
        },
        "raw_unit_new_preactivation": raw_unit,
        "line_search": line_search,
        "tutorial_grid": tutorial,
        "amplitudes": amplitudes,
        "continuation": continuations,
        "duration_s": time.perf_counter() - started,
    }


def run_linear_block_case(
    bn_setting: str, seed: int, args: argparse.Namespace
) -> dict[str, Any]:
    """Tiny LinearGrowingBlock 5 -> 4 -> 3 with GrowingBatchNorm1d(4) + ReLU.

    The #305 module-level evidence setup (sk_module_level.py, train mode):
    64 random inputs, random targets, MSE; statistics, scoring and installing
    all in train mode (full batch of 64). Eval-mode numbers are also recorded.
    """
    started = time.perf_counter()
    torch.manual_seed(seed)
    track_running_stats = bn_setting == "running_stats"
    norm = GROMO["GrowingBatchNorm1d"](4, track_running_stats=track_running_stats)
    block = GROMO["LinearGrowingBlock"](
        in_features=5,
        out_features=3,
        hidden_features=4,
        mid_activation=nn.Sequential(norm, nn.ReLU()),
        downsample=nn.Linear(5, 3),
        device=torch.device("cpu"),
    )
    inputs = torch.randn(64, 5)
    targets = torch.randn(64, 3)
    loader = make_loader(inputs, targets, 64)
    mean_mse = nn.MSELoss(reduction="mean")

    ungrown = copy.deepcopy(block)
    block.train(True)
    block.init_computation()
    block.zero_grad()
    loss = ((block(inputs) - targets) ** 2).sum()
    loss.backward()
    block.update_computation()
    update_kwargs: dict[str, Any] = {"maximum_added_neurons": args.new_neurons}
    if args.solver_dtype != "default":
        update_kwargs["dtype"] = getattr(torch, args.solver_dtype)
    block.compute_optimal_updates(**update_kwargs)
    block.reset_computation()
    detached = detach_stale_tensors(block)
    # the statistics forward updated the running statistics of the base block;
    # the un-grown copy gets the same state for comparable eval numbers
    ungrown.load_state_dict(block.state_dict(), strict=False)
    base = block
    growth = locate_growth(base)

    pre_eval, _ = observed_forward_loss(ungrown, loader, mean_mse, False, False)
    pre_train, _ = observed_forward_loss(ungrown, loader, mean_mse, False, True)
    pre_losses = {"eval": pre_eval, "train": pre_train}
    raw_unit = {
        "eval": raw_unit_new_preactivation(base, loader, growth["previous_name"], False),
        "train": raw_unit_new_preactivation(base, loader, growth["previous_name"], True),
    }

    def scored_train(amplitude: float) -> float:
        candidate = copy.deepcopy(base)
        candidate.set_scaling_factor(float(amplitude))
        loss_value, _ = observed_forward_loss(candidate, loader, mean_mse, True, True)
        return loss_value

    line_search = line_search_amplitude(scored_train) if args.line_search else None
    tutorial_scores = [scored_train(amplitude) for amplitude in TUTORIAL_GRID]
    tutorial_best = min(range(len(TUTORIAL_GRID)), key=tutorial_scores.__getitem__)
    tutorial = {
        "grid": list(TUTORIAL_GRID),
        "scored_train": tutorial_scores,
        "s_star": TUTORIAL_GRID[tutorial_best],
    }

    amplitudes = [
        measure_amplitude(
            base, amplitude, tags, loader, mean_mse, growth, pre_losses, raw_unit,
            gromo_eval_loss_function=None,
        )
        for amplitude, tags in amplitude_schedule(
            args.grid,
            line_search["s_star"] if line_search else None,
            tutorial["s_star"],
        )
    ]

    continuations = {}
    continuation_amplitudes = {"s_star_tutorial_grid": tutorial["s_star"]}
    if line_search is not None:
        continuation_amplitudes["s_star_line_search"] = line_search["s_star"]
    for label, amplitude in continuation_amplitudes.items():
        grown = copy.deepcopy(base)
        grown.set_scaling_factor(amplitude)
        grown.apply_change()
        continuations[label] = {"s": amplitude} | continuation(
            grown, ungrown, inputs, targets, mean_mse, args.block_continue_batch_size,
            args.lr, args.continue_logged_steps,
        )

    return {
        "model": "linear_block",
        "bn_setting": bn_setting,
        "seed": seed,
        "config": "LinearGrowingBlock(in_features=5, out_features=3, hidden_features=4, "
        "mid_activation=Sequential(GrowingBatchNorm1d(4), ReLU()), "
        "downsample=nn.Linear(5, 3)); no pre-training",
        "data": {"n_samples": 64, "inputs": "randn(64, 5)", "targets": "randn(64, 3)",
                 "batch_size": 64},
        "growth_pipeline": {
            "statistics_mode": "train (one full-batch forward/backward, summed MSE)",
            "scoring_mode": "train (extended_forward; line search on train-mode scored loss)",
            "compute_optimal_updates_kwargs": {
                key: str(value) for key, value in update_kwargs.items()
            },
            "detached_stale_tensors": detached,
        },
        "growth": growth,
        "pre_growth": pre_losses,
        "raw_unit_new_preactivation": raw_unit,
        "line_search": line_search,
        "tutorial_grid": tutorial,
        "amplitudes": amplitudes,
        "continuation": continuations,
        "duration_s": time.perf_counter() - started,
    }


# --------------------------------------------------------------------------
# Evidence check and summary
# --------------------------------------------------------------------------


def find_value(
    runs: list[dict[str, Any]], model: str, bn_setting: str, seed: int,
    amplitude: float | None, field: str,
) -> float | None:
    """Look up a recorded value (pre-growth when amplitude is None)."""
    for run in runs:
        if (run["model"], run["bn_setting"], run["seed"]) != (model, bn_setting, seed):
            continue
        if amplitude is None:
            return run["pre_growth"][field.removeprefix("pre_")]
        for record in run["amplitudes"]:
            if record["s"] == amplitude:
                return record[field]
    return None


def evidence_check(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare with the values printed by the #305 evidence scripts."""
    rows = []
    for model, bn_setting, seed, amplitude, field, expected, decimals in EVIDENCE_VALUES:
        got = find_value(runs, model, bn_setting, seed, amplitude, field)
        rows.append({
            "model": model, "bn_setting": bn_setting, "seed": seed, "s": amplitude,
            "field": field, "expected": expected, "got": got,
            # None: the case was not part of this run
            "match_to_printed_decimals": (
                None if got is None else round(got, decimals) == round(expected, decimals)
            ),
            "abs_diff": None if got is None else abs(got - expected),
        })
    return rows


def self_checks(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Internal consistency checks of the measurements (no gromo assumption).

    Returns
    -------
    dict[str, Any]
        max |own loop - gromo evaluate_model| (eval mode, containers), max
        |s=0 losses - pre-growth| per mode, and max |pre eval - pre train| under
        batch statistics (where BN eval and train mode coincide)
    """
    own_vs_gromo = 0.0
    amplitude_zero = {"scored_eval": 0.0, "scored_train": 0.0,
                      "installed_eval": 0.0, "installed_train": 0.0}
    batch_stats_eval_vs_train = 0.0
    for run in runs:
        if "eval_gromo_evaluate_model" in run["pre_growth"]:
            own_vs_gromo = max(own_vs_gromo, abs(
                run["pre_growth"]["eval"] - run["pre_growth"]["eval_gromo_evaluate_model"]
            ))
        if run["bn_setting"] == "batch_stats":
            batch_stats_eval_vs_train = max(batch_stats_eval_vs_train, abs(
                run["pre_growth"]["eval"] - run["pre_growth"]["train"]
            ))
        for record in run["amplitudes"]:
            for own_key, gromo_key in (
                ("scored_eval", "scored_eval_gromo_evaluate_model"),
                ("installed_eval", "installed_eval_gromo_evaluate_model"),
            ):
                if gromo_key in record:
                    own_vs_gromo = max(own_vs_gromo, abs(record[own_key] - record[gromo_key]))
            if record["s"] == 0.0:
                for key in amplitude_zero:
                    mode = key.split("_")[1]
                    amplitude_zero[key] = max(
                        amplitude_zero[key], abs(record[key] - run["pre_growth"][mode])
                    )
    return {
        "max_abs_own_loop_minus_gromo_evaluate_model": own_vs_gromo,
        "max_abs_s0_minus_pre_growth": amplitude_zero,
        "max_abs_pre_eval_minus_pre_train_under_batch_stats": batch_stats_eval_vs_train,
    }


def format_number(value: Any, width: int = 13, digits: int = 10) -> str:
    """Fixed-width number formatting with None support."""
    if value is None:
        return "-".rjust(width)
    if isinstance(value, float) and (math.isinf(value) or math.isnan(value)):
        return str(value).rjust(width)
    return f"{value:.{digits}f}".rjust(width)


def print_summary(runs: list[dict[str, Any]]) -> None:
    """Human-readable table of the main numbers."""
    for run in runs:
        header = (
            f"\n== {run['model']} bn={run['bn_setting']} seed={run['seed']} "
            f"(C_old={run['growth']['old_channels']}, k={run['growth']['new_channels']}) "
            f"pre eval={run['pre_growth']['eval']:.10f} train={run['pre_growth']['train']:.10f}"
        )
        if run["line_search"]:
            header += (
                f"  s*_ls={run['line_search']['s_star']:.4g}"
                f" ({run['line_search']['n_evaluations']} evals)"
            )
        header += f"  s*_tut={run['tutorial_grid']['s_star']}"
        raw_eval = run["raw_unit_new_preactivation"]["eval"]
        if raw_eval is not None:
            header += "  raw unit rms (eval) " + " ".join(f"{v:.3g}" for v in raw_eval["rms"])
        print(header)
        print(
            "        s  scored_eval   inst_eval    gap/gain_e  scored_train  "
            "inst_train  gap/gain_t  rms/s rel raw [sc_e inst_e | sc_t inst_t]  tags"
        )
        for record in run["amplitudes"]:
            relative = record["new_channel_rms_after_norm_over_s_relative_to_raw"]

            def mean_of(values: list[float] | None) -> str:
                if values is None:
                    return "   -  "
                return f"{sum(values) / len(values):6.3f}"

            print(
                f"{record['s']:9.4g} {format_number(record['scored_eval'], 12, 8)} "
                f"{format_number(record['installed_eval'], 12, 8)} "
                f"{format_number(record['gap_over_scored_gain_eval'], 11, 2)} "
                f"{format_number(record['scored_train'], 12, 8)} "
                f"{format_number(record['installed_train'], 12, 8)} "
                f"{format_number(record['gap_over_scored_gain_train'], 11, 2)}  "
                f"[{mean_of(relative['scored_eval'])} {mean_of(relative['installed_eval'])} | "
                f"{mean_of(relative['scored_train'])} {mean_of(relative['installed_train'])}]"
                f"  {','.join(record['tags'])}"
            )
        for label, cont in run["continuation"].items():
            grown_steps = " ".join(f"{v:.4f}" for v in cont["grown"]["first_steps"])
            ungrown_steps = " ".join(f"{v:.4f}" for v in cont["ungrown"]["first_steps"])
            print(f"   continuation from {label} (s={cont['s']:.4g}):")
            print(f"     grown  : {grown_steps}")
            print(f"     ungrown: {ungrown_steps}")


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gromo-src", default=None,
                        help="<snapshot>/src to import gromo from (else PYTHONPATH)")
    parser.add_argument("--out", required=True, help="results JSON path")
    parser.add_argument("--models", nargs="+", default=["resnet", "vgg", "linear_block"],
                        choices=["resnet", "vgg", "linear_block"])
    parser.add_argument("--bn-settings", nargs="+",
                        default=["running_stats", "batch_stats"],
                        choices=["running_stats", "batch_stats"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--grid", nargs="+", type=float, default=list(GRID_DEFAULT))
    parser.add_argument("--no-line-search", dest="line_search", action="store_false",
                        help="skip gromo.utils.utils.line_search (s*)")
    parser.add_argument("--solver-dtype", default="default",
                        choices=["default", "float32", "float64"],
                        help="dtype passed to compute_optimal_updates "
                        "(default: gromo's default, float32, as in the evidence)")
    parser.add_argument("--new-neurons", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--continue-batch-size", type=int, default=8,
                        help="containers: 96 / 8 = 12 steps in the continuation epoch")
    parser.add_argument("--block-continue-batch-size", type=int, default=4,
                        help="linear block: 64 / 4 = 16 steps in the continuation epoch")
    parser.add_argument("--continue-logged-steps", type=int, default=10)
    parser.add_argument("--threads", type=int, default=1)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run every requested case and write the JSON results."""
    args = parse_args(argv)
    load_gromo(args.gromo_src)
    print("gromo.__file__ =", GROMO["gromo"].__file__, flush=True)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(args.threads)
    for amplitude in GRID_REQUIRED:
        if amplitude not in args.grid:
            print(f"warning: required grid point {amplitude} not in --grid")

    started = time.perf_counter()
    runs: list[dict[str, Any]] = []
    for model_kind in args.models:
        for bn_setting in args.bn_settings:
            for seed in args.seeds:
                print(f"running {model_kind} {bn_setting} seed={seed}", flush=True)
                if model_kind == "linear_block":
                    runs.append(run_linear_block_case(bn_setting, seed, args))
                else:
                    runs.append(run_container_case(model_kind, bn_setting, seed, args))

    results = {
        "meta": {
            "harness": str(Path(__file__).resolve()),
            "argv": sys.argv,
            "gromo_file": GROMO["gromo"].__file__,
            "GROMO_BN_GROWTH": __import__("os").environ.get("GROMO_BN_GROWTH"),
            "gromo_source": gromo_source_digest(),
            "torch_version": torch.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "default_dtype": str(torch.get_default_dtype()),
            "device": "cpu",
            "threads": args.threads,
            "date": datetime.datetime.now(datetime.timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
            "duration_s": time.perf_counter() - started,
            "settings": {
                key: value for key, value in vars(args).items() if key != "out"
            },
            "notes": [
                "Deep copies are used for every train-mode forward, so running "
                "statistics of the measured model are never updated.",
                "rms/s: per-channel RMS (over batch and spatial positions, full "
                "data) of the new channels leaving the grown norm, divided by s. "
                "'relative_to_raw' divides it by the RMS of the unit-scale new "
                "pre-activation alpha.x(+b) computed in the same mode; 1 means "
                "the amplitude s reaches the next layer intact.",
                "Scored new-channel moments are observed by wrapping the norm's "
                "extended_forward on the copy; installed ones by a forward hook "
                "on the norm (channels C_old:).",
            ],
        },
        "evidence_check": evidence_check(runs),
        "self_checks": self_checks(runs),
        "runs": runs,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=1))
    print_summary(runs)
    print("\nevidence check:")
    for row in results["evidence_check"]:
        print(
            f"  {row['model']:<12} {row['bn_setting']:<13} seed={row['seed']} "
            f"s={row['s']} {row['field']:<15} expected={row['expected']} "
            f"got={format_number(row['got'], 13, 10)} match={row['match_to_printed_decimals']}"
        )
    print("\nself checks:", json.dumps(results["self_checks"]))
    print(f"\nwrote {out_path.resolve()} in {results['meta']['duration_s']:.1f} s")


if __name__ == "__main__":
    main()
