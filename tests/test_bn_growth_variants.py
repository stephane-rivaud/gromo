"""Growth through a GrowingBatchNorm: honest scoring (E) and identity init (D').

The variant is selected by the environment variable ``GROMO_BN_GROWTH``
(``baseline``, ``V1`` = E, ``V2`` = D', ``V3`` = E + D', the default).
All checks run in float64 on CPU.
"""

import copy
import os
import unittest
import warnings
from unittest import mock

import torch

from gromo.containers.growing_block import Conv2dGrowingBlock, LinearGrowingBlock
from gromo.containers.resnet import init_full_resnet_structure
from gromo.modules.growing_normalisation import (
    BN_GROWTH_ENVIRONMENT_VARIABLE,
    GrowingBatchNorm,
    GrowingBatchNorm1d,
    GrowingBatchNorm2d,
    bn_growth_variant,
)
from gromo.utils.training_utils import compute_statistics


# (name, track_running_stats, train mode for scoring and installed forward)
MODES = (
    ("eval_running_stats", True, False),
    ("train_batch_stats", True, True),
    ("no_running_stats", False, False),
)
AMPLITUDES = (0.0, 0.1, 1.0, 3.0)


def use_variant(variant: str) -> mock._patch:
    """Context manager selecting a GROMO_BN_GROWTH variant."""
    return mock.patch.dict(os.environ, {BN_GROWTH_ENVIRONMENT_VARIABLE: variant})


def detach_stale_tensors(module: torch.nn.Module) -> None:
    """Detach non-leaf tensors cached on modules so that deepcopy works."""
    for sub_module in module.modules():
        for name, value in list(vars(sub_module).items()):
            if isinstance(value, torch.Tensor) and not value.is_leaf:
                sub_module.__dict__[name] = value.detach()


def growing_norm(block: torch.nn.Module) -> GrowingBatchNorm:
    """The GrowingBatchNorm after the block's first layer."""
    return next(
        module
        for module in block.first_layer.post_layer_function.modules()
        if isinstance(module, GrowingBatchNorm)
    )


def prepare_block(
    kind: str,
    hidden: int,
    use_bias: bool = True,
    track_running_stats: bool = True,
    affine: bool = True,
    norm: bool = True,
    seed: int = 0,
) -> tuple[torch.nn.Module, torch.Tensor]:
    """A block with a candidate of 2 new neurons computed on one batch (train mode).

    Returns
    -------
    tuple[torch.nn.Module, torch.Tensor]
        the block holding the candidate (statistics reset) and the batch
    """
    torch.manual_seed(seed)
    if kind == "linear":
        mid = (
            torch.nn.Sequential(
                GrowingBatchNorm1d(
                    hidden, track_running_stats=track_running_stats, affine=affine
                ),
                torch.nn.ReLU(),
            )
            if norm
            else torch.nn.ReLU()
        )
        block = LinearGrowingBlock(
            in_features=5,
            out_features=3,
            hidden_features=hidden,
            mid_activation=mid,
            kwargs_first_layer={"use_bias": use_bias},
            downsample=torch.nn.Linear(5, 3),
        )
        inputs, targets = torch.randn(32, 5), torch.randn(32, 3)
    else:
        mid = (
            torch.nn.Sequential(
                GrowingBatchNorm2d(
                    hidden, track_running_stats=track_running_stats, affine=affine
                ),
                torch.nn.ReLU(),
            )
            if norm
            else torch.nn.ReLU()
        )
        block = Conv2dGrowingBlock(
            in_channels=3,
            out_channels=3,
            kernel_size=3,
            hidden_channels=hidden,
            mid_activation=mid,
            kwargs_first_layer={"use_bias": use_bias, "padding": 1},
            kwargs_second_layer={"padding": 1},
        )
        inputs, targets = torch.randn(8, 3, 6, 6), torch.randn(8, 3, 6, 6)
    block.train()
    block.init_computation()
    ((block(inputs) - targets) ** 2).sum().backward()
    block.update_computation()
    block.compute_optimal_updates(maximum_added_neurons=2, dtype=torch.float64)
    block.reset_computation()
    detach_stale_tensors(block)
    return block, inputs


def scored_output(
    block: torch.nn.Module, inputs: torch.Tensor, amplitude: float, train: bool
) -> torch.Tensor:
    """Extended forward of a copy of the block at amplitude s."""
    candidate = copy.deepcopy(block)
    candidate.set_scaling_factor(amplitude)
    candidate.train(train)
    with torch.no_grad():
        return candidate.extended_forward(inputs)


def installed_block(block: torch.nn.Module, amplitude: float) -> torch.nn.Module:
    """A copy of the block with the candidate installed at amplitude s."""
    candidate = copy.deepcopy(block)
    candidate.set_scaling_factor(amplitude)
    candidate.apply_change()
    return candidate


def installed_output(
    block: torch.nn.Module, inputs: torch.Tensor, amplitude: float, train: bool
) -> torch.Tensor:
    """Forward of a copy of the block with the candidate installed at amplitude s."""
    candidate = installed_block(block, amplitude)
    candidate.train(train)
    with torch.no_grad():
        return candidate(inputs)


class TestBNGrowthVariants(unittest.TestCase):
    """Scored == installed, s = 0, amplitude survival, fallbacks."""

    def setUp(self) -> None:
        self.previous_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        warnings.simplefilter("ignore", UserWarning)

    def tearDown(self) -> None:
        torch.set_default_dtype(self.previous_dtype)
        warnings.resetwarnings()

    def assert_scored_equals_installed(
        self, block: torch.nn.Module, inputs: torch.Tensor, train: bool, label: str
    ) -> None:
        for amplitude in AMPLITUDES:
            scored = scored_output(block, inputs, amplitude, train)
            installed = installed_output(block, inputs, amplitude, train)
            torch.testing.assert_close(
                installed,
                scored,
                rtol=1e-10,
                atol=1e-12,
                msg=f"{label} s={amplitude}",
            )

    def test_default_variant_is_v3(self) -> None:
        """Without the environment variable the patched code uses V3."""
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(bn_growth_variant(), "V3")

    def test_unknown_variant_raises(self) -> None:
        """An unknown variant name is rejected at call time."""
        with use_variant("V4"):
            with self.assertRaises(ValueError):
                bn_growth_variant()

    def test_scored_equals_installed_v3(self) -> None:
        """V3: scored == installed for linear/conv, hidden 0/2, with/without bias,
        in eval mode with running statistics, train mode and without running
        statistics."""
        with use_variant("V3"):
            for kind in ("linear", "conv"):
                for hidden in (0, 2):
                    for use_bias in (True, False):
                        for mode, track, train in MODES:
                            block, inputs = prepare_block(
                                kind, hidden, use_bias, track_running_stats=track
                            )
                            moments = block.first_layer._current_extension_moments()
                            self.assertIsNotNone(moments)
                            self.assert_scored_equals_installed(
                                block,
                                inputs,
                                train,
                                f"{kind} hidden={hidden} bias={use_bias} {mode}",
                            )

    def test_scored_equals_installed_v1(self) -> None:
        """V1 (honest scoring, rows at s): scored == installed in every mode."""
        with use_variant("V1"):
            for kind in ("linear", "conv"):
                for mode, track, train in MODES:
                    block, inputs = prepare_block(kind, 2, track_running_stats=track)
                    self.assert_scored_equals_installed(
                        block, inputs, train, f"{kind} {mode}"
                    )

    def test_scored_equals_installed_v2_eval_running_stats(self) -> None:
        """V2 (pass-through scoring, identity init) is exact in eval mode with
        running statistics, and also on the statistics batch in train mode."""
        with use_variant("V2"):
            for kind in ("linear", "conv"):
                for hidden in (0, 2):
                    block, inputs = prepare_block(kind, hidden)
                    self.assert_scored_equals_installed(
                        block, inputs, False, f"{kind} hidden={hidden} eval"
                    )
                    self.assert_scored_equals_installed(
                        block, inputs, True, f"{kind} hidden={hidden} train"
                    )

    def test_amplitude_zero_is_exact(self) -> None:
        """At s = 0, scored output == pre-growth output exactly, installed to 1e-12."""
        for variant in ("V1", "V2", "V3"):
            with use_variant(variant):
                for kind in ("linear", "conv"):
                    for mode, track, train in MODES:
                        block, inputs = prepare_block(kind, 2, track_running_stats=track)
                        reference = copy.deepcopy(block)
                        reference.train(train)
                        with torch.no_grad():
                            pre_growth = reference(inputs)
                        scored = scored_output(block, inputs, 0.0, train)
                        self.assertTrue(
                            torch.equal(scored, pre_growth),
                            f"{variant} {kind} {mode}: scored at s=0",
                        )
                        installed = installed_output(block, inputs, 0.0, train)
                        torch.testing.assert_close(
                            installed, pre_growth, rtol=0.0, atol=1e-12
                        )

    def new_channels_after_norm(
        self, block: torch.nn.Module, inputs: torch.Tensor, train: bool
    ) -> tuple[torch.Tensor, int]:
        """New channels leaving the grown norm in a forward of the block."""
        norm = growing_norm(block)
        captured = {}

        def hook(_module, _inputs, output):
            captured["output"] = output

        handle = norm.register_forward_hook(hook)
        block.train(train)
        with torch.no_grad():
            block(inputs)
        handle.remove()
        return captured["output"], norm.num_features

    def test_amplitude_survives_train_mode_forward(self) -> None:
        """V3 install at s: in a train-mode forward on the statistics batch the new
        channels leave the norm as s * z (z the unit-scale pre-activation); the
        baseline install erases s (sanity check that the test discriminates)."""
        for kind in ("linear", "conv"):
            for use_bias in (True, False):
                block, inputs = prepare_block(kind, 2, use_bias)
                first_layer = block.first_layer
                with torch.no_grad():
                    unit_new = first_layer.extended_output_layer(
                        block.pre_activation(inputs)
                    )
                for amplitude in (0.1, 0.5, 3.0):
                    with use_variant("V3"):
                        grown = installed_block(block, amplitude)
                        output, channels = self.new_channels_after_norm(
                            grown, inputs, train=True
                        )
                    new = output[:, channels - 2 :]
                    torch.testing.assert_close(
                        new,
                        amplitude * unit_new,
                        rtol=1e-8,
                        atol=1e-10,
                        msg=f"{kind} bias={use_bias} s={amplitude}",
                    )
                    with use_variant("baseline"):
                        grown = installed_block(block, amplitude)
                        output, channels = self.new_channels_after_norm(
                            grown, inputs, train=True
                        )
                    baseline_new = output[:, channels - 2 :]
                    ratio = baseline_new.pow(2).mean().sqrt() / (
                        amplitude * unit_new
                    ).pow(2).mean().sqrt()
                    if amplitude == 0.1:
                        self.assertGreater(ratio.item(), 2.0)

    def test_reference_moments_match_data_pass(self) -> None:
        """Moments from S (bias column) equal a direct pass over the same data,
        for linear and conv layers, with zero and non-zero hidden width."""
        with use_variant("V3"):
            for kind in ("linear", "conv"):
                for hidden in (0, 2):
                    block, inputs = prepare_block(kind, hidden, use_bias=True)
                    moments = block.first_layer._current_extension_moments()
                    self.assertEqual(moments["source"], "tensor_s")
                    with torch.no_grad():
                        new = block.first_layer.extended_output_layer(
                            block.pre_activation(inputs)
                        )
                    per_channel = new.transpose(0, 1).reshape(new.shape[1], -1)
                    torch.testing.assert_close(
                        moments["mean"], per_channel.mean(1), rtol=1e-9, atol=1e-12
                    )
                    torch.testing.assert_close(
                        moments["var"],
                        per_channel.var(1, unbiased=False),
                        rtol=1e-9,
                        atol=1e-12,
                    )

    def test_installed_norm_parameters(self) -> None:
        """V3 install: rows at unit scale, gain s sqrt(var + eps), bias s mean,
        running statistics = reference moments."""
        amplitude = 0.7
        with use_variant("V3"):
            block, _ = prepare_block("linear", 2)
            first_layer = block.first_layer
            moments = first_layer._current_extension_moments()
            new_rows = first_layer.extended_output_layer.weight.detach().clone()
            grown = installed_block(block, amplitude)
            norm = growing_norm(grown)
            torch.testing.assert_close(grown.first_layer.weight[2:], new_rows)
            torch.testing.assert_close(
                norm.weight[2:], amplitude * torch.sqrt(moments["var"] + norm.eps)
            )
            torch.testing.assert_close(norm.bias[2:], amplitude * moments["mean"])
            torch.testing.assert_close(norm.running_mean[2:], moments["mean"])
            torch.testing.assert_close(norm.running_var[2:], moments["var"])

    def test_scoring_does_not_update_running_statistics(self) -> None:
        """V1 and V3: a train-mode extended forward leaves the norm's buffers intact."""
        for variant in ("V1", "V3"):
            with use_variant(variant):
                block, inputs = prepare_block("conv", 2)
                block.set_scaling_factor(0.5)
                norm = growing_norm(block)
                buffers = {
                    name: value.clone() for name, value in norm.named_buffers()
                }
                block.train()
                with torch.no_grad():
                    block.extended_forward(inputs)
                for name, value in norm.named_buffers():
                    self.assertTrue(torch.equal(value, buffers[name]), name)

    def test_no_norm_is_unchanged(self) -> None:
        """Without a GrowingBatchNorm every variant gives the baseline outputs."""
        for kind in ("linear", "conv"):
            outputs = {}
            for variant in ("baseline", "V1", "V2", "V3"):
                with use_variant(variant):
                    block, inputs = prepare_block(kind, 2, norm=False)
                    self.assertIsNone(block.first_layer._current_extension_moments())
                    outputs[variant] = (
                        scored_output(block, inputs, 0.8, True),
                        installed_output(block, inputs, 0.8, True),
                    )
            for variant in ("V1", "V2", "V3"):
                for index in (0, 1):
                    self.assertTrue(
                        torch.equal(outputs[variant][index], outputs["baseline"][index]),
                        f"{kind} {variant} output {index}",
                    )

    def test_affine_false_falls_back_with_warning(self) -> None:
        """affine=False: no gain to carry s, so V3 warns, keeps the amplitude on the
        rows (V1 behaviour) and stays exact."""
        with use_variant("V3"):
            block, inputs = prepare_block("linear", 2, affine=False)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                grown = installed_block(block, 0.5)
            self.assertTrue(
                any("affine=False" in str(w.message) for w in caught),
                [str(w.message) for w in caught],
            )
            torch.testing.assert_close(
                grown.first_layer.weight[2:],
                0.5 * block.first_layer.extended_output_layer.weight,
            )
            for _, track, train in MODES[:2]:
                self.assert_scored_equals_installed(block, inputs, train, "affine=False")

    def test_missing_moments_fall_back_with_warning(self) -> None:
        """Without reference moments, V3 warns and behaves as V1 (still exact)."""
        with use_variant("V3"):
            block, inputs = prepare_block("conv", 2)
            block.first_layer.__dict__["_extension_input_moments"] = None
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                scored_output(block, inputs, 0.5, False)
            self.assertTrue(
                any("no reference moments" in str(w.message) for w in caught)
            )
            for _, _, train in MODES[:2]:
                self.assert_scored_equals_installed(block, inputs, train, "no moments")

    def test_sub_selection_keeps_moments(self) -> None:
        """Sub-selecting the new neurons after reset keeps the matching moments;
        a zeroed neuron gets mean 0 and variance 1 (gain s sqrt(1 + eps))."""
        with use_variant("V3"):
            block, inputs = prepare_block("linear", 2)
            moments = block.first_layer._current_extension_moments()
            kept = copy.deepcopy(block)
            kept.second_layer.sub_select_optimal_added_parameters(keep_neurons=1)
            kept_moments = kept.first_layer._current_extension_moments()
            torch.testing.assert_close(kept_moments["mean"], moments["mean"][:1])
            torch.testing.assert_close(kept_moments["var"], moments["var"][:1])
            self.assert_scored_equals_installed(kept, inputs, True, "kept 1")
            zeroed = copy.deepcopy(block)
            zeroed.second_layer.sub_select_optimal_added_parameters(
                keep_neurons=1, zeros_if_not_enough=True
            )
            zeroed_moments = zeroed.first_layer._current_extension_moments()
            self.assertEqual(zeroed_moments["var"][1].item(), 1.0)
            self.assertEqual(zeroed_moments["mean"][1].item(), 0.0)
            self.assert_scored_equals_installed(zeroed, inputs, True, "zeroed 1")


class TestBNGrowthResNetZeroHidden(unittest.TestCase):
    """ResNet first growth from zero hidden channels (conv without bias)."""

    def setUp(self) -> None:
        self.previous_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        warnings.simplefilter("ignore", UserWarning)

    def tearDown(self) -> None:
        torch.set_default_dtype(self.previous_dtype)
        warnings.resetwarnings()

    def test_resnet_zero_hidden_scored_equals_installed(self) -> None:
        """V3 on init_full_resnet_structure (hidden channels 0): scored ==
        installed in eval mode (running statistics or none) and train mode."""
        for track in (True, False):
            with use_variant("V3"):
                torch.manual_seed(0)
                model = init_full_resnet_structure(
                    input_shape=(3, 8, 8),
                    out_features=4,
                    number_of_blocks_per_stage=1,
                    hidden_channels=(0, 0),
                    inplanes=4,
                    nb_stages=2,
                    normalization="batch",
                    normalization_kwargs=None if track else {"track_running_stats": False},
                )
                inputs = torch.randn(16, 3, 8, 8)
                targets = torch.randint(0, 4, (16,))
                loader = torch.utils.data.DataLoader(
                    torch.utils.data.TensorDataset(inputs, targets), batch_size=8
                )
                model.set_growing_layers(index=0)
                compute_statistics(
                    model, loader, loss_function=torch.nn.CrossEntropyLoss(reduction="sum")
                )
                model.compute_optimal_updates(
                    maximum_added_neurons=2, dtype=torch.float64
                )
                model.reset_computation()
                model.select_update(0)
                detach_stale_tensors(model)
                block = model.currently_updated_layer
                self.assertEqual(block.first_layer.out_channels, 0)
                moments = block.first_layer._current_extension_moments()
                self.assertIsNotNone(moments)
                for train in (False, True):
                    for amplitude in (0.0, 0.5, 2.0):
                        scored = scored_output(model, inputs, amplitude, train)
                        installed = installed_output(model, inputs, amplitude, train)
                        torch.testing.assert_close(
                            installed,
                            scored,
                            rtol=1e-10,
                            atol=1e-12,
                            msg=f"track={track} train={train} s={amplitude}",
                        )



def multi_batch_block(
    kind: str, use_bias: bool, number_of_batches: int = 3, seed: int = 0
) -> tuple[torch.nn.Module, torch.Tensor]:
    """A block whose candidate comes from statistics over several batches.

    Returns
    -------
    tuple[torch.nn.Module, torch.Tensor]
        the block holding the candidate (statistics reset) and all the batches,
        concatenated
    """
    torch.manual_seed(seed)
    block, _ = prepare_block(kind, 2, use_bias, seed=seed)
    block.delete_update()
    if kind == "linear":
        batches = [torch.randn(16, 5) + 0.7 * index for index in range(number_of_batches)]
        targets = [torch.randn(16, 3) for _ in range(number_of_batches)]
    else:
        batches = [
            torch.randn(4, 3, 6, 6) + 0.7 * index for index in range(number_of_batches)
        ]
        targets = [torch.randn(4, 3, 6, 6) for _ in range(number_of_batches)]
    block.train()
    block.init_computation()
    for inputs, target in zip(batches, targets):
        block.zero_grad()
        ((block(inputs) - target) ** 2).sum().backward()
        block.update_computation()
    block.compute_optimal_updates(maximum_added_neurons=2, dtype=torch.float64)
    block.reset_computation()
    detach_stale_tensors(block)
    return block, torch.cat(batches)


class TestBNGrowthLazyMoments(unittest.TestCase):
    """The identity init follows the current rows and all the statistics batches."""

    def setUp(self) -> None:
        self.previous_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        warnings.simplefilter("ignore", UserWarning)

    def tearDown(self) -> None:
        torch.set_default_dtype(self.previous_dtype)
        warnings.resetwarnings()

    def assert_new_channels_are_scaled_rows(
        self, block: torch.nn.Module, inputs: torch.Tensor, amplitude: float, label: str
    ) -> None:
        """After a V3 install at s, the norm in eval mode maps the new rows' output
        z to s z exactly (running statistics are the reference moments), and the
        installed running statistics are the moments of the current rows."""
        first_layer = block.first_layer
        with torch.no_grad():
            unit_new = first_layer.extended_output_layer(block.pre_activation(inputs))
        per_channel = unit_new.transpose(0, 1).reshape(unit_new.shape[1], -1)
        grown = installed_block(block, amplitude)
        norm = growing_norm(grown)
        torch.testing.assert_close(
            norm.running_mean[-2:], per_channel.mean(1), rtol=1e-9, atol=1e-12,
            msg=f"{label}: running mean",
        )
        torch.testing.assert_close(
            norm.running_var[-2:], per_channel.var(1, unbiased=False), rtol=1e-9,
            atol=1e-12, msg=f"{label}: running var",
        )
        captured = {}
        handle = norm.register_forward_hook(
            lambda _m, _i, output: captured.__setitem__("output", output)
        )
        grown.eval()
        with torch.no_grad():
            grown(inputs)
        handle.remove()
        torch.testing.assert_close(
            captured["output"][:, -2:], amplitude * unit_new, rtol=1e-8, atol=1e-10,
            msg=f"{label}: amplitude",
        )

    def test_in_place_rescale_is_followed(self) -> None:
        """Rescaling the new rows in place after the statistics are reset (as
        normalisation or scale_layer_extension do) changes the installed moments."""
        with use_variant("V3"):
            for kind in ("linear", "conv"):
                for use_bias in (True, False):
                    block, inputs = multi_batch_block(kind, use_bias)
                    extension = block.first_layer.extended_output_layer
                    with torch.no_grad():
                        extension.weight.mul_(3.0)
                        if extension.bias is not None:
                            extension.bias.mul_(3.0)
                    self.assert_new_channels_are_scaled_rows(
                        block, inputs, 0.5, f"{kind} bias={use_bias} x3"
                    )

    def test_data_attribute_edit_is_followed(self) -> None:
        """An edit through ``.data`` (no version bump) is followed too."""
        with use_variant("V3"):
            block, inputs = multi_batch_block("conv", False)
            block.first_layer.extended_output_layer.weight.data[0] *= -2.0
            self.assert_new_channels_are_scaled_rows(block, inputs, 0.7, "conv .data")

    def test_normalize_optimal_updates_is_followed(self) -> None:
        """Candidate normalisation rescales the rows; the install follows."""
        with use_variant("V3"):
            for kind in ("linear", "conv"):
                for normalization_type in (
                    "legacy_normalization",
                    "equalize_second_layer",
                    "equalize_extensions",
                ):
                    block, inputs = multi_batch_block(kind, False)
                    before = block.first_layer.extended_output_layer.weight.detach().clone()
                    block.normalize_optimal_updates(normalization_type=normalization_type)
                    after = block.first_layer.extended_output_layer.weight.detach()
                    label = f"{kind} {normalization_type}"
                    if torch.allclose(before, after):
                        continue  # this normalisation leaves the rows unchanged
                    self.assert_new_channels_are_scaled_rows(block, inputs, 1.3, label)

    def test_moments_cover_every_statistics_batch(self) -> None:
        """Without a bias column, the mean comes from all the batches of S, not the
        last stored batch (the batches have different means here)."""
        with use_variant("V3"):
            for kind in ("linear", "conv"):
                for use_bias in (True, False):
                    block, inputs = multi_batch_block(kind, use_bias)
                    moments = block.first_layer._current_extension_moments()
                    with torch.no_grad():
                        new = block.first_layer.extended_output_layer(
                            block.pre_activation(inputs)
                        )
                    per_channel = new.transpose(0, 1).reshape(new.shape[1], -1)
                    label = f"{kind} bias={use_bias}"
                    torch.testing.assert_close(
                        moments["mean"], per_channel.mean(1), rtol=1e-9, atol=1e-12,
                        msg=label,
                    )
                    torch.testing.assert_close(
                        moments["var"], per_channel.var(1, unbiased=False),
                        rtol=1e-9, atol=1e-12, msg=label,
                    )

    def test_baseline_and_v1_take_no_snapshot(self) -> None:
        """The moments are only collected for the identity init (V2, V3)."""
        for variant in ("baseline", "V1"):
            with use_variant(variant):
                block, _ = multi_batch_block("conv", False)
                self.assertIsNone(
                    block.first_layer.__dict__.get("_extension_input_moments")
                )
                self.assertIsNone(block.first_layer.__dict__.get("_extension_input_sum"))


if __name__ == "__main__":
    unittest.main()
