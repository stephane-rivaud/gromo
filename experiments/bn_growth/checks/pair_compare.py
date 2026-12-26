"""CPU checks of the pair install (``--pair-install`` and the other pair options): the comparisons.

Reads the outputs of ``pair_runs.py`` (one folder per check run) and prints PASS
or FAIL per check, then the count. Exit code 0 only if every check passes.

Usage::

    PYTHONPATH=src python experiments/bn_growth/checks/pair_compare.py <runs dir> <old harness>
    PYTHONPATH=src python experiments/bn_growth/checks/pair_compare.py --unit-only

``<old harness>`` is ``cifar_growth.py`` of commit 569fdc9. ``--unit-only`` runs
P0, which needs no run: the pair functions in-process, through ``grow_once``, on a fresh
ResNet-18 and random images, a few minutes on a laptop. ``--unit-part NAME``
runs one part of it (``UNIT_PARTS``), so the parts can run side by side.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import traceback
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pair_runs  # noqa: E402
import sign_compare as shared  # noqa: E402


HARNESS = shared.HARNESS
check, diffs, load = shared.check, shared.diffs, shared.load
VARIANTS = (("baseline", None), ("V3", None), ("V3", 1.0))
#: Largest eval-mode gap between an install and its search, and between an
#: installed pair and its linear map (relative).
TOLERANCE = 1e-5
SMOKE_INDICES = pair_runs.SMOKE_INDICES
#: Images behind the exact slopes of the check runs: 2 batches of 32 or 64, and the limited test set.
IMAGES = {"p2": {"statistics": 64, "held_out": 64, "test": 200},
          "p5": {"statistics": 128, "held_out": 128, "test": 400}}
#: Keys that the pair options add to records of ``grow_once`` and ``main``.
ADDED_KEYS = frozenset({
    "neurons", "install", "slopes", "normalization_factors", "pair_search_all", "neurons_installed",
    "neuron_steps", "pair_symmetry", "pair_halves",
})


@contextlib.contextmanager
def growth_variant(variant: str) -> Iterator[None]:
    """``GROMO_BN_GROWTH`` set to ``variant`` inside the block."""
    saved = os.environ.get("GROMO_BN_GROWTH")
    os.environ["GROMO_BN_GROWTH"] = variant
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop("GROMO_BN_GROWTH", None)
        else:
            os.environ["GROMO_BN_GROWTH"] = saved


class Setting:
    """A ResNet-18 with fixed random images, grown through the harness's own ``grow_once``.

    Only its first ``LAYERS`` blocks grow: the last ones need eigendecompositions
    of size 2304 and 4608, most of the time of an event on a CPU.
    """

    LAYERS = 5

    def __init__(self, harness: Any, options: list[str],
                 amplitudes: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0), size: int = 16) -> None:
        import torch

        self.harness, self.torch, self.amplitudes = harness, torch, amplitudes
        self.arguments = harness.parse_arguments([
            "--line-search-all", "--held-out-search", "--statistical-threshold", "1e-7", *options
        ])
        torch.manual_seed(0)
        self.model = harness.build_model("resnet18", torch.device("cpu"))
        self.model._growable_layers = self.model._growable_layers[: self.LAYERS]
        generator = torch.Generator().manual_seed(1)

        def batches(number: int, size: int, shift: float = 0.0) -> list[tuple[Any, Any]]:
            return [(torch.randn(size, 3, 32, 32, generator=generator) + shift,
                     torch.randint(0, 10, (size,), generator=generator)) for _ in range(number)]

        self.train, self.statistics = batches(4, size), batches(2, size)
        # Scored on the statistics images: random labels do not generalise, and
        # an event whose best amplitude is 0 is rejected.
        self.scoring, self.held_out = self.statistics, batches(1, size)
        self.unseen = batches(1, size, shift=0.5)
        self.events: list[dict[str, Any]] = []
        self.proposals: dict[str, Any] = {}

    def train_steps(self, steps: int) -> None:
        """A few SGD steps, so that the BatchNorm statistics and the weights are not at their init."""
        functional = self.torch.nn.functional
        self.model.train()
        optimizer = self.torch.optim.SGD(self.model.parameters(), lr=0.02, momentum=0.9)
        for step in range(steps):
            inputs, labels = self.train[step % len(self.train)]
            optimizer.zero_grad(set_to_none=True)
            functional.cross_entropy(self.model(inputs), labels).backward()
            optimizer.step()

    def grow(self, forced: int | None) -> dict[str, Any]:
        """One growth event; keeps the chosen layer's unmirrored, unnormalised proposal."""
        harness, original = self.harness, self.harness.mirror_new_neurons

        def spy(model: Any, control_half: bool = False) -> Any:
            self.proposals = harness.current_proposals(model)
            return original(model, control_half)

        harness.mirror_new_neurons = spy
        try:
            record, _layer = harness.grow_once(
                self.model, self.arguments, self.statistics, self.scoring, self.unseen[0][0],
                self.amplitudes, forced, None, self.held_out, self.unseen,
            )
        finally:
            harness.mirror_new_neurons = original
        self.events.append(record)
        return record

    def state(self) -> list[tuple[int, Any]]:
        """Identity and value of every tensor of the model, extension modules included."""
        tensors = [*self.model.parameters(), *self.model.buffers()]
        for layer in self.model._growing_layers:
            second_layer = self.harness.growth_target(layer)[1]
            for name in ("eigenvalues_extension", "parameter_update_decrease"):
                value = getattr(second_layer, name, None)
                if self.torch.is_tensor(value):
                    tensors.append(value)
        return [(id(tensor), tensor.detach().clone()) for tensor in tensors]


def linearity_problems(setting: Setting, record: dict[str, Any], variant: str) -> tuple[list[str], dict[str, float]]:
    """An installed pair event against ``s^2 A B h`` (eval) and ``A+ BN_batch(z+)`` (train)."""
    torch, harness = setting.torch, setting.harness
    functional = torch.nn.functional
    index, k = record["layer_index"], record["neurons"]
    block = setting.model._growing_layers[index]
    previous_module, second_layer = harness.growth_target(block)
    start, end = record["channel_range"]
    norm = previous_module._leading_growing_batch_norm()
    problems: list[str] = []
    widths = (int(previous_module.weight.shape[0]), norm.num_features, int(second_layer.weight.shape[1]))
    if widths != (end, end, end) or end - start != 2 * k or record["added_neurons"] != 2 * k:
        problems.append(f"widths {widths}, range {start}-{end}, k {k}")
    alpha, omega = setting.proposals["factors"][index]
    scale = record["amplitude"] ** 2 * record["normalization_factors"]["new"]
    if variant == "baseline":
        scale /= math.sqrt(1 + norm.eps)
    first, second = slice(start, start + k), slice(start + k, end)
    rows, columns = previous_module.weight.detach(), second_layer.weight.detach().clone()
    mirrored = (
        torch.equal(rows[first], -rows[second]) and torch.equal(columns[:, first], -columns[:, second])
        and torch.equal(norm.weight[first], norm.weight[second]) and torch.equal(norm.bias[first], -norm.bias[second])
        and torch.equal(norm.running_mean[first], -norm.running_mean[second])
        and torch.equal(norm.running_var[first], norm.running_var[second])
    )
    if not mirrored or not record["pair_symmetry"]["bitwise"]:
        problems.append("the halves are not mirrored bit for bit")

    captured: dict[str, Any] = {}
    handles = [
        block.register_forward_hook(lambda _m, inputs, _output: captured.update(block_input=inputs[0])),
        second_layer.register_forward_pre_hook(lambda _m, inputs: captured.update(activity=inputs[0])),
    ]
    errors: dict[str, float] = {}
    with torch.no_grad():
        for mode in ("eval", "train"):
            for name, images in (("statistics", setting.statistics[0][0]), ("unseen", setting.unseen[0][0])):
                with harness.growth_mode(setting.model, mode):
                    setting.model(images)
                    # The new channels' share of the second layer's output, measured on its input.
                    contribution = functional.conv2d(
                        captured["activity"][:, start:end], columns[:, start:end],
                        stride=second_layer.stride, padding=second_layer.padding,
                    )
                    hidden = block.pre_activation(captured["block_input"])
                    if mode == "eval":
                        expected = scale * functional.conv2d(
                            functional.conv2d(hidden, alpha, stride=previous_module.stride,
                                              padding=previous_module.padding),
                            omega, stride=second_layer.stride, padding=second_layer.padding)
                    else:
                        values = previous_module.layer(hidden)[:, first]
                        normalised = functional.batch_norm(
                            values, None, None, norm.weight[first], norm.bias[first], True, 0.0, norm.eps
                        )
                        expected = functional.conv2d(normalised, columns[:, first], stride=second_layer.stride,
                                                     padding=second_layer.padding)
                errors[f"{mode} {name}"] = ((contribution - expected).norm() / expected.norm()).item()
    for handle in handles:
        handle.remove()
    problems += [f"{key} error {value:.1e}" for key, value in errors.items() if not value < TOLERANCE]
    return problems, errors


def p0_install(harness: Any, installs: tuple[tuple[str, float | None], ...]) -> None:
    """The installs of ``grow_once``: linear, mirrored, 2k channels, equal to their search."""
    for variant, floor in installs:
        options = ["--variant", variant, "--pair-install", "--max-added-neurons", "3"]
        options += [] if floor is None else ["--identity-gain-floor", str(floor)]
        with growth_variant(variant):
            # Small amplitudes give gains below 1, which the floor then raises.
            setting = Setting(harness, options, (0.0, 0.5, 1.0, 2.0) if floor is None else (0.0, 0.25, 0.5))
            setting.train_steps(3)
            for event, (forced, label) in enumerate(((2, "width 0, stride 2"), (2, "a regrowth"), (0, "width 0"))):
                record = setting.grow(forced)
                if record["rejected"]:
                    check(f"P0 install at {label} ({variant}, floor {floor})", False, "rejected")
                    continue
                problems, errors = linearity_problems(setting, record, variant)
                gap = record["line_search_all"]["chosen_installed_minus_search_eval"]
                if not abs(gap) <= TOLERANCE:
                    problems.append(f"install minus search {gap:.1e}")
                state = harness.new_neuron_states(
                    setting.model, [(0, harness.growth_target(setting.model._growing_layers[forced])[1],
                                     *record["channel_range"])], {0: record["neurons"]}, setting.unseen[0][0])[0]
                if max(state["rho_in"] + state["rho_out"] + state["gain_asymmetry"] + state["bias_asymmetry"]) != 0:
                    problems.append("asymmetries at install")
                if not state["affine_residual"] < TOLERANCE:
                    problems.append(f"affine residual {state['affine_residual']:.1e}")
                if floor is not None and (record["gain_floor"]["raised"] % 2 or record["gain_floor"]["raised"] == 0):
                    problems.append(f"gain floor raised {record['gain_floor']['raised']}")
                check(f"P0 the install is the linear map, with mirrored halves and 2k channels, at {label} "
                      f"({variant}, floor {floor})", not problems,
                      "; ".join(problems) or f"k {record['neurons']}, s {record['amplitude']}, gap {abs(gap):.0e}, "
                      + ", ".join(f"{key} {value:.0e}" for key, value in errors.items()))
                setting.train_steps(2)
                after = harness.new_neuron_states(
                    setting.model, [(0, harness.growth_target(setting.model._growing_layers[forced])[1],
                                     *record["channel_range"])], {0: record["neurons"]}, setting.unseen[0][0])[0]
                if event == 0:
                    check(f"P0 training breaks the mirror from the first steps ({variant}, floor {floor})",
                          min(after["rho_in"]) > 0 and min(after["rho_out"]) > 0 and after["affine_residual"] > 1e-4,
                          f"rho_in {max(after['rho_in']):.1e}, rho_out {max(after['rho_out']):.1e}, "
                          f"affine residual {after['affine_residual']:.1e}")


def p0_scores(harness: Any) -> None:
    """Pairs change neither the scores nor the choice, and share the singles' normalisation."""
    with growth_variant("V3"):
        records = {}
        for name, extra in (("single", []), ("pair", ["--pair-install"]),
                            ("half", ["--pair-install", "--pair-control-half"])):
            setting = Setting(harness, ["--variant", "V3", "--identity-gain-floor", "1", "--pair-records",
                                        "--max-added-neurons", "3", *extra])
            setting.train_steps(3)
            first = setting.grow(None)
            records[name] = (setting, first)
        single = records["single"][1]
        for name in ("pair", "half"):
            record = records[name][1]
            problems = [key for key in ("first_order_improvements", "parameter_update_decreases",
                                        "new_neuron_improvements", "free_choice_index", "layer_index", "neurons",
                                        "normalization_factors") if record[key] != single[key]]
            if record["line_search_all"]["normalization_factors"] != single["line_search_all"]["normalization_factors"]:
                problems.append("candidates' normalisation factors")
            if record["added_neurons"] != 2 * single["added_neurons"]:
                problems.append(f"added {record['added_neurons']} vs {single['added_neurons']}")
            check(f"P0 event 0 has the single run's scores, choice and normalisation, bit for bit ({name})",
                  not problems, "; ".join(problems) or f"layer {record['layer_index']}, k {record['neurons']}")
        single_curves = single["line_search_all"]["curves"]
        half_curves = records["half"][1]["line_search_all"]["curves"]
        largest = max(abs(a - b) for ours, theirs in zip(half_curves, single_curves) for a, b in zip(ours, theirs))
        check("P0 the half control's search is the single neurons' one", largest < TOLERANCE, f"max {largest:.1e}")
        setting, record = records["half"]
        layer = harness.growth_target(setting.model._growing_layers[record["layer_index"]])[1]
        state = harness.new_neuron_states(setting.model, [(0, layer, *record["channel_range"])],
                                          {0: record["neurons"]}, setting.unseen[0][0])[0]
        check("P0 the half control installs zero second columns and mirrored rows",
              all(abs(value - 1) < 1e-6 for value in state["rho_out"]) and max(state["rho_in"]) == 0
              and state["affine_residual"] > 0.05, f"affine residual {state['affine_residual']:.2f}")


def p0_slopes(harness: Any) -> None:
    """The exact slopes and curvatures against TINY's scores, autograd in ``t`` and the search curve."""
    import torch
    import torch.nn.functional as functional

    with growth_variant("V3"):
        setting = Setting(harness, ["--variant", "V3", "--identity-gain-floor", "1", "--pair-install",
                                    "--pair-search-all", "--pair-search-cap", "4", "--max-added-neurons", "2"])
        setting.train_steps(3)
        for forced in (0, 3):
            setting.grow(forced)
            setting.train_steps(2)
        # The candidates of a third event, as grow_once prepares them.
        model = setting.model
        model.set_growing_layers(scheduling_method="all")
        with harness.growth_mode(model, "eval"):
            model.init_computation()
            for inputs, labels in setting.statistics:
                model.zero_grad(set_to_none=True)
                functional.cross_entropy(model(inputs), labels, reduction="sum").backward()
                model.update_computation()
            model.compute_optimal_updates(maximum_added_neurons=4, statistical_threshold=1e-3, dtype=torch.float64)
            model.reset_computation()
        model.zero_grad(set_to_none=True)
        singles = harness._sign_targets(model)
        seconds = [harness.growth_target(layer)[1] for layer in model._growing_layers]
        scores = [float(second_layer.new_neurons_fo_improvement) for second_layer in seconds]
        deltas = [float(second_layer.parameter_update_decrease) for second_layer in seconds]
        pairs = [harness.paired_modules(*harness.growth_target(layer), *(m.weight.detach() for m in target))
                 for layer, target in zip(model._growing_layers, singles)]
        patterns = {"single": singles, "pairs": pairs}
        every_layer = list(range(setting.LAYERS))
        before = setting.state()
        result = harness.exact_slopes(model, patterns, {"statistics": setting.statistics, "unseen": setting.unseen},
                                      every_layer)
        after = setting.state()
        check("P0 exact_slopes leaves the model unchanged",
              all(a[0] == b[0] and torch.equal(a[1], b[1]) for a, b in zip(before, after)))
        measured = result["datasets"]["statistics"]
        widths = [layer.hidden_neurons for layer in model._growing_layers]
        empty = [i for i, width in enumerate(widths) if width == 0]
        ratios = [-measured["patterns"]["pairs"]["slope"][i] / scores[i] for i in empty]
        single_ratios = [-measured["patterns"]["single"]["slope"][i] / scores[i] for i in empty]
        check("P0 at width 0 the pairs' slope on the statistics batches is TINY's score",
              all(abs(ratio - 1) < 1e-3 for ratio in ratios),
              f"ratios {min(ratios):.5f}-{max(ratios):.5f}; singles {min(single_ratios):.2f}-{max(single_ratios):.2f}")
        grown = [i for i, width in enumerate(widths) if width > 0]
        ratios = [-measured["delta"]["slope"][i] / deltas[i] for i in grown]
        crossed = [-measured["patterns"]["pairs"]["slope"][i] / scores[i] for i in grown]
        check("P0 at regrowths the existing weights' slope is TINY's parameter decrease",
              grown == [0, 3] and all(abs(ratio - 1) < 1e-2 for ratio in ratios),
              f"ratios {[round(r, 5) for r in ratios]}; the pairs' own part "
              f"{[round(r, 3) for r in crossed]} of its score")

        # Independent: autograd in t through a hook on the block, in double precision.
        problems, largest = [], 0.0
        model.double()
        for extension, omega_layer in pairs:
            extension.double()
            omega_layer.double()
        inputs, labels = setting.unseen[0][0].double(), setting.unseen[0][1]
        exact = harness.exact_slopes(model, patterns, {"unseen": [(inputs, labels)]}, every_layer)
        exact = exact["datasets"]["unseen"]
        for index in every_layer:
            layer = model._growing_layers[index]
            previous_module, second_layer = harness.growth_target(layer)
            for name, modules in patterns.items():
                extension, omega_layer = modules[index]
                steps = torch.zeros(2, dtype=torch.float64, requires_grad=True)

                def add(block: Any, block_inputs: Any, output: Any, extension: Any = extension,
                        omega_layer: Any = omega_layer, steps: Any = steps) -> Any:
                    hidden = block.pre_activation(block_inputs[0])
                    moved = output + steps[1] * omega_layer(torch.relu(extension(hidden)))
                    if block.optimal_delta_layer is not None and block.hidden_neurons > 0:
                        moved = moved - steps[0] * block.optimal_delta_layer(block.first_layer(hidden))
                    return moved

                handle = layer.register_forward_hook(add)
                with harness.growth_mode(model, "eval"):
                    loss = functional.cross_entropy(model(inputs), labels)
                    slope, = torch.autograd.grad(loss, steps, create_graph=True)
                    hessian = [torch.autograd.grad(slope[row], steps, retain_graph=True)[0] for row in (0, 1)]
                handle.remove()
                mine = exact["patterns"][name]
                pairs_of_values = [(mine["slope"][index], slope[1]), (mine["curvature"][index], hessian[1][1])]
                if exact["delta"]["slope"][index] is not None:
                    pairs_of_values += [(exact["delta"]["slope"][index], slope[0]),
                                        (mine["cross"][index], hessian[0][1]),
                                        (exact["delta"]["curvature"][index], hessian[0][0])]
                for position, (ours, theirs) in enumerate(pairs_of_values):
                    error = abs(ours - float(theirs)) / max(abs(float(theirs)), 1e-12)
                    largest = max(largest, error)
                    if error > 1e-6:
                        problems.append(f"l{index} {name} #{position} {ours:.4e} vs {float(theirs):.4e}")
        check("P0 slopes, curvatures and cross terms equal double backward in t (float64)", not problems,
              "; ".join(problems[:4]) or f"largest relative error {largest:.0e}")

        # The searched curve's small-amplitude slope, with the normalisation factors.
        problems, shown = [], []
        model_arguments = setting.arguments
        for index in (0, 1, 3):
            for name, modules in patterns.items():
                with harness.extensions_replaced(model, modules), torch.no_grad(), \
                        harness.candidate_alone(model, model_arguments, index) as (layer, _added, factors), \
                        harness.growth_mode(model, "eval"):
                    losses = []
                    for step in (0.0, 1e-6, 2e-6):
                        layer.set_scaling_factor(math.sqrt(step))
                        # set_scaling_factor stores float32: use the step it really applies.
                        applied = float(layer.second_layer.input_extension_scaling) ** 2
                        losses.append((applied, harness.mean_loss(model, [(inputs, labels)], extended=True)))
                numeric = (losses[2][1] - losses[0][1]) / losses[2][0]
                expected = factors["new"] * exact["patterns"][name]["slope"][index]
                if factors["delta"] is not None:
                    expected += factors["delta"] * exact["delta"]["slope"][index]
                shown.append(numeric / expected)
                if not abs(numeric / expected - 1) < 1e-2:
                    problems.append(f"l{index} {name} {numeric:.4e} vs {expected:.4e}")
        check("P0 the slopes, times the normalisation factors, are the searched curve's slope at 0", not problems,
              "; ".join(problems) or f"ratios {min(shown):.4f}-{max(shown):.4f}")


def common_step_problems(harness: Any, model: Any, rest: tuple[Any, ...], result: dict[str, Any]) -> list[str]:
    """``at_common_step`` of an empty block against another route to the same step.

    A block without neurons has no update of existing weights, so the step of
    its new neurons, ``s^2`` times their normalisation factor, can also be set
    through ``s`` alone.
    """
    arguments, held_out, proposals = rest[0], rest[3], rest[5]
    index, cap = 1, arguments.pair_search_cap // 2
    previous_module, second_layer = harness.growth_target(model._growing_layers[index])
    alpha, omega = proposals["factors"][index]
    modules = [None] * len(model._growing_layers)
    modules[index] = harness.paired_modules(previous_module, second_layer, alpha[:cap], omega[:, :cap])
    common = result["at_common_step"]["single-svd"]
    amplitude = common["amplitude"][index]
    ratio = (result["searches"]["single-svd"]["normalization_factors"][index]["new"]
             / result["searches"]["pairs-half"]["normalization_factors"][index]["new"])
    with harness.extensions_replaced(model, modules), harness.candidate_alone(model, arguments, index) as entry:
        entry[0].set_scaling_factor(amplitude * math.sqrt(ratio))
        with harness.growth_mode(model, "eval"):
            loss = harness.mean_loss(model, held_out, extended=True)
    recorded = common["patterns"]["pairs-half"]["held_out_loss_eval"][index]
    if second_layer.weight.shape[1] != 0 or amplitude == 0 or abs(ratio - 1) < 1e-3:
        return [f"common step not tested: amplitude {amplitude}, factor ratio {ratio}"]
    return [] if abs(loss - recorded) < 1e-6 else [f"common step: {recorded} against {loss}"]


def pattern_loss_problems(
    harness: Any, model: Any, rest: tuple[Any, ...], result: dict[str, Any]
) -> tuple[list[str], bool]:
    """Held-out and test losses of the four patterns, rebuilt from the proposals with this file's own signs.

    Returns
    -------
    tuple[list[str], bool]
        problems, and whether the patterns' best amplitudes differ in some layer
        (when they do not, a loss taken at another pattern's amplitude looks right)
    """
    arguments, held_out, proposals, tests = rest[0], rest[3], rest[5], rest[7]["test"]
    problems, distinct = [], False
    for index, (alpha, omega) in enumerate(proposals["factors"]):
        previous_module, second_layer = harness.growth_target(model._growing_layers[index])
        fractions = result["majority_signs"][index]["active_fraction_svd"]
        signs = alpha.new_ones(len(fractions))
        signs[shared.expected_flips(fractions, "majority-active")] = -1
        half = arguments.pair_search_cap // 2
        weights = {
            "single-svd": (alpha, omega),
            "single-majority": (alpha * signs.view(-1, 1, 1, 1), omega * signs.view(1, -1, 1, 1)),
            "pairs-half": (alpha[:half], omega[:, :half]),
            "pairs-full": (alpha, omega),
        }
        best = {pattern: result["searches"][pattern]["best_amplitude"][index] for pattern in weights}
        distinct = distinct or len(set(best.values())) > 1
        for pattern, (rows, columns) in weights.items():
            modules = [None] * len(model._growing_layers)
            modules[index] = (
                harness.paired_modules(previous_module, second_layer, rows, columns) if pattern.startswith("pairs")
                else (previous_module.layer_of_tensor(rows.clone()), second_layer.layer_of_tensor(columns.clone()))
            )
            with harness.extensions_replaced(model, modules), \
                    harness.candidate_alone(model, arguments, index) as entry, harness.growth_mode(model, "eval"):
                entry[0].set_scaling_factor(best[pattern])
                losses = [harness.mean_loss(model, batches, extended=True) for batches in (held_out, tests)]
            recorded = [result["searches"][pattern]["held_out_loss_best_eval"][index],
                        result["test_loss_best_eval"][pattern][index]]
            if any(abs(a - b) > 1e-6 for a, b in zip(losses, recorded)):
                problems.append(f"l{index} {pattern} held-out and test losses {recorded} against {losses}")
    return problems, distinct


def search_value_problems(record: dict[str, Any]) -> list[str]:
    """Problems of the values that ``--pair-search-all`` logs for one event."""
    search, problems = record["pair_search_all"], []
    for index, layer in enumerate(search.get("majority_signs", [])):
        if layer is not None and layer["flipped"] != shared.expected_flips(
            layer["active_fraction_svd"], "majority-active"
        ):
            problems.append(f"l{index} majority flips")
    # A reference pattern at its own step is its own search.
    same = {"loss_train_installed": "loss_best_train_installed", "held_out_loss_eval": "held_out_loss_best_eval",
            "held_out_loss_train_installed": "held_out_loss_best_train_installed"}
    if sorted(search["at_common_step"]) != ["pairs-half", "single-svd"]:
        problems.append(f"references {sorted(search['at_common_step'])}")
    for reference, common in search["at_common_step"].items():
        for key, searched_key in same.items():
            ours, theirs = common["patterns"][reference][key], search["searches"][reference][searched_key]
            if len(ours) != len(theirs) or any(abs(a - b) > 1e-6 for a, b in zip(ours, theirs)):
                problems.append(f"{reference} {key} at its own step")
    if "test_loss_after" in record and not record["rejected"]:
        # The install is the chosen layer's search, on the test images too.
        test_loss = search["test_loss_best_eval"][search["own_pattern"]][record["layer_index"]]
        if not abs(test_loss - record["test_loss_after"]) < TOLERANCE:
            problems.append(f"test loss {test_loss} against {record['test_loss_after']} installed")
    return problems


def slope_label_problems(record: dict[str, Any], install: str, images: dict[str, int]) -> list[str]:
    """Problems of the exact slopes' data sets and patterns in one event.

    On the statistics batches the slope of an empty block's pairs is TINY's
    score, which no other data set gives.
    """
    searched = record.get("pair_search_all")
    slopes = record["slopes"] if searched is None else searched["slopes"]
    problems = []
    found = {name: entry["images"] for name, entry in slopes["datasets"].items()}
    if found != images:
        problems.append(f"slopes on {found}")
    # The image counts can agree between data sets; the losses before growth do not.
    before = {"test": record["test_loss_before"]}
    if "held_out" in images:
        before["held_out"] = record["line_search_all"]["held_out_loss_before_eval"]
    for name, loss in before.items():
        if name in found and not abs(slopes["datasets"][name]["loss"] - loss) < TOLERANCE:
            problems.append(f"{name} slopes at loss {slopes['datasets'][name]['loss']}, not {loss}")
    # The run's own directions, as pairs.
    pattern = "installed" if searched is None else "pairs-half" if install == "pairs" else "pairs-full"
    if searched is None and install != "pairs":
        return problems
    empty = tested = 0
    for position, index in enumerate(slopes["layers"]):
        score = record["new_neuron_improvements"][index]
        if record["parameter_update_decreases"][index] != 0:
            continue
        empty += 1
        if not score > 0:
            continue
        ratio = -slopes["datasets"]["statistics"]["patterns"][pattern]["slope"][position] / score
        tested += 1
        if not abs(ratio - 1) < 1e-3:
            problems.append(f"l{index} statistics slope over score {ratio:.4f}")
    if empty and not tested:
        problems.append(f"no score to compare with the slope in {empty} empty blocks")
    return problems


def p0_searches(harness: Any, installs: tuple[str, ...]) -> None:
    """``--pair-search-all``: restores the network, repeats the run's own search, and is logging only."""
    import torch

    with growth_variant("V3"):
        for install in installs:
            options = (["--max-added-neurons", "4"] if install == "single"
                       else ["--pair-install", "--max-added-neurons", "2"])
            base = ["--variant", "V3", "--identity-gain-floor", "1", *options]
            # Large amplitudes too, so that the patterns' best amplitudes differ.
            grid = (0.0, 2.0, 8.0, 32.0)
            plain = Setting(harness, [*base, "--pair-records"], grid, size=8)
            searched = Setting(harness, [*base, "--pair-search-all", "--pair-search-cap", "4"], grid, size=8)
            problems: list[str] = []
            distinct: list[bool] = []
            original = harness.pair_pattern_searches

            def watched(model: Any, *rest: Any, setting: Setting = searched, problems: list[str] = problems,
                        distinct: list[bool] = distinct) -> Any:
                before = setting.state()
                result = original(model, *rest)
                after = setting.state()
                if [a[0] for a in before] != [b[0] for b in after]:
                    problems.append("tensor identities")
                if not all(torch.equal(a[1], b[1]) for a, b in zip(before, after)):
                    problems.append("tensor values")
                # The run's own pattern, searched again from the proposals, gives its own search.
                own = result["own_pattern"]
                arguments = argparse.Namespace(**{**vars(rest[0]), "pair_control_half": True, "pair_install": True})
                again = original(model, arguments, *rest[1:])
                problems += common_step_problems(harness, model, rest, result)
                wrong, differ = pattern_loss_problems(harness, model, rest, result)
                problems += wrong
                distinct.append(differ)
                for one, other in zip(again["searches"][own]["curves"], result["searches"][own]["curves"]):
                    if max(abs(a - b) for a, b in zip(one, other)) > 1e-6:
                        problems.append(f"{own} searched from the proposals differs from the run's own search")
                return result

            harness.pair_pattern_searches = watched
            try:
                for setting in (plain, searched):
                    setting.train_steps(3)
                    for forced in (0, 0):
                        setting.grow(forced)
                        setting.train_steps(2)
            finally:
                harness.pair_pattern_searches = original
            check(f"P0 --pair-search-all restores every tensor and module, finds the run's own search again, and "
                  f"compares the patterns at a common step ({install})", not problems and any(distinct),
                  "; ".join(problems) or f"best amplitudes differ at {sum(distinct)} of {len(distinct)} events")
            differing = []
            for a, b in zip(plain.events, searched.events):
                differing += diffs(a, b, ignore=frozenset({"slopes"})) + diffs(b, a, ignore=ADDED_KEYS)
            same = all(torch.equal(a[1], b[1]) for a, b in zip(plain.state(), searched.state()))
            check(f"P0 --pair-search-all changes neither the events nor the trained weights ({install})",
                  not differing and same, "; ".join(differing[:4]))
            search = searched.events[0]["pair_search_all"]
            counts = {p: (s["neurons"][0], s["added_neurons"][0]) for p, s in search["searches"].items()}
            expected = {"single-svd": (4, 4), "single-majority": (4, 4), "pairs-half": (2, 4), "pairs-full": (4, 8)}
            starts = {curve[0] for s in search["searches"].values() for curve in s["curves"]}
            check(f"P0 the four patterns have the planned directions and channels, and agree at s = 0 ({install})",
                  counts == expected and len(starts) == 1, f"{counts}, {len(starts)} losses at 0")
            flips = search["majority_signs"]
            agree = [search["searches"]["single-majority"]["curves"][i] == search["searches"]["single-svd"]["curves"][i]
                     for i in range(searched.LAYERS)]
            check(f"P0 majority signs follow the rule and change the curve exactly where they flip a neuron "
                  f"({install})",
                  all(same_curve == (not layer["flipped"]) for same_curve, layer in zip(agree, flips))
                  and not search_value_problems(searched.events[0])
                  and any(layer["flipped"] for layer in flips), f"{sum(len(l['flipped']) for l in flips)} flips")


def p0_refusals(harness: Any) -> None:
    """Invalid combinations are refused; valid ones turn on the records."""
    import torch

    searched = ["--line-search-all", "--held-out-search", "--pair-search-all"]
    refused = {
        "majority-active": ["--pair-install", "--sign-rule", "majority-active"],
        "minority-active": ["--pair-install", "--sign-rule", "minority-active"],
        "sign-search-all": ["--pair-install", "--line-search-all", "--sign-rule", "svd", "--sign-search-all"],
        "control without pairs": ["--pair-control-half"],
        "search without line search": ["--pair-search-all"],
        "search without held-out": ["--pair-search-all", "--line-search-all"],
        "vgg11": ["--pair-install", "--model", "vgg11"],
        "resnet18post": ["--pair-install", "--model", "resnet18post"],
        "train scoring": ["--pair-install", "--scoring", "train"],
        "another normalisation": ["--pair-install", "--candidate-normalization", "equalize_extensions"],
    }
    accepted = {"svd": ["--pair-install", "--sign-rule", "svd"], "pairs": ["--pair-install"],
                "search": searched, "search with majority installed": [*searched, "--sign-rule", "majority-active"]}

    def records_of(argv: list[str]) -> bool | None:
        """``pair_records`` of the parsed arguments, None when they are refused."""
        try:
            with open(os.devnull, "w") as sink, contextlib.redirect_stderr(sink):
                return harness.parse_arguments(argv).pair_records
        except SystemExit:
            return None

    wrong = [name for name, argv in refused.items() if records_of(argv) is not None]
    wrong += [name for name, argv in accepted.items() if records_of(argv) is not True]
    check("P0 invalid option combinations are refused and valid ones accepted", not wrong, ", ".join(wrong))
    model = harness.build_model("resnet18", torch.device("cpu"))
    harness.require_no_dropout(model)
    for module in model.modules():
        if isinstance(module, torch.nn.modules.dropout._DropoutNd):
            module.p = 0.1
            break
    try:
        harness.require_no_dropout(model)
    except ValueError:
        dropout_refused = True
    else:
        dropout_refused = False
    check("P0 a dropout above 0 is refused", dropout_refused)


def p0_solver_failure(harness: Any) -> None:
    """A solver that does not converge costs the affine residual only; another error still ends the run."""
    with growth_variant("V3"):
        setting = Setting(harness, ["--variant", "V3", "--identity-gain-floor", "1", "--pair-install",
                                    "--max-added-neurons", "2"])
        setting.train_steps(3)
        record = setting.grow(None)
    layer = harness.growth_target(setting.model._growing_layers[record["layer_index"]])[1]
    tracked, probe = [(0, layer, *record["channel_range"])], setting.unseen[0][0]
    linalg, original = setting.torch.linalg, setting.torch.linalg.pinv

    def state(error: Exception | None) -> dict[str, Any]:
        """The state of the new neurons when ``pinv`` raises ``error``."""
        def failing(*_arguments: Any, **_options: Any) -> Any:
            raise error

        linalg.pinv = original if error is None else failing
        try:
            return harness.new_neuron_states(setting.model, tracked, {0: record["neurons"]}, probe)[0]
        finally:
            linalg.pinv = original

    residuals = ("affine_residual", "affine_residual_centred")
    normal, failed = state(None), state(linalg.LinAlgError("did not converge"))
    others = {key: value for key, value in normal.items() if key not in residuals}
    good = all(failed[key] is None and normal[key] is not None for key in residuals)
    good = good and others == {key: value for key, value in failed.items() if key not in residuals}
    try:
        state(RuntimeError("cusolver error: CUSOLVER_STATUS_EXECUTION_FAILED"))
    except RuntimeError:
        hardware_error_kept = True
    else:
        hardware_error_kept = False
    check("P0 a solver that does not converge costs the affine residual only", good)
    check("P0 any other solver error still ends the run", hardware_error_kept)


def capped_run(harness: Any, events: int, options: list[str], near_tie: bool = False) -> tuple[Setting, list[int]]:
    """A gf1 network after ``events`` free events, and the tensors that ``capped_scores`` changed.

    With ``near_tie``, the existing-weight part of one layer is raised right
    before the scores, as a regrowth's would be: with the installed cap that
    layer stays just behind the best one, and with one direction it is ahead.
    """
    setting = Setting(harness, ["--variant", "V3", "--identity-gain-floor", "1", "--pair-records", *options])
    original, moved = harness.capped_scores, []

    def spy(model: Any, cap: int) -> Any:
        before = setting.state()
        scores = original(model, cap)
        moved.extend(index for index, ((old, value), (new, now)) in enumerate(zip(before, setting.state()))
                     if old != new or not setting.torch.equal(value, now))
        # The value of every score, blocks that already have channels included.
        for index, (score, layer) in enumerate(zip(scores.tolist(), model._growing_layers, strict=True)):
            target = harness.growth_target(layer)[1]
            expected = float(target.parameter_update_decrease + (target.eigenvalues_extension[:cap] ** 2).sum())
            assert math.isclose(score, expected, rel_tol=1e-6), (index, cap, score, expected)
        return scores

    def raise_one_layer() -> None:
        reset()
        targets = [harness.growth_target(layer)[1] for layer in setting.model._growing_layers]
        scores = [float(target.first_order_improvement) for target in targets]
        tails = [float((target.eigenvalues_extension[1:] ** 2).sum()) for target in targets]
        best = max(range(len(scores)), key=scores.__getitem__)
        other = min(range(len(scores)), key=tails.__getitem__)
        assert tails[other] < tails[best], (tails, best)
        shift = scores[best] - scores[other] - 0.5 * (tails[best] - tails[other])
        targets[other].parameter_update_decrease = targets[other].parameter_update_decrease + shift

    reset = setting.model.reset_computation
    harness.capped_scores = spy
    if near_tie:
        setting.model.reset_computation = raise_one_layer
    try:
        for _ in range(events):
            setting.train_steps(3)
            setting.grow(None)
    finally:
        harness.capped_scores = original
        if near_tie:
            del setting.model.reset_computation
    return setting, moved


def p0_cap_unused(harness: Any, install: str) -> None:
    """A selection cap at the installed cap changes nothing, bit for bit."""
    extra = {"single": [], "pairs": ["--pair-install"], "half": ["--pair-install", "--pair-control-half"]}[install]
    with growth_variant("V3"):
        plain, _moved = capped_run(harness, 3, ["--max-added-neurons", "2", *extra])
        capped, moved = capped_run(harness, 3, ["--max-added-neurons", "2", "--selection-cap", "2", *extra])
    selections = [record.pop("capped_selection") for record in capped.events]
    found = diffs(plain.events, capped.events) + diffs(capped.events, plain.events)
    if any(s["scores"] != r["first_order_improvements"] or s["index"] != r["layer_index"]
           for s, r in zip(selections, capped.events)):
        found.append("scores or index")
    states = [[value for _identity, value in setting.state()] for setting in (plain, capped)]
    if len(states[0]) != len(states[1]) or not all(map(plain.torch.equal, *states)):
        found.append("weights")
    if moved:
        found.append(f"capped_scores changed tensors {moved[:5]}")
    check(f"P0 a selection cap at the installed cap changes nothing, bit for bit ({install})",
          not found and len(selections) == 3, "; ".join(found[:5]) or f"layers {[s['index'] for s in selections]}")


def p0_cap_choice(harness: Any) -> None:
    """A smaller selection cap chooses by the capped scores, and still installs the full cap."""
    with growth_variant("V3"):
        setting, moved = capped_run(harness, 2, ["--max-added-neurons", "4", "--selection-cap", "1"], near_tie=True)
        plain, _moved = capped_run(harness, 1, ["--max-added-neurons", "4", "--selection-cap", "1"])
        reference, _moved = capped_run(harness, 1, ["--max-added-neurons", "1"])
    problems = [f"capped_scores changed tensors {moved[:5]}"] if moved else []
    for event, record in enumerate(setting.events):
        scores = record["capped_selection"]["scores"]
        best = max(range(len(scores)), key=scores.__getitem__)
        if not record["layer_index"] == record["capped_selection"]["index"] == best:
            problems.append(f"e{event} grew {record['layer_index']}, best capped {best}")
        full = record["first_order_improvements"]
        if record["free_choice_index"] != max(range(len(full)), key=full.__getitem__):
            problems.append(f"e{event} the free choice is not the installed cap's")
        if record["free_choice_index"] == best:
            problems.append(f"e{event} the cap does not change the choice")
        start, end = record.get("channel_range", (0, 0))
        if record["neurons"] != 4 or end - start != 4 or record["forced"]:
            problems.append(f"e{event} proposed {record['neurons']}, grew {end - start}, forced {record['forced']}")
    if plain.events[0]["capped_selection"]["scores"] != reference.events[0]["first_order_improvements"]:
        problems.append("event 0's scores are not those of --max-added-neurons 1")
    check("P0 a smaller selection cap chooses by the capped scores and installs the full cap", not problems,
          "; ".join(problems[:5]) or "free and capped choices "
          + str([(r["free_choice_index"], r["layer_index"]) for r in setting.events]))
    layer = harness.growth_target(setting.model._growing_layers[0])[1]
    layer.parameter_update_decrease = setting.torch.tensor(0.0)
    layer.eigenvalues_extension = setting.torch.tensor([1.0, 2.0])
    try:
        harness.capped_scores(setting.model, 1)
    except RuntimeError as error:
        unsorted_refused = "not sorted" in str(error)
    else:
        unsorted_refused = False
    check("P0 unsorted singular values are refused", unsorted_refused)
    refused = {
        "zero": ["--selection-cap", "0"],
        "above the installed cap": ["--selection-cap", "5", "--max-added-neurons", "4"],
        "with a choice by drop": ["--selection-cap", "4", "--line-search-all", "--select-by", "drop-eval"],
        "with forced layers": ["--selection-cap", "4", "--force-layers", "0,1"],
        "with a replay": ["--selection-cap", "4", "--force-from-run", "resnet18_adam_V3_eval_seed0"],
    }
    wrong = []
    for name, argv in refused.items():
        with open(os.devnull, "w") as sink, contextlib.redirect_stderr(sink), contextlib.suppress(SystemExit):
            harness.parse_arguments(argv)
            wrong.append(name)
    check("P0 invalid selection caps are refused", not wrong, ", ".join(wrong))


def p0_search_unused(harness: Any, install: str) -> None:
    """Without the all-candidate search an event is the same, bit for bit (stage PB runs without it)."""
    extra = {"single": [], "pairs": ["--pair-install"], "half": ["--pair-install", "--pair-control-half"]}[install]
    settings = []
    with growth_variant("V3"):
        for searched in (True, False):
            setting = Setting(harness, ["--variant", "V3", "--identity-gain-floor", "1", "--pair-records",
                                        "--max-added-neurons", "4", "--selection-cap", "2", *extra])
            if not searched:
                setting.arguments.line_search_all = setting.arguments.held_out_search = False
                setting.held_out = None
            for _ in range(3):
                setting.train_steps(3)
                setting.grow(None)
            settings.append(setting)
    searched, plain = settings
    found = diffs(plain.events, searched.events)
    found += diffs(searched.events, plain.events, ignore=frozenset({"line_search_all", "held_out"}))
    if any("line_search_all" in record or "held_out" in record["slopes"]["datasets"] for record in plain.events):
        found.append("the search ran")
    if not all("line_search_all" in record for record in searched.events):
        found.append("the search did not run")
    states = [[value for _identity, value in setting.state()] for setting in settings]
    if len(states[0]) != len(states[1]) or not all(map(plain.torch.equal, *states)):
        found.append("weights")
    installs = sum(not record["rejected"] for record in plain.events)
    check(f"P0 the all-candidate search changes nothing, bit for bit ({install})", not found and installs >= 2,
          "; ".join(found[:5]) or f"layers {[r['layer_index'] for r in plain.events]}, {installs} installs")


#: Independent parts of P0.
UNIT_PARTS = {
    "refusals": p0_refusals,
    "install-baseline": lambda harness: p0_install(harness, VARIANTS[:1]),
    "install-V3": lambda harness: p0_install(harness, VARIANTS[1:2]),
    "install-gf1": lambda harness: p0_install(harness, VARIANTS[2:]),
    "scores": p0_scores,
    "cap-unused-single": lambda harness: p0_cap_unused(harness, "single"),
    "cap-unused-pairs": lambda harness: p0_cap_unused(harness, "pairs"),
    "cap-unused-half": lambda harness: p0_cap_unused(harness, "half"),
    "cap-choice": p0_cap_choice,
    "search-unused-single": lambda harness: p0_search_unused(harness, "single"),
    "search-unused-pairs": lambda harness: p0_search_unused(harness, "pairs"),
    "search-unused-half": lambda harness: p0_search_unused(harness, "half"),
    "solver-failure": p0_solver_failure,
    "slopes": p0_slopes,
    "searches-single": lambda harness: p0_searches(harness, ("single",)),
    "searches-pairs": lambda harness: p0_searches(harness, ("pairs",)),
}


def p0(parts: tuple[str, ...] = tuple(UNIT_PARTS)) -> None:
    """The pair functions in-process."""
    harness = shared.module(HARNESS, "harness_p0")
    for part in parts:
        UNIT_PARTS[part](harness)


def p1() -> None:
    """Without the pair options the harness reproduces 569fdc9, every field."""
    for name in pair_runs.OLD_OPTIONS:
        old, new = load(f"p1_{name}_old"), load(f"p1_{name}_new")
        found = diffs(old, new) + diffs(new, old)
        check(f"P1 no pair option reproduces 569fdc9 bit for bit ({name})",
              not found and old["status"] == "done" and len(old["growth"]) == 4,
              "; ".join(found[:5]) or f"{len(new['growth'])} events")


#: What two installs of a seed share at event 0 in ``pair_search_all``.
COMPARED_KEYS = ("searches", "at_common_step", "test_loss_best_eval", "slopes")


def numeric_leaves(value: Any, path: str = "") -> Iterator[tuple[str, float]]:
    """Path and value of every number of a JSON value, times excepted."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key != "seconds":
                yield from numeric_leaves(item, f"{path}/{key}" if path else key)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from numeric_leaves(item, f"{path}/{index}")
    elif isinstance(value, (int, float)):
        yield path, float(value)


def without_records(run: dict[str, Any]) -> dict[str, Any]:
    """The parts of a run's JSON that training and growth determine."""
    return {key: run[key] for key in ("epochs", "growth", "final_test", "final_parameters")}


def p2() -> None:
    """``--pair-records``, ``--pair-search-all`` and the all-candidate search only add fields."""
    ignored = ADDED_KEYS | {"normalization_factors"}
    for optimizer in pair_runs.OPTIMIZERS:
        for install in pair_runs.INSTALLS:
            kinds = ("plain", "records", "search") if install == "single" else ("records", "search")
            runs = {kind: load(f"p2_{optimizer}_{install}_{kind}") for kind in kinds}
            reference = without_records(runs[kinds[0]])
            for kind in kinds[1:]:
                other = without_records(runs[kind])
                found = (diffs(reference, other, ignore=frozenset({"slopes"}))
                         + diffs(other, reference, ignore=ignored))
                check(f"P2 {kind} adds fields and changes nothing else ({optimizer}, {install})",
                      not found and reference["growth"], "; ".join(found[:5]) or f"{len(reference['growth'])} events")
            unsearched = load(f"p2_{optimizer}_{install}_unsearched")
            shorter, longer = without_records(unsearched), without_records(runs["records"])
            found = (diffs(shorter, longer)
                     + diffs(longer, shorter, ignore=frozenset({"line_search_all", "held_out"})))
            if any("line_search_all" in record for record in unsearched["growth"]):
                found.append("the search ran")
            check(f"P2 the all-candidate search changes nothing else ({optimizer}, {install})",
                  not found and shorter["growth"], "; ".join(found[:5]) or f"{len(shorter['growth'])} events")
            wrong, own = [], "pairs-half" if install == "pairs" else "single-svd"
            for event, (one, two) in enumerate(zip(runs["records"]["growth"], runs["search"]["growth"])):
                wrong += [f"e{event} {problem}" for problem in search_value_problems(two)
                          + slope_label_problems(two, install, IMAGES["p2"])
                          + slope_label_problems(one, install, IMAGES["p2"])]
                for name, entry in one["slopes"]["datasets"].items():
                    ours = entry["patterns"]["installed"]["slope"][0]
                    theirs = two["pair_search_all"]["slopes"]["datasets"][name]["patterns"][own]["slope"]
                    if not math.isclose(ours, theirs[two["layer_index"]], rel_tol=1e-4):
                        wrong.append(f"e{event} {name} slope {ours} against {theirs[two['layer_index']]}")
            check(f"P2 the searches' values and the slopes agree with the install and the scores ({optimizer}, "
                  f"{install})", not wrong, "; ".join(wrong[:5]))
        first = [load(f"p2_{optimizer}_{install}_search")["growth"][0]["pair_search_all"]
                 for install in pair_runs.INSTALLS]
        found = diffs(first[0]["singular_values"], first[1]["singular_values"])
        found += diffs(first[0]["majority_signs"], first[1]["majority_signs"])
        # Every value of the four searches: losses, common steps, test losses, slopes.
        numbers = [dict(numeric_leaves({key: search[key] for key in COMPARED_KEYS})) for search in first]
        shared_keys = numbers[0].keys() & numbers[1].keys()
        missing = {key for key in numbers[0].keys() ^ numbers[1].keys() if "chosen_installed_minus_search" not in key}
        found += sorted(missing)[:3]
        largest = 0.0
        for key in shared_keys:
            one, two = numbers[0][key], numbers[1][key]
            if key.startswith("slopes"):
                if not math.isclose(one, two, rel_tol=1e-4, abs_tol=1e-9):
                    found.append(f"{key} {one} against {two}")
            else:
                largest = max(largest, abs(one - two))
        check(f"P2 the two installs of a seed search the same proposals at event 0 ({optimizer})",
              not found and largest < 1e-6, "; ".join(found[:4]) or f"curves within {largest:.0e}")


def own_install_gaps(run: dict[str, Any]) -> list[str]:
    """``install_gaps`` without the all-candidate search: installed losses against the scored ones."""
    problems = []
    for event, record in enumerate(run["growth"]):
        for mode in ("eval", "train"):
            gap = record[f"gap_{mode}"]
            if not record["rejected"] and not (gap is not None and abs(gap) < TOLERANCE):
                problems.append(f"e{event} gap_{mode} {gap}")
        best = record["line_search"][record["amplitudes"].index(record["amplitude"])]
        if best != min(record["line_search"]):
            problems.append(f"e{event} not the best amplitude of its line search")
        if abs(best - record["loss_scored_eval"]) >= TOLERANCE:
            problems.append(f"e{event} scored at {record['loss_scored_eval']}, searched {best}")
    return problems


def pair_event_problems(run: dict[str, Any], install: str) -> list[str]:
    """Problems of every installed event of a run with ``--pair-records``."""
    searched = [record for record in run["growth"] if "line_search_all" in record]
    problems = shared.install_gaps(run)[0] if searched else own_install_gaps(run)
    for event, record in enumerate(run["growth"]):
        if record["install"] != {"single": "single", "pairs": "pairs", "half": "pairs-control-half"}[install]:
            problems.append(f"e{event} install {record['install']}")
        channels = record["neurons"] * (1 if install == "single" else 2)
        if record["added_neurons"] != channels:
            problems.append(f"e{event} {record['neurons']} neurons, {record['added_neurons']} channels")
        if record["rejected"]:
            continue
        start, end = record["channel_range"]
        if end - start != channels:
            problems.append(f"e{event} range {start}-{end}")
        state = record["neurons_installed"]
        fan_out = record["channels_installed"].get("pair_fan_out")
        if install == "single":
            if "pair_symmetry" in record or len(state["active"]) != channels:
                problems.append(f"e{event} single state")
            continue
        if not record["pair_symmetry"]["bitwise"]:
            problems.append(f"e{event} mirror {record['pair_symmetry']}")
        if max(state["rho_in"] + state["gain_asymmetry"] + state["bias_asymmetry"]) != 0:
            problems.append(f"e{event} asymmetric at install")
        if install == "pairs" and not (max(state["rho_out"]) == 0 and state["affine_residual"] < TOLERANCE):
            problems.append(f"e{event} not linear at install: residual {state['affine_residual']}")
        if install == "half" and any(abs(value - 1) > 1e-6 for value in state["rho_out"]):
            problems.append(f"e{event} the control's second columns are not 0")
        if (record["channels_installed"]["fan_out_new"] is not None or not fan_out[0] > 0
                or fan_out[1] != (fan_out[0] if install == "pairs" else 0)):
            problems.append(f"e{event} fan-out of the halves {fan_out}")
    return problems


def p3() -> None:
    """Ten events of single neurons, pairs and the half control at the same cap."""
    for optimizer in pair_runs.OPTIMIZERS:
        runs = {install: load(f"p3_{optimizer}_{install}") for install in ("single", "pairs", "half")}
        single = runs["single"]
        for install, run in runs.items():
            installed = [record for record in run["growth"] if not record["rejected"]]
            regrowths = sum(record["channel_range"][0] > 0 for record in installed)
            problems = pair_event_problems(run, install)
            if run["status"] != "done" or len(run["growth"]) != 10:
                problems.append(f"status {run['status']}, {len(run['growth'])} events")
            check(f"P3 every install has the planned channels, matches its search within {TOLERANCE:.0e} and, "
                  f"for pairs, is mirrored bit for bit ({optimizer}, {install})", not problems and installed,
                  "; ".join(problems[:5]) or f"{len(installed)} installs, {regrowths} regrowths")
            steps = [(event, step) for event, record in enumerate(run["growth"])
                     for step in record.get("neuron_steps", [])]
            wrong = []
            for event, step in steps:
                # 10 steps per epoch: the state at step 10 is the next epoch's.
                epoch = next(state for state in run["epochs"][run["growth"][event]["epoch"]]["neurons"]
                             if state["event"] == event)
                if step["step"] != 10 or {k: v for k, v in step.items() if k != "step"} != epoch:
                    wrong.append(f"e{event} step {step['step']}")
            check(f"P3 the state logged at step 10 is the epoch's ({optimizer}, {install})",
                  not wrong and len(steps) == len(installed), "; ".join(wrong[:5]) or f"{len(steps)} states")
            ablation = run["final_ablation"]
            halves = ablation.get("pair_halves")
            expected = None if install == "single" else len(installed)
            complete = "error" not in ablation and (
                halves is None if expected is None
                else len(halves["events"]) == expected
                and sorted(halves["all"]) == ["first", "less_active", "more_active", "second"]
            )
            check(f"P3 the final ablation ends on the intact network and holds the halves ({optimizer}, {install})",
                  complete, str(ablation.get("error", "")))
        for install in ("pairs", "half"):
            ours, theirs = runs[install]["growth"][0], single["growth"][0]
            found = [key for key in ("first_order_improvements", "parameter_update_decreases",
                                     "new_neuron_improvements", "free_choice_index", "layer_index", "neurons")
                     if ours[key] != theirs[key]]
            search, reference = ours["line_search_all"], theirs["line_search_all"]
            found += [key for key in ("neurons", "normalization_factors") if search[key] != reference[key]]
            check(f"P3 event 0 has the single run's scores, choice and normalisation, bit for bit "
                  f"({optimizer}, {install})", not found, "; ".join(found))
            if install == "half":
                largest = max(abs(a - b) for one, two in zip(search["curves"], reference["curves"])
                              for a, b in zip(one, two))
                check(f"P3 the half control's event-0 search is the single neurons' ({optimizer})",
                      largest < TOLERANCE, f"max {largest:.0e}")
        first = runs["pairs"]["epochs"][: runs["pairs"]["growth"][0]["epoch"]]
        found = diffs(first, single["epochs"][: len(first)], ignore=frozenset({"parameters_after_growth"}))
        check(f"P3 pairs and single neurons train alike until event 0 ({optimizer})", not found, "; ".join(found[:4]))


def p4() -> None:
    """Configurations and names, without running."""
    new, old = shared.module(HARNESS, "new_harness"), shared.module(shared.OLD, "old_harness")
    old_configurations, new_configurations = old.followup_configurations(), new.followup_configurations()
    added = ("pair_install", "pair_control_half", "pair_search_all", "pair_records", "selection_cap", "branch_event",
             "branch_set", "replicate_tag", "hidden_widths", "growth_amounts", "control_image_order", "open_layers", "open_amounts",
             "open_dates", "open_start", "start_from_growing", "open_epochs", "restart_dates")
    unchanged = all(
        {key: value for key, value in ours.items() if key not in added} == theirs
        and not any(ours[key] for key in added)
        for theirs, ours in zip(old_configurations, new_configurations)
    )
    names = [new.run_name(new.parse_arguments(["--followup-index", str(index)]))
             for index in range(len(new_configurations))]
    old_names = [old.run_name(old.parse_arguments(["--followup-index", str(index)])) for index in range(251)]
    check("P4 indices 0-250 unchanged, names included",
          len(old_configurations) == 251 and unchanged and names[:251] == old_names)
    repeated = sorted({name for name in names if names.count(name) > 1})
    check("P4 run names unique (only index 41 repeats 25)",
          repeated == ["resnet18_sgd_baseline_eval_seed0"], str(repeated))
    expected = [(optimizer, seed, pairs, False, cap, True, 8, False)
                for optimizer in ("sgd", "adam") for pairs, cap in ((False, 32), (True, 16)) for seed in range(10)]
    expected += [("adam", seed, pairs, half, cap, False, None, True)
                 for pairs, half, cap in ((False, False, 32), (True, False, 16), (True, False, 32), (True, True, 16))
                 for seed in range(6)]
    expected += [("adam", seed, pairs, half, cap, False, None, True)
                 for pairs, half, cap in ((False, False, 32), (True, False, 16), (True, True, 16))
                 for seed in range(20)]
    parsed = [new.parse_arguments(["--followup-index", str(index)]) for index in range(251, 375)]
    actual = [(a.optimizer, a.seed, a.pair_install, a.pair_control_half, a.max_added_neurons, a.pair_search_all,
               a.stop_after_epoch, a.final_ablation) for a in parsed]
    common = all(a.variant == "V3" and a.identity_gain_floor == 1.0 and a.gain_floor_scope == "all"
                 and a.scoring == "eval" and a.zero_width_bn_fix and a.pair_records
                 and a.select_by == "score" and a.sign_rule is None and not a.sign_search_all
                 and a.epochs == 50 and a.growth_every == 2 and a.model == "resnet18" and a.pair_search_cap == 32
                 and a.force_layers is None and a.force_from_run is None and not a.keep_optimizer_state
                 and tuple(float(value) for value in a.amplitudes.split(",")) == new.PAIR_AMPLITUDES for a in parsed)
    caps = [a.selection_cap for a in parsed] == [None] * 64 + [16] * 60
    searches = [(a.line_search_all, a.held_out_search) for a in parsed] == [(True, True)] * 64 + [(False, False)] * 60
    check("P4 indices 251-374 configured as designed",
          actual == expected and common and caps and searches and len(parsed) == 124)
    stage_pb = {"selection_cap": 16, "line_search_all": False, "held_out_search": False}
    check("P4 315-374 are the first design's arms with a selection cap and no search, seed by seed", all(
        new_configurations[first + seed] == new_configurations[model] | stage_pb | {"seed": seed}
        for first, model in ((315, 291), (335, 297), (355, 309)) for seed in range(20)))
    ratios = []
    for index in (315, 335, 355):
        full, smoke = (new.parse_arguments(["--followup-index", str(index), *extra]) for extra in ([], ["--smoke"]))
        ratios.append(smoke.selection_cap * full.max_added_neurons == full.selection_cap * smoke.max_added_neurons
                      and smoke.max_added_neurons * full.pair_search_cap == full.max_added_neurons * smoke.pair_search_cap)
    check("P4 --smoke keeps the ratios of the caps", all(ratios), str(ratios))
    grid = new.PAIR_AMPLITUDES
    check("P4 the amplitude grid is 0 and 2^(j/2), j = -16..20",
          len(grid) == 38 and grid[0] == 0 and grid[1] == 2.0**-8 and grid[-1] == 2.0**10
          and all(abs(b / a - math.sqrt(2)) < 1e-12 for a, b in zip(grid[1:], grid[2:])))


def capped_selection_problems(record: dict[str, Any], arguments: argparse.Namespace) -> list[str]:
    """What is wrong with one event's ``capped_selection``, from the event's own scores.

    At the installed cap the scores are the installed ones. Below it, each lies
    between its layer's existing-weight part and its installed score.
    """
    selection, full = record["capped_selection"], record["first_order_improvements"]
    scores, problems = selection["scores"], []
    if selection["cap"] != arguments.selection_cap or selection["index"] != record["layer_index"]:
        problems.append(f"cap {selection['cap']}, index {selection['index']}, grew {record['layer_index']}")
    if len(scores) != len(full) or selection["index"] != max(range(len(scores)), key=scores.__getitem__):
        problems.append("the index is not the best capped score's")
    if arguments.selection_cap == arguments.max_added_neurons:
        if scores != full:
            problems.append("scores at the installed cap differ from the installed ones")
    elif not all(part < score <= total * (1 + 1e-6)
                 for part, score, total in zip(record["parameter_update_decreases"], scores, full)):
        problems.append("a capped score outside its bounds")
    return problems


def p5() -> None:
    """One run per cell of stages PA and PB, end to end, with every planned record."""
    harness = shared.module(HARNESS, "harness_p5")
    for index in SMOKE_INDICES:
        directory = shared.OUT / f"p5_index{index}"
        files = list(directory.glob("*.json")) if directory.exists() else []
        run = json.loads(files[0].read_text()) if files else {}
        arguments = harness.parse_arguments(["--device", "cpu", "--smoke", "--followup-index", str(index)])
        install = "half" if arguments.pair_control_half else "pairs" if arguments.pair_install else "single"
        full = harness.parse_arguments(["--followup-index", str(index)])
        problems = [] if run.get("growth") else ["no events"]
        if arguments.max_added_neurons * full.pair_search_cap != full.max_added_neurons * arguments.pair_search_cap:
            problems.append(f"smoke caps {arguments.max_added_neurons} and {arguments.pair_search_cap}")
        images = {name: number for name, number in IMAGES["p5"].items()
                  if name != "held_out" or arguments.held_out_search}
        if not problems:
            problems += pair_event_problems(run, install)
            for event, record in enumerate(run["growth"]):
                if len(record["line_search"]) != 38:
                    problems.append(f"e{event} {len(record['line_search'])} amplitudes")
                selection = record.get("capped_selection")
                if arguments.selection_cap is None:
                    if selection is not None:
                        problems.append(f"e{event} unexpected capped selection")
                elif selection is None:
                    problems.append(f"e{event} no capped selection")
                else:
                    problems += [f"e{event} {p}" for p in capped_selection_problems(record, arguments)]
                if ("line_search_all" in record) != arguments.line_search_all:
                    problems.append(f"e{event} all-candidate search {'line_search_all' in record}")
                problems += [f"e{event} {p}" for p in slope_label_problems(record, install, images)]
                if arguments.pair_search_all:
                    problems += [f"e{event} {p}" for p in search_value_problems(record)]
                    search = record["pair_search_all"]
                    if sorted(search["searches"]) != sorted(harness.PAIR_PATTERNS):
                        problems.append(f"e{event} patterns {sorted(search['searches'])}")
                    if search["own_pattern"] != ("pairs-half" if install == "pairs" else "single-svd"):
                        problems.append(f"e{event} own pattern {search['own_pattern']}")
                    if any("held_out_loss_best_eval" not in s or "loss_best_train_installed" not in s
                           for s in search["searches"].values()):
                        problems.append(f"e{event} losses missing")
            if arguments.final_ablation:
                ablation = run.get("final_ablation") or {"error": "missing"}
                installs = sum(not record["rejected"] for record in run["growth"])
                halves = (ablation.get("pair_halves") or {}).get("events", [])
                if "error" in ablation or (install != "single" and len(halves) != installs):
                    problems.append(f"final ablation {ablation.get('error', f'{len(halves)} halves')}")
        status = "done" if arguments.stop_after_epoch is None else "stopped"
        name = files[0].stem if files else "-"
        log_path = directory / "log.txt"
        log = log_path.read_text().strip().splitlines() if log_path.exists() else ["missing"]
        good = run.get("status") == status and not problems and name == harness.run_name(arguments)
        check(f"P5 index {index} end to end ({name})", good,
              f"status {run.get('status')}, {'; '.join(problems[:4]) or 'records ok'}"
              + ("" if good else " | " + (log[-1] if log else "")))


def main() -> int:
    """Run every comparison on the given runs directory (or P0 alone).

    Returns
    -------
    int
        0 if every check passed, else 1
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs_dir", nargs="?")
    parser.add_argument("old_harness", nargs="?")
    parser.add_argument("--unit-only", action="store_true", help="run P0 only (no runs needed)")
    parser.add_argument("--unit-part", choices=tuple(UNIT_PARTS), default=None, help="run one part of P0 only")
    parsed = parser.parse_args()
    unit = parsed.unit_only or parsed.unit_part is not None
    if unit:
        functions = (p0,) if parsed.unit_part is None else (partial(p0, (parsed.unit_part,)),)
    else:
        if parsed.runs_dir is None or parsed.old_harness is None:
            parser.error("give <runs dir> and <old harness>, or --unit-only")
        shared.OUT, shared.OLD = Path(parsed.runs_dir), Path(parsed.old_harness)
        functions = (p1, p2, p3, p4, p5)
    for function in functions:
        try:
            function()
        except Exception as error:  # report and continue
            name = getattr(function, "__name__", "p0")
            check(f"{name} raised", False, f"{type(error).__name__}: {error}")
            traceback.print_exc()
    passed = sum(ok for _name, ok in shared.results)
    print(f"\n{passed}/{len(shared.results)} checks passed")
    return 0 if passed == len(shared.results) else 1


if __name__ == "__main__":
    sys.exit(main())
