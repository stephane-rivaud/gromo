"""CIFAR-10 growth comparison for the BatchNorm growth prototype.

Grows a ResNet-18 (pre-activation or post-activation blocks) from narrow layers with TINY (gromo's default
growth) and compares how new channels go through a GrowingBatchNorm:

* ``--variant``: ``baseline`` (118be45b behaviour) or ``V3`` (honest scoring and
  identity init), selected through ``GROMO_BN_GROWTH``;
* ``--scoring``: the mode of the growth computations (statistics and the
  amplitude line search). ``eval`` is gromo's current practice (running
  statistics, see ``compute_statistics`` and ``evaluate_model``); ``train`` uses
  batch statistics in every BatchNorm and restores their buffers afterwards.

Every arm runs the same schedule (epochs, growth events, statistics and scoring
batches), so compute is equal up to the size of what is grown. Per growth event
it records the line-search curve, the scored loss at the chosen amplitude in both
modes, the installed loss in both modes, and how much of the amplitude survives
the grown norm on held-out data. Results go to one JSON file per run, rewritten
after every epoch.

Example (smoke test)::

    PYTHONPATH=src python experiments/bn_growth/cifar_growth.py --smoke \\
        --data-root dataset --output-dir /tmp/bn-growth
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import itertools
import json
import math
import os
import pickle
import platform
import signal
import socket
import sys
import tarfile
import time
import urllib.request
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR10_MD5 = "c58f30108f718f92721af3b95e74349a"
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
DEFAULT_AMPLITUDES = tuple([0.0] + [2.0**k for k in range(-8, 11)])
ARMS = (("baseline", "eval"), ("V3", "eval"), ("baseline", "train"), ("V3", "train"))
GRID_MODELS = ("resnet18", "resnet18post")
MODELS = ("resnet18", "resnet18post", "vgg11")
GRID_OPTIMIZERS = ("sgd", "adam")
GRID_SEEDS = (0, 1, 2)


# ---------------------------------------------------------------------------
# Command line and grid
# ---------------------------------------------------------------------------


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Returns
    -------
    argparse.Namespace
        run configuration
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--grid-index", type=int, default=None,
                        help="index into models x optimizers x seeds x arms; "
                        "overrides --model, --optimizer, --seed, --variant, --scoring")
    parser.add_argument("--grid-models", default=",".join(GRID_MODELS))
    parser.add_argument("--grid-optimizers", default=",".join(GRID_OPTIMIZERS))
    parser.add_argument("--grid-seeds", default=",".join(map(str, GRID_SEEDS)))
    parser.add_argument("--model", choices=MODELS, default="resnet18")
    parser.add_argument("--optimizer", choices=GRID_OPTIMIZERS, default="sgd")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variant", choices=("baseline", "V1", "V2", "V3"), default="V3")
    parser.add_argument("--scoring", choices=("eval", "train"), default="eval")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--growth-every", type=int, default=2,
                        help="grow after every this many epochs")
    parser.add_argument("--last-growth-epoch", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--stats-batches", type=int, default=16)
    parser.add_argument("--scoring-batches", type=int, default=8)
    parser.add_argument("--scoring-batch-size", type=int, default=256)
    parser.add_argument("--max-added-neurons", type=int, default=32)
    parser.add_argument("--statistical-threshold", type=float, default=1e-3)
    parser.add_argument("--candidate-normalization", default="legacy_normalization",
                        help="normalization_type of normalize_optimal_updates, or 'none'")
    parser.add_argument("--update-dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--amplitudes", default=None,
                        help="comma-separated amplitude grid (default 0 and 2^-8..2^10)")
    parser.add_argument("--sgd-lr", type=float, default=0.05)
    parser.add_argument("--adam-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--data-root", default=os.environ.get("CIFAR10_ROOT", "dataset"))
    parser.add_argument("--download", action="store_true",
                        help="download CIFAR-10 into --data-root if it is missing")
    parser.add_argument("--output-dir", default=None,
                        help="default: $MARGARET_JOB_DIR/results or ./results")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit-train-batches", type=int, default=None)
    parser.add_argument("--limit-test-batches", type=int, default=None)
    parser.add_argument("--min-gpu-memory-gb", type=float, default=0.0,
                        help="exit (code 3, no JSON) on a GPU with less total memory")
    parser.add_argument("--smoke", action="store_true",
                        help="tiny schedule for a quick end-to-end check")
    arguments = parser.parse_args(argv)
    if arguments.grid_index is not None:
        apply_grid_index(arguments)
    if arguments.smoke:
        arguments.epochs = 3
        arguments.growth_every = 1
        arguments.last_growth_epoch = 2
        arguments.stats_batches = 2
        arguments.scoring_batches = 2
        arguments.scoring_batch_size = 64
        arguments.batch_size = 64
        arguments.limit_train_batches = arguments.limit_train_batches or 10
        arguments.limit_test_batches = arguments.limit_test_batches or 4
        arguments.max_added_neurons = min(arguments.max_added_neurons, 4)
    return arguments


def apply_grid_index(arguments: argparse.Namespace) -> None:
    """Set model, optimizer, seed, variant and scoring from ``--grid-index``.

    The four arms of one (model, optimizer, seed) are consecutive indices.

    Raises
    ------
    IndexError
        if the index is outside the grid
    """
    models = arguments.grid_models.split(",")
    optimizers = arguments.grid_optimizers.split(",")
    seeds = [int(seed) for seed in arguments.grid_seeds.split(",")]
    grid = list(itertools.product(models, optimizers, seeds, ARMS))
    if not 0 <= arguments.grid_index < len(grid):
        raise IndexError(f"grid index {arguments.grid_index} outside 0..{len(grid) - 1}")
    model, optimizer, seed, (variant, scoring) = grid[arguments.grid_index]
    arguments.model, arguments.optimizer, arguments.seed = model, optimizer, seed
    arguments.variant, arguments.scoring = variant, scoring


def run_name(arguments: argparse.Namespace) -> str:
    """Name of the run, used for its JSON file."""
    return (
        f"{arguments.model}_{arguments.optimizer}_{arguments.variant}_"
        f"{arguments.scoring}_seed{arguments.seed}"
    )


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def find_cifar10(data_root: str, download: bool) -> Path:
    """Directory ``cifar-10-batches-py`` under ``data_root`` (downloaded if asked).

    Returns
    -------
    Path
        the directory holding the CIFAR-10 python batches

    Raises
    ------
    FileNotFoundError
        if CIFAR-10 is missing and ``download`` is False
    ValueError
        if the downloaded archive has the wrong checksum
    """
    root = Path(data_root)
    candidates = [root / "cifar-10-batches-py", *root.glob("*/cifar-10-batches-py")]
    for candidate in candidates:
        if (candidate / "data_batch_1").exists() and (candidate / "test_batch").exists():
            return candidate
    if not download:
        raise FileNotFoundError(f"no cifar-10-batches-py under {root}; use --download")
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "cifar-10-python.tar.gz"
    partial = archive.with_suffix(".partial")
    print(f"downloading {CIFAR10_URL} to {archive}", flush=True)
    urllib.request.urlretrieve(CIFAR10_URL, partial)
    digest = hashlib.md5(partial.read_bytes()).hexdigest()
    if digest != CIFAR10_MD5:
        partial.unlink()
        raise ValueError(f"CIFAR-10 archive checksum {digest} != {CIFAR10_MD5}")
    partial.rename(archive)
    with tarfile.open(archive) as handle:
        handle.extractall(root, filter="data")
    return root / "cifar-10-batches-py"


def load_cifar10(directory: Path, device: torch.device) -> dict[str, torch.Tensor]:
    """CIFAR-10 as normalised float tensors on ``device``.

    Returns
    -------
    dict[str, torch.Tensor]
        ``train_x``, ``train_y``, ``test_x``, ``test_y``
    """

    def read(names: list[str]) -> tuple[np.ndarray, np.ndarray]:
        images, labels = [], []
        for name in names:
            with open(directory / name, "rb") as handle:
                batch = pickle.load(handle, encoding="bytes")
            images.append(batch[b"data"])
            labels.extend(batch[b"labels"])
        return np.concatenate(images), np.asarray(labels)

    mean = torch.tensor(CIFAR10_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_STD, device=device).view(1, 3, 1, 1)

    def to_tensor(images: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(images).to(device).view(-1, 3, 32, 32).float() / 255.0
        return (tensor - mean) / std

    train_images, train_labels = read([f"data_batch_{index}" for index in range(1, 6)])
    test_images, test_labels = read(["test_batch"])
    return {
        "train_x": to_tensor(train_images),
        "train_y": torch.from_numpy(train_labels).to(device),
        "test_x": to_tensor(test_images),
        "test_y": torch.from_numpy(test_labels).to(device),
    }


def augment(images: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Random crop (reflect padding 4) and horizontal flip, on the images' device.

    Returns
    -------
    torch.Tensor
        augmented batch
    """
    batch, channels, height, width = images.shape
    device = images.device
    padded = F.pad(images, (4, 4, 4, 4), mode="reflect")
    top = torch.randint(0, 9, (batch,), generator=generator, device=device)
    left = torch.randint(0, 9, (batch,), generator=generator, device=device)
    rows = (top[:, None] + torch.arange(height, device=device)[None])[:, None, :, None]
    columns = (left[:, None] + torch.arange(width, device=device)[None])[:, None, None, :]
    batch_index = torch.arange(batch, device=device)[:, None, None, None]
    channel_index = torch.arange(channels, device=device)[None, :, None, None]
    cropped = padded[batch_index, channel_index, rows, columns]
    flip = torch.rand(batch, generator=generator, device=device) < 0.5
    return torch.where(flip[:, None, None, None], cropped.flip(3), cropped)


def training_batches(
    data: dict[str, torch.Tensor],
    batch_size: int,
    generator: torch.Generator,
    limit: int | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """One epoch of shuffled, augmented training batches (last partial batch dropped).

    Yields
    ------
    tuple[torch.Tensor, torch.Tensor]
        images and labels
    """
    number = data["train_x"].shape[0]
    order = torch.randperm(number, generator=generator, device=data["train_x"].device)
    batches = number // batch_size
    if limit is not None:
        batches = min(batches, limit)
    for index in range(batches):
        selection = order[index * batch_size : (index + 1) * batch_size]
        yield augment(data["train_x"][selection], generator), data["train_y"][selection]


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def build_model(name: str, device: torch.device) -> nn.Module:
    """A growing ResNet-18 (hidden channels 0) or VGG-11 (growable convs at 1/32).

    ``resnet18`` uses pre-activation blocks starting at hidden width 0;
    ``resnet18post`` classical conv-BN-ReLU blocks, which need a positive hidden
    width, starting at 1/8 of the ResNet-18 widths. ``vgg11`` fails at its second growth at 118be45b (a
    statistic keeps its old size), so it is not in the grid.

    Returns
    -------
    nn.Module
        the model, with BatchNorm after every growable layer
    """
    if name in ("resnet18", "resnet18post"):
        from gromo.containers.resnet import init_full_resnet_structure

        return init_full_resnet_structure(
            input_shape=(3, 32, 32),
            out_features=10,
            device=device,
            small_inputs=True,
            hidden_channels=(0, 0, 0, 0) if name == "resnet18" else (8, 16, 32, 64),
            number_of_blocks_per_stage=2,
            inplanes=64,
            nb_stages=4,
            use_preactivation=name == "resnet18",
            normalization="batch",
        )
    from gromo.containers.vgg import init_full_vgg_structure

    return init_full_vgg_structure(
        input_shape=(3, 32, 32),
        out_features=10,
        device=device,
        normalization="batch",
        number_of_conv_per_stage=(1, 1, 2, 2, 2),
        nb_stages=5,
        dropout=0.0,
        number_of_fc_layers=1,
        fc_layer_width=512,
        reduction_factor=1 / 32,
    )


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def batch_norms(model: nn.Module) -> list[nn.modules.batchnorm._BatchNorm]:
    """Every BatchNorm module of the model."""
    return [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


@contextlib.contextmanager
def growth_mode(model: nn.Module, mode: str) -> Iterator[None]:
    """Mode of the growth computations.

    ``eval``: the whole model in eval mode (running statistics). ``train``: the
    model in eval mode except the BatchNorms, which use batch statistics; their
    buffers are restored on exit, so no running statistic changes. Never wrap a
    structural change (``apply_change``) in it.

    Yields
    ------
    None
    """
    was_training = model.training
    model.eval()
    saved: list[tuple[nn.Module, dict[str, torch.Tensor]]] = []
    if mode == "train":
        for norm in batch_norms(model):
            saved.append(
                (norm, {k: v.detach().clone() for k, v in norm._buffers.items() if v is not None})
            )
            norm.train()
    try:
        yield
    finally:
        with torch.no_grad():
            for norm, buffers in saved:
                for key, value in buffers.items():
                    norm._buffers[key].copy_(value)
        model.train(was_training)


@torch.no_grad()
def mean_loss(
    model: nn.Module,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    extended: bool,
) -> float:
    """Mean cross-entropy over fixed batches, in the current mode.

    Returns
    -------
    float
        mean loss (NaN if it is not finite)
    """
    total, count = 0.0, 0
    for inputs, labels in batches:
        outputs = model.extended_forward(inputs) if extended else model(inputs)
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        total += F.cross_entropy(outputs, labels, reduction="sum").item()
        count += labels.shape[0]
    value = total / count
    return value if math.isfinite(value) else float("nan")


@torch.no_grad()
def evaluate(
    model: nn.Module, data: dict[str, torch.Tensor], limit: int | None, batch_size: int = 1000
) -> tuple[float, float]:
    """Test loss and accuracy in eval mode.

    Returns
    -------
    tuple[float, float]
        mean loss, accuracy
    """
    model.eval()
    total, correct, count = 0.0, 0, 0
    number = data["test_x"].shape[0]
    batches = math.ceil(number / batch_size)
    if limit is not None:
        batches = min(batches, limit)
    for index in range(batches):
        inputs = data["test_x"][index * batch_size : (index + 1) * batch_size]
        labels = data["test_y"][index * batch_size : (index + 1) * batch_size]
        outputs = model(inputs)
        total += F.cross_entropy(outputs, labels, reduction="sum").item()
        correct += (outputs.argmax(1) == labels).sum().item()
        count += labels.shape[0]
    return total / count, correct / count


# ---------------------------------------------------------------------------
# Growth
# ---------------------------------------------------------------------------


def growth_target(layer: nn.Module) -> tuple[nn.Module, nn.Module]:
    """The module whose output grows and the module whose input grows.

    Returns
    -------
    tuple[nn.Module, nn.Module]
        (previous module holding ``extended_output_layer``, second layer)
    """
    second_layer = getattr(layer, "second_layer", layer)
    return second_layer.previous_module, second_layer


def new_channel_survival(
    model: nn.Module,
    previous_module: nn.Module,
    inputs: torch.Tensor,
    added: int,
    amplitude: float,
    row_scale: float,
    mode: str,
) -> dict[str, float | None]:
    """How much of the amplitude survives the grown norm on held-out inputs.

    With ``z_in`` the new channels entering the norm and ``z = z_in / row_scale``
    the unit-scale pre-activation, the survival is ``std(norm output) / (s std(z))``
    per channel: 1 when the norm passes ``s z`` through (identity init), about
    ``1 / (s std(z))`` when it standardises the new channels (baseline).

    Returns
    -------
    dict[str, float | None]
        median, min and max survival over the new channels (None when s = 0 or
        there is no norm)
    """
    norm = previous_module._leading_growing_batch_norm()
    empty = {"median": None, "min": None, "max": None}
    if norm is None or added == 0 or amplitude == 0.0:
        return empty
    captured: dict[str, torch.Tensor] = {}

    def hook(_module: nn.Module, hook_inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        captured["in"] = hook_inputs[0][:, -added:].detach()
        captured["out"] = output[:, -added:].detach()

    handle = norm.register_forward_hook(hook)
    try:
        with growth_mode(model, mode), torch.no_grad():
            model(inputs)
    finally:
        handle.remove()

    def per_channel_std(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.transpose(0, 1).reshape(added, -1).double().std(dim=1)

    unit_std = per_channel_std(captured["in"]) / row_scale
    ratio = per_channel_std(captured["out"]) / (amplitude * unit_std)
    ratio = ratio[torch.isfinite(ratio)]
    if ratio.numel() == 0:
        return empty
    return {
        "median": ratio.median().item(),
        "min": ratio.min().item(),
        "max": ratio.max().item(),
    }


def grow_once(
    model: nn.Module,
    arguments: argparse.Namespace,
    statistics_batches: list[tuple[torch.Tensor, torch.Tensor]],
    scoring_batches: list[tuple[torch.Tensor, torch.Tensor]],
    probe_inputs: torch.Tensor,
    amplitudes: tuple[float, ...],
) -> dict[str, Any]:
    """One TINY growth event, scored and measured.

    Returns
    -------
    dict[str, Any]
        record of the event
    """
    from gromo.modules.growing_normalisation import bn_growth_identity_init

    dtype = torch.float64 if arguments.update_dtype == "float64" else torch.float32
    mode = arguments.scoring
    record: dict[str, Any] = {}
    started = time.time()

    model.set_growing_layers(scheduling_method="all")
    with growth_mode(model, mode):
        model.init_computation()
        for inputs, labels in statistics_batches:
            model.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(inputs), labels, reduction="sum")
            loss.backward()
            model.update_computation()
        model.compute_optimal_updates(
            maximum_added_neurons=arguments.max_added_neurons,
            statistical_threshold=arguments.statistical_threshold,
            dtype=dtype,
        )
        model.reset_computation()
    model.zero_grad(set_to_none=True)

    improvements = [float(layer.first_order_improvement) for layer in model._growing_layers]
    selected = model.select_best_update()
    layer = model.currently_updated_layer
    previous_module, second_layer = growth_target(layer)
    extension = previous_module.extended_output_layer
    added = 0 if extension is None else int(extension.weight.shape[0])
    record.update(
        layer_index=int(selected),
        layer_name=str(getattr(second_layer, "name", type(layer).__name__)),
        first_order_improvements=improvements,
        added_neurons=added,
    )
    if arguments.candidate_normalization != "none" and added > 0:
        layer.normalize_optimal_updates(normalization_type=arguments.candidate_normalization)

    with growth_mode(model, mode):
        curve = []
        for amplitude in amplitudes:
            model.set_scaling_factor(amplitude)
            curve.append(mean_loss(model, scoring_batches, extended=True))
    finite = [(loss, amplitude) for loss, amplitude in zip(curve, amplitudes) if math.isfinite(loss)]
    best_amplitude = min(finite)[1] if finite else 0.0
    record.update(amplitudes=list(amplitudes), line_search=curve, amplitude=best_amplitude)

    model.set_scaling_factor(best_amplitude)
    for evaluation_mode in ("eval", "train"):
        with growth_mode(model, evaluation_mode):
            record[f"loss_before_{evaluation_mode}"] = mean_loss(model, scoring_batches, extended=False)
            record[f"loss_scored_{evaluation_mode}"] = mean_loss(model, scoring_batches, extended=True)

    norm = previous_module._leading_growing_batch_norm()
    identity_init = bool(
        norm is not None
        and added > 0
        and bn_growth_identity_init()
        and norm.identity_init_applies(previous_module._current_extension_moments(), added, warn=False)
    )
    row_scale = 1.0 if identity_init else best_amplitude
    record["identity_init"] = identity_init

    record["rejected"] = best_amplitude == 0.0
    if record["rejected"]:
        # s* = 0 would install neurons with zero fan-out (and zero fan-in or zero
        # gain): they never receive a gradient. Count the event as failed instead.
        layer.delete_update()
        model.currently_updated_layer_index = None
        for evaluation_mode in ("eval", "train"):
            record[f"loss_installed_{evaluation_mode}"] = record[f"loss_before_{evaluation_mode}"]
            record[f"gap_{evaluation_mode}"] = None
            record[f"survival_{evaluation_mode}"] = {"median": None, "min": None, "max": None}
        record["parameters"] = count_parameters(model)
        record["seconds"] = time.time() - started
        return record

    model.apply_change()
    layer.delete_update()
    model.currently_updated_layer_index = None

    for evaluation_mode in ("eval", "train"):
        with growth_mode(model, evaluation_mode):
            record[f"loss_installed_{evaluation_mode}"] = mean_loss(model, scoring_batches, extended=False)
        record[f"gap_{evaluation_mode}"] = (
            record[f"loss_installed_{evaluation_mode}"] - record[f"loss_scored_{evaluation_mode}"]
        )
    for evaluation_mode in ("eval", "train"):
        record[f"survival_{evaluation_mode}"] = new_channel_survival(
            model, previous_module, probe_inputs, added, best_amplitude,
            row_scale if row_scale != 0 else 1.0, evaluation_mode,
        )
    record["parameters"] = count_parameters(model)
    record["seconds"] = time.time() - started
    return record


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def make_optimizer(model: nn.Module, arguments: argparse.Namespace, learning_rate: float) -> torch.optim.Optimizer:
    """A fresh optimizer over the current parameters.

    Returns
    -------
    torch.optim.Optimizer
        SGD with Nesterov momentum or Adam
    """
    if arguments.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9,
                               nesterov=True, weight_decay=arguments.weight_decay)
    return torch.optim.Adam(model.parameters(), lr=learning_rate)


def cosine_learning_rate(base: float, epoch: int, epochs: int) -> float:
    """Cosine schedule value at the start of ``epoch`` (0-based)."""
    return base * 0.5 * (1.0 + math.cos(math.pi * epoch / epochs))


def finite_or_none(value: Any) -> Any:
    """Replace non-finite floats by None, recursively, so the JSON stays strict."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: finite_or_none(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_or_none(item) for item in value]
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write strict JSON atomically (non-finite floats become null)."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(finite_or_none(payload), indent=1, allow_nan=False))
    temporary.replace(path)


def reset_peak_memory(device: torch.device) -> None:
    """Reset the CUDA peak-memory counter (no-op off CUDA)."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory_gib(device: torch.device) -> float | None:
    """Peak CUDA memory allocated since the last reset, in GiB (None off CUDA)."""
    if device.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated(device) / 2**30


class Terminated(Exception):
    """Raised by the SIGTERM handler (Slurm time limit, cancellation, preemption)."""


def raise_terminated(signal_number: int, _frame: Any) -> None:
    """SIGTERM handler: unwind so the run records status ``killed``.

    Raises
    ------
    Terminated
        always
    """
    raise Terminated(f"received signal {signal_number}")


def environment_record(device: torch.device) -> dict[str, Any]:
    """Hardware and software of the run."""
    import gromo

    return {
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "gromo_file": gromo.__file__,
        "gromo_sha": os.environ.get("MARGARET_SHA"),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
    }


def main(argv: list[str] | None = None) -> int:
    """Run one configuration.

    The run's JSON is written before anything that can fail on the node (data
    loading, the first CUDA kernel), then after every epoch. Its status ends as
    ``done``, ``failed`` (exception) or ``killed`` (SIGTERM: time limit,
    cancellation, preemption); a JSON left at ``running`` means a hard kill.

    Returns
    -------
    int
        exit code
    """
    arguments = parse_arguments(argv)
    os.environ["GROMO_BN_GROWTH"] = arguments.variant
    warnings.filterwarnings("once", category=UserWarning)
    signal.signal(signal.SIGTERM, raise_terminated)
    device = torch.device(arguments.device)
    torch.manual_seed(arguments.seed)
    np.random.seed(arguments.seed)
    # Same algorithms and full fp32 on every GPU model, so the arms of one seed
    # only differ by the arm until the first growth decision.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    amplitudes = (
        tuple(float(value) for value in arguments.amplitudes.split(","))
        if arguments.amplitudes
        else DEFAULT_AMPLITUDES
    )
    output_dir = Path(
        arguments.output_dir
        or Path(os.environ.get("MARGARET_JOB_DIR", ".")) / "results"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    name = run_name(arguments)
    output_path = output_dir / f"{name}.json"
    if device.type == "cuda" and arguments.min_gpu_memory_gb > 0:
        total_gb = torch.cuda.get_device_properties(device).total_memory / 2**30
        if total_gb < arguments.min_gpu_memory_gb:
            print(
                f"{name}: {torch.cuda.get_device_name(device)} has {total_gb:.1f} GiB "
                f"< --min-gpu-memory-gb {arguments.min_gpu_memory_gb}: not running",
                flush=True,
            )
            return 3
    payload: dict[str, Any] = {
        "run": name,
        "config": vars(arguments),
        "environment": environment_record(device),
        "epochs": [],
        "growth": [],
        "status": "running",
    }
    write_json(output_path, payload)
    print(f"{name}: {payload['environment']['gpu']} on {payload['environment']['host']}", flush=True)

    started = time.time()
    try:
        model = build_model(arguments.model, device)
        data = load_cifar10(find_cifar10(arguments.data_root, arguments.download), device)
        generator = torch.Generator(device=device)
        generator.manual_seed(arguments.seed)
        probe_generator = torch.Generator(device=device)
        probe_generator.manual_seed(10_000 + arguments.seed)
        base_lr = arguments.sgd_lr if arguments.optimizer == "sgd" else arguments.adam_lr
        payload["initial_parameters"] = count_parameters(model)
        test_loss, test_accuracy = evaluate(model, data, arguments.limit_test_batches)
        payload["initial_test"] = {"loss": test_loss, "accuracy": test_accuracy}
        write_json(output_path, payload)
        optimizer = make_optimizer(model, arguments, base_lr)
        for epoch in range(arguments.epochs):
            learning_rate = cosine_learning_rate(base_lr, epoch, arguments.epochs)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            model.train()
            epoch_started = time.time()
            reset_peak_memory(device)
            total, correct, count = 0.0, 0, 0
            for inputs, labels in training_batches(
                data, arguments.batch_size, generator, arguments.limit_train_batches
            ):
                optimizer.zero_grad(set_to_none=True)
                outputs = model(inputs)
                loss = F.cross_entropy(outputs, labels)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite training loss at epoch {epoch + 1}")
                loss.backward()
                optimizer.step()
                total += loss.item() * labels.shape[0]
                correct += (outputs.argmax(1) == labels).sum().item()
                count += labels.shape[0]
            test_loss, test_accuracy = evaluate(model, data, arguments.limit_test_batches)
            epoch_record = {
                "epoch": epoch + 1,
                "lr": learning_rate,
                "train_loss": total / count,
                "train_accuracy": correct / count,
                "test_loss": test_loss,
                "test_accuracy": test_accuracy,
                "parameters": count_parameters(model),
                "seconds": time.time() - epoch_started,
                "peak_memory_gib": peak_memory_gib(device),
            }
            grows = (epoch + 1) % arguments.growth_every == 0 and epoch + 1 <= arguments.last_growth_epoch
            if grows:
                statistics_batches = list(
                    itertools.islice(training_batches(data, arguments.batch_size, generator), arguments.stats_batches)
                )
                selection = torch.randperm(
                    data["train_x"].shape[0], generator=probe_generator, device=device
                )[: arguments.scoring_batches * arguments.scoring_batch_size]
                scoring_batches = [
                    (data["train_x"][chunk], data["train_y"][chunk])
                    for chunk in selection.split(arguments.scoring_batch_size)
                ]
                probe = torch.randperm(
                    data["test_x"].shape[0], generator=probe_generator, device=device
                )[: arguments.scoring_batch_size]
                reset_peak_memory(device)
                growth_record = grow_once(
                    model, arguments, statistics_batches, scoring_batches,
                    data["test_x"][probe], amplitudes,
                )
                growth_record["epoch"] = epoch + 1
                growth_record["peak_memory_gib"] = peak_memory_gib(device)
                del statistics_batches, scoring_batches
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                test_after, accuracy_after = evaluate(model, data, arguments.limit_test_batches)
                growth_record.update(
                    test_loss_before=test_loss, test_accuracy_before=test_accuracy,
                    test_loss_after=test_after, test_accuracy_after=accuracy_after,
                )
                payload["growth"].append(growth_record)
                epoch_record["parameters_after_growth"] = growth_record["parameters"]
                optimizer = make_optimizer(model, arguments, learning_rate)
                gap = growth_record["gap_train"]
                print(
                    f"epoch {epoch + 1}: grew {growth_record['layer_name']} "
                    f"+{growth_record['added_neurons']} s*={growth_record['amplitude']:.4g} "
                    f"rejected={growth_record['rejected']} "
                    f"gap_train={'-' if gap is None else f'{gap:.4g}'} "
                    f"test {test_accuracy:.4f}->{accuracy_after:.4f}",
                    flush=True,
                )
            payload["epochs"].append(epoch_record)
            payload["seconds"] = time.time() - started
            write_json(output_path, payload)
            print(
                f"epoch {epoch + 1}/{arguments.epochs} lr={learning_rate:.4g} "
                f"train={epoch_record['train_loss']:.4f} test_acc={test_accuracy:.4f} "
                f"params={epoch_record['parameters']} ({epoch_record['seconds']:.1f}s)",
                flush=True,
            )
        final_loss, final_accuracy = evaluate(model, data, None)
        payload["final_test"] = {"loss": final_loss, "accuracy": final_accuracy}
        payload["final_parameters"] = count_parameters(model)
        payload["rejected_events"] = sum(1 for event in payload["growth"] if event["rejected"])
    except Terminated as error:
        payload["status"] = "killed"
        payload["error"] = str(error)
        payload["seconds"] = time.time() - started
        write_json(output_path, payload)
        print(f"killed {name}: {error}", flush=True)
        return 143
    except Exception as error:  # record the failure, then re-raise
        payload["status"] = "failed"
        payload["error"] = f"{type(error).__name__}: {error}"
        payload["seconds"] = time.time() - started
        write_json(output_path, payload)
        raise
    payload["status"] = "done"
    payload["seconds"] = time.time() - started
    write_json(output_path, payload)
    print(f"done {name}: test accuracy {final_accuracy:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
