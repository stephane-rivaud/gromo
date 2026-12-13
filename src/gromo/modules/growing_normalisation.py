"""Growing normalization layers and shared normalization configuration types."""

import os
import warnings
from typing import Callable, Literal, TypeAlias, TypedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gromo.utils.utils import check_prune_indices


# ---------------------------------------------------------------------------
# Growth through a GrowingBatchNorm (prototype switch)
# ---------------------------------------------------------------------------

BN_GROWTH_ENVIRONMENT_VARIABLE = "GROMO_BN_GROWTH"
#: Environment variable selecting how new channels go through a GrowingBatchNorm.
BN_GROWTH_VARIANTS = ("baseline", "V1", "V2", "V3")
#: ``baseline``: the extension passes around the norm unnormalised (scoring) and
#: the new rows install at amplitude s with weight 1, bias 0, running mean 0,
#: running variance 1. ``V1`` (honest scoring, E): the extension is normalised as
#: the grown norm will normalise it. ``V2`` (identity init, D'): the new rows
#: install at unit scale and the new channels' gain, bias and running statistics
#: reproduce s times the unit-scale pre-activation. ``V3``: E and D'.
BN_GROWTH_DEFAULT = "V3"


def bn_growth_variant() -> str:
    """Variant of the growth through a GrowingBatchNorm, read at call time.

    Returns
    -------
    str
        one of ``BN_GROWTH_VARIANTS``, from the environment variable
        ``GROMO_BN_GROWTH`` (default ``V3``)

    Raises
    ------
    ValueError
        if the environment variable holds an unknown variant
    """
    variant = os.environ.get(BN_GROWTH_ENVIRONMENT_VARIABLE, BN_GROWTH_DEFAULT)
    if variant not in BN_GROWTH_VARIANTS:
        raise ValueError(
            f"{BN_GROWTH_ENVIRONMENT_VARIABLE}={variant!r} is not one of "
            f"{BN_GROWTH_VARIANTS}."
        )
    return variant


def bn_growth_honest_scoring() -> bool:
    """Whether extended_forward normalises the extension (variants V1 and V3)."""
    return bn_growth_variant() in ("V1", "V3")


def bn_growth_identity_init() -> bool:
    """Whether new channels install at unit scale behind an amplitude gain (V2, V3)."""
    return bn_growth_variant() in ("V2", "V3")


# ---------------------------------------------------------------------------
# Shared normalization configuration types
# ---------------------------------------------------------------------------

NormalizationType: TypeAlias = Literal["batch", "group", "layer"]
#: Normalization types supported across growing containers.


class NormKwargs(TypedDict, total=False):
    """Optional normalization keyword arguments (superset of all norm types).

    Each normalization type uses only the relevant keys:

    - ``"batch"``: ``eps``, ``momentum``, ``affine``, ``track_running_stats``
    - ``"group"``: ``num_groups``, ``eps``, ``affine``
    - ``"layer"``: ``eps``, ``elementwise_affine``, ``bias``
    """

    # BatchNorm keys
    eps: float
    momentum: float
    affine: bool
    track_running_stats: bool
    # GroupNorm key
    num_groups: int
    # LayerNorm keys
    elementwise_affine: bool
    bias: bool


class CompleteNormKwargs(TypedDict):
    """Complete normalization configuration (all keys required)."""

    eps: float
    momentum: float
    affine: bool
    track_running_stats: bool
    num_groups: int
    elementwise_affine: bool
    bias: bool


base_norm_kwargs: CompleteNormKwargs = {
    "eps": 1e-5,
    "momentum": 0.1,
    "affine": True,
    "track_running_stats": True,
    "num_groups": 1,
    "elementwise_affine": True,
    "bias": True,
}
#: Default normalization kwargs used when no overrides are provided.


class GrowingBatchNorm(nn.modules.batchnorm._BatchNorm):
    """
    Base class for growing batch normalization layers.

    This class provides the common functionality for growing batch normalization
    layers by adding new parameters with default or custom values.

    Parameters
    ----------
    num_features : int
        Number of features (channels) in the input
    eps : float
        A value added to the denominator for numerical stability, by default=1e-5
    momentum : float
        The value used for the running_mean and running_var computation, by default=0.1
    affine : bool
        Whether to learn affine parameters (weight and bias), by default=True
    track_running_stats : bool
        Whether to track running statistics, by default=True
    device : torch.device | str | None
        Device to place the layer on, by default None
    dtype : torch.dtype | None
        Data type for the parameters, by default None
    name : str
        Name of the layer for debugging, by default="growing_batch_norm"
    """

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        name: str = "growing_batch_norm",
    ):
        super(GrowingBatchNorm, self).__init__(
            num_features=num_features,
            eps=eps,
            momentum=momentum,
            affine=affine,
            track_running_stats=track_running_stats,
            device=device,
            dtype=dtype,
        )
        self.name = name

    def _extend_parameter(
        self,
        param_name: str,
        additional_features: int,
        new_values: torch.Tensor | None,
        default_value_fn: Callable,
        device: torch.device,
        as_parameter: bool = True,
    ) -> None:
        """
        Helper method to extend a parameter or buffer.

        Parameters
        ----------
        param_name : str
            Name of the parameter/buffer to extend
        additional_features : int
            Number of additional features to add
        new_values : torch.Tensor | None
            Custom values for the new features. If None, uses default_value_fn.
        default_value_fn : Callable
            Function to generate default values:
            fn(additional_features, device, dtype) -> torch.Tensor
        device : torch.device
            Device to place new parameters on
        as_parameter : bool
            Whether to treat as nn.Parameter (True) or buffer (False), by default=True

        Raises
        ------
        ValueError
            if the parameter does not have additional_features as a number of elements
        """
        current_param = getattr(self, param_name, None)
        if current_param is None:
            return

        if new_values is None:
            new_values = default_value_fn(
                additional_features, device=device, dtype=current_param.dtype
            )
        else:
            if new_values.shape[0] != additional_features:
                raise ValueError(
                    f"new_{param_name} must have {additional_features} elements, "
                    f"got {new_values.shape[0]}"
                )
            # Ensure new_values is on the correct device
            if new_values.device != device:
                new_values = new_values.to(device)
            if new_values.dtype != current_param.dtype:
                new_values = new_values.to(dtype=current_param.dtype)

        # Concatenate old and new values
        assert new_values is not None  # Type hint for mypy
        with torch.no_grad():
            extended_param = torch.cat([current_param.detach(), new_values])

        if as_parameter:
            setattr(self, param_name, nn.Parameter(extended_param))
        else:
            self.register_buffer(param_name, extended_param)

    def grow(
        self,
        additional_features: int,
        new_weights: torch.Tensor | None = None,
        new_biases: torch.Tensor | None = None,
        new_running_mean: torch.Tensor | None = None,
        new_running_var: torch.Tensor | None = None,
    ) -> None:
        """
        Grow the batch normalization layer by adding more features.

        Parameters
        ----------
        additional_features : int
            Number of additional features to add
        new_weights : torch.Tensor | None
            Custom weights for the new features. If None, defaults to ones.
        new_biases : torch.Tensor | None
            Custom biases for the new features. If None, defaults to zeros.
        new_running_mean : torch.Tensor | None
            Custom running mean for new features. If None, defaults to zeros.
        new_running_var : torch.Tensor | None
            Custom running variance for new features. If None, defaults to ones.

        Raises
        ------
        ValueError
            if the additional_features argument is not positive
        """
        if additional_features <= 0:
            raise ValueError(
                f"additional_features must be positive, got {additional_features}"
            )

        # Validate custom tensor shapes before any mutation
        for tensor, name in (
            (new_weights, "weight"),
            (new_biases, "bias"),
            (new_running_mean, "running_mean"),
            (new_running_var, "running_var"),
        ):
            if tensor is not None and tensor.shape[0] != additional_features:
                raise ValueError(
                    f"new_{name} must have {additional_features} elements, "
                    f"got {tensor.shape[0]}"
                )

        # Apply mutations
        self.num_features += additional_features

        # Extend affine parameters if enabled
        if getattr(self, "affine", False):
            device = self.weight.device
            self._extend_parameter(
                "weight",
                additional_features,
                new_weights,
                torch.ones,
                device,
                as_parameter=True,
            )
            self._extend_parameter(
                "bias",
                additional_features,
                new_biases,
                torch.zeros,
                device,
                as_parameter=True,
            )

        # Extend running statistics if enabled
        if getattr(self, "track_running_stats", False):
            assert isinstance(self.running_mean, torch.Tensor), (
                "running_mean is not initialized while track_running_stats is True"
            )
            device = self.running_mean.device
            self._extend_parameter(
                "running_mean",
                additional_features,
                new_running_mean,
                torch.zeros,
                device,
                as_parameter=False,
            )
            self._extend_parameter(
                "running_var",
                additional_features,
                new_running_var,
                torch.ones,
                device,
                as_parameter=False,
            )

        # Note: num_batches_tracked is just a counter, so no need to extend

    def identity_init_parameters(
        self,
        scale: float | torch.Tensor,
        reference_mean: torch.Tensor,
        reference_var: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Parameters of new channels that reproduce ``scale * z`` at install.

        With ``z`` the unit-scale new pre-activation of mean ``reference_mean``
        and variance ``reference_var`` (per channel), the new channels get
        gain ``scale * sqrt(reference_var + eps)``, bias ``scale * reference_mean``,
        running mean ``reference_mean`` and running variance ``reference_var``.
        In eval mode with running statistics the norm then maps ``z`` to
        ``scale * z`` exactly (for any reference); with batch statistics it does
        so when the batch moments equal the reference moments.

        Parameters
        ----------
        scale : float | torch.Tensor
            amplitude s of the new channels (scalar or tensor of shape (1,))
        reference_mean : torch.Tensor
            per-channel mean of the unit-scale new pre-activation, shape (k,)
        reference_var : torch.Tensor
            per-channel variance of the unit-scale new pre-activation, shape (k,)

        Returns
        -------
        dict[str, torch.Tensor]
            keyword arguments of `grow`: ``new_weights``, ``new_biases``,
            ``new_running_mean``, ``new_running_var``
        """
        dtype = (
            self.weight.dtype
            if self.weight is not None
            else (
                self.running_mean.dtype
                if self.running_mean is not None
                else torch.get_default_dtype()
            )
        )
        reference_mean = reference_mean.to(dtype)
        reference_var = reference_var.to(dtype)
        return {
            "new_weights": scale * torch.sqrt(reference_var + self.eps),
            "new_biases": scale * reference_mean,
            "new_running_mean": reference_mean.clone(),
            "new_running_var": reference_var.clone(),
        }

    def identity_init_applies(
        self,
        extension_moments: dict[str, torch.Tensor] | None,
        additional_features: int,
        warn: bool = True,
    ) -> bool:
        """Whether new channels can carry their amplitude in the norm (D').

        It needs the identity-init variants (``V2``, ``V3``), affine parameters
        (the gain carries the amplitude) and reference moments of the right size.
        Otherwise the caller falls back to the amplitude on the new rows (rows at
        s, weight 1, bias 0, running mean 0, running variance 1).

        Parameters
        ----------
        extension_moments : dict[str, torch.Tensor] | None
            ``{"mean", "var", "source"}`` of the unit-scale new pre-activation, as
            stored by the previous module, or None
        additional_features : int
            number of new channels
        warn : bool
            warn when an identity-init variant cannot be applied

        Returns
        -------
        bool
            True when the identity init is used
        """
        if not bn_growth_identity_init():
            return False
        reason = None
        if not self.affine:
            reason = (
                "the norm has no affine parameters (affine=False), so its gain "
                "cannot carry the amplitude"
            )
        elif extension_moments is None:
            reason = "no reference moments of the new pre-activation are available"
        elif extension_moments["mean"].shape[0] != additional_features:
            reason = (
                f"the reference moments have {extension_moments['mean'].shape[0]} "
                f"channels, not {additional_features}"
            )
        if reason is None:
            return True
        if warn:
            warnings.warn(
                f"{BN_GROWTH_ENVIRONMENT_VARIABLE}={bn_growth_variant()}: {reason} "
                f"({self.name}); the new channels keep their amplitude on the new "
                f"rows and the default init (weight 1, bias 0, running mean 0, "
                f"running variance 1).",
                UserWarning,
            )
        return False

    def _normalise_without_update(
        self,
        values: torch.Tensor,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        running_mean: torch.Tensor | None,
        running_var: torch.Tensor | None,
    ) -> torch.Tensor:
        """Normalise as this norm does in its current mode, without updating statistics.

        Batch statistics in train mode or without running statistics; the given
        running statistics in eval mode otherwise. No buffer is modified.

        Returns
        -------
        torch.Tensor
            normalised ``values``
        """
        use_batch_statistics = self.training or not self.track_running_stats
        return F.batch_norm(
            values,
            None if use_batch_statistics else running_mean,
            None if use_batch_statistics else running_var,
            weight,
            bias,
            use_batch_statistics,
            0.0,
            self.eps,
        )

    def extended_forward(
        self,
        x: torch.Tensor | None,
        x_ext: torch.Tensor | None,
        extension_scale: torch.Tensor | float | None = None,
        extension_moments: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Apply batch normalisation to the main tensor and route the extension.

        The extension (``M`` new channels) is handled according to
        ``GROMO_BN_GROWTH`` (see ``BN_GROWTH_VARIANTS``):

        * ``baseline`` and ``V2``: the extension passes around the norm
          unnormalised (``scale * x_ext``). With ``V2`` the new channels install
          with an identity init (see `identity_init_parameters`), so this is exact
          in eval mode with running statistics.
        * ``V1``: the extension (already at amplitude s) is normalised as the new
          channels of the grown norm will be (weight 1, bias 0, running mean 0,
          running variance 1).
        * ``V3``: the unit-scale extension is normalised with the identity-init
          parameters of the new channels (gain ``s sqrt(var + eps)``, bias
          ``s mean``, running statistics ``mean`` and ``var``).

        Batch statistics are used in train mode or without running statistics,
        running statistics otherwise. With ``V1`` and ``V3`` no running statistic
        is updated, of the main channels either.

        Parameters
        ----------
        x: torch.Tensor | None
            Main pre-activation tensor (N channels / features), or ``None``
            when the main path is irrelevant.
        x_ext: torch.Tensor | None
            Extension pre-activation tensor (M channels / features), or ``None``
            when there is no extension.
        extension_scale: torch.Tensor | float | None
            None when ``x_ext`` is already at amplitude s; otherwise ``x_ext`` is
            the unit-scale extension and this is its amplitude s.
        extension_moments: dict[str, torch.Tensor] | None
            reference moments ``{"mean", "var", "source"}`` of the unit-scale
            extension, used by the identity init (``V2``, ``V3``)

        Returns
        -------
        tuple[torch.Tensor | None, torch.Tensor | None]
            normalised main tensor and processed extension tensor.  ``None``
            inputs propagate as ``None`` outputs.
        """
        honest_scoring = bn_growth_honest_scoring()
        if x is None:
            main = None
        elif honest_scoring:
            main = self._normalise_without_update(
                x, self.weight, self.bias, self.running_mean, self.running_var
            )
        else:
            main = self(x)
        if x_ext is None:
            return main, None

        additional_features = x_ext.shape[1]
        if extension_scale is not None:
            if self.identity_init_applies(extension_moments, additional_features):
                assert extension_moments is not None
                if not honest_scoring:  # V2: pass-through, exact in eval mode
                    return main, extension_scale * x_ext
                parameters = self.identity_init_parameters(
                    extension_scale, extension_moments["mean"], extension_moments["var"]
                )
                return main, self._normalise_without_update(
                    x_ext,
                    parameters["new_weights"],
                    parameters["new_biases"],
                    parameters["new_running_mean"],
                    parameters["new_running_var"],
                )
            x_ext = extension_scale * x_ext

        if not honest_scoring:  # baseline: pass-through
            return main, x_ext
        # V1 (or V3 without identity init): the default init of `grow`
        ones = torch.ones(additional_features, device=x_ext.device, dtype=x_ext.dtype)
        zeros = torch.zeros(additional_features, device=x_ext.device, dtype=x_ext.dtype)
        return main, self._normalise_without_update(
            x_ext,
            ones if self.affine else None,
            zeros if self.affine else None,
            zeros,
            ones,
        )

    def get_growth_info(self) -> dict:
        """
        Get information about the growth of this layer.

        Returns
        -------
        dict
            Dictionary containing growth information
        """
        return {
            "num_features": self.num_features,
            "name": self.name,
        }

    def extra_repr(self) -> str:
        """
        Extra representation string for the layer.
        """
        return f"{super().extra_repr()}, name={self.name}"

    @torch.no_grad()
    def prune(self, indices_to_remove: np.ndarray | list[int]) -> None:
        """
        Prune the batch normalization layer by removing specified features.

        Parameters
        ----------
        indices_to_remove : np.ndarray | list[int]
            Feature indices to remove.
            Validated by ``check_prune_indices``, which raises TypeError,
            IndexError or ValueError.
        """
        indices = check_prune_indices(indices_to_remove, self.num_features)
        if indices.size == 0:
            return

        keep_mask = torch.ones(
            self.num_features,
            dtype=torch.bool,
            device=self.weight.device if self.affine else "cpu",
        )
        keep_mask[indices] = False

        self.num_features = int(keep_mask.sum().item())

        if getattr(self, "affine", False):
            weight_requires_grad = self.weight.requires_grad
            bias_requires_grad = (
                self.bias.requires_grad if self.bias is not None else False
            )

            self.weight = nn.Parameter(
                self.weight[keep_mask].clone(), requires_grad=weight_requires_grad
            )
            if self.bias is not None:
                self.bias = nn.Parameter(
                    self.bias[keep_mask].clone(), requires_grad=bias_requires_grad
                )

        if getattr(self, "track_running_stats", False):
            if self.running_mean is not None:
                self.running_mean = self.running_mean[keep_mask].clone()
            if self.running_var is not None:
                self.running_var = self.running_var[keep_mask].clone()


class GrowingBatchNorm2d(GrowingBatchNorm, nn.BatchNorm2d):
    """
    A batch normalization layer that can grow in the number of features.

    This class extends torch.nn.BatchNorm2d to allow dynamic growth of the
    number of features by adding new parameters with default or custom values.
    """


class GrowingBatchNorm1d(GrowingBatchNorm, nn.BatchNorm1d):
    """
    A 1D batch normalization layer that can grow in the number of features.

    Similar to GrowingBatchNorm2d but for 1D inputs.
    """


class GrowingLayerNorm(nn.LayerNorm):
    """Growing LayerNorm module.

    This class provides the common functionality for growing LayerNorm
    modules by growing its normalized dimensions.
    LayerNorm has no running stats.

    Parameters
    ----------
    normalized_shape : int | list[int] | torch.Size
        input shape from an expected input of size
    eps : float
        a value added to the denominator for numerical stability, by default 1e-5
    elementwise_affine : bool
        a boolean value that when set to True, this module has learnable per-element affine parameters initialized to ones (for weights) and zeros (for biases), by default True
    bias : bool
        if set to False, the layer will not learn an additive bias (only relevant if elementwise_affine is True), by default True
    device : torch.device | str | None
        expected device, by default None
    dtype : torch.dtype | None
        data type for parameters, by default None
    name : str
        name of the layer, by default "growing_layer_norm"
    """

    def __init__(
        self,
        normalized_shape: int | list[int] | torch.Size,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        bias: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        name: str = "growing_layer_norm",
    ):
        super().__init__(
            normalized_shape=normalized_shape,
            eps=eps,
            elementwise_affine=elementwise_affine,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self.name = name

    def _extend_parameter(
        self,
        param_name: str,
        additional_first_dim: int,
        new_values: torch.Tensor | None,
        default_value_fn: Callable,
        device: torch.device,
        as_parameter: bool = True,
    ) -> None:
        current_param = getattr(self, param_name, None)
        if current_param is None:
            return

        required_shape = (
            additional_first_dim,
            *tuple(current_param.shape[1:]),
        )

        if new_values is None:
            new_values = default_value_fn(
                required_shape, device=device, dtype=current_param.dtype
            )
        else:
            if tuple(new_values.shape) != required_shape:
                raise ValueError(
                    f"new_{param_name} must have shape {required_shape}, got {tuple(new_values.shape)}"
                )
            if new_values.device != device:
                new_values = new_values.to(device)
            if new_values.dtype != current_param.dtype:
                new_values = new_values.to(dtype=current_param.dtype)

        assert new_values is not None
        with torch.no_grad():
            extended_param = torch.cat([current_param.detach(), new_values], dim=0)

        if as_parameter:
            setattr(self, param_name, nn.Parameter(extended_param))
        else:
            self.register_buffer(param_name, extended_param)

    def grow(
        self,
        additional_first_dim: int,
        new_weights: torch.Tensor | None = None,
        new_biases: torch.Tensor | None = None,
    ) -> None:
        """Grow the LayerNorm by increasing the first (channel) dimension

        Parameters
        ----------
        additional_first_dim : int
            number of additional channels to add to the first dimension
        new_weights : torch.Tensor | None
            custom weights for the new channels, if None defaults to ones, by default None
        new_biases : torch.Tensor | None
            custom bias for the new channels, if None defaults to zeros, by default None

        Raises
        ------
        ValueError
            if the `additional_first_dim` is not positive
        """
        if additional_first_dim <= 0:
            raise ValueError(
                f"additional_first_dim must be positive, got {additional_first_dim}"
            )

        # Compute new normalized_shape without mutating yet
        old = tuple(int(v) for v in self.normalized_shape)
        new_normalized_shape = (old[0] + additional_first_dim, *old[1:])

        # Validate custom tensor shapes before any mutation
        if getattr(self, "elementwise_affine", False):
            weight_required_shape = (
                additional_first_dim,
                *tuple(self.weight.shape[1:]),
            )
            if (
                new_weights is not None
                and tuple(new_weights.shape) != weight_required_shape
            ):
                raise ValueError(
                    f"new_weight must have shape {weight_required_shape}, "
                    f"got {tuple(new_weights.shape)}"
                )

            if getattr(self, "bias", None) is not None and new_biases is not None:
                bias_required_shape = (
                    additional_first_dim,
                    *tuple(self.bias.shape[1:]),
                )
                if tuple(new_biases.shape) != bias_required_shape:
                    raise ValueError(
                        f"new_bias must have shape {bias_required_shape}, "
                        f"got {tuple(new_biases.shape)}"
                    )

        # Apply mutations
        self.normalized_shape = new_normalized_shape

        # Extend affine parameters if enabled
        if getattr(self, "elementwise_affine", False):
            assert isinstance(self.weight, torch.Tensor)
            device = self.weight.device

            self._extend_parameter(
                "weight",
                additional_first_dim,
                new_weights,
                torch.ones,
                device,
                as_parameter=True,
            )
            if getattr(self, "bias", None) is not None:
                self._extend_parameter(
                    "bias",
                    additional_first_dim,
                    new_biases,
                    torch.zeros,
                    device,
                    as_parameter=True,
                )

    def extended_forward(
        self, x: torch.Tensor | None, x_ext: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Apply layer normalisation to the main tensor; pass the extension through unchanged.

        Layer normalisation is tied to ``normalized_shape`` and cannot process
        the extension tensor, which has a different last dimension.  The correct
        behaviour for the extension part is the identity.

        Parameters
        ----------
        x: torch.Tensor | None
            Main pre-activation tensor (normalised shape N), or ``None``
            when the main path is irrelevant.
        x_ext: torch.Tensor | None
            Extension pre-activation tensor (M features in the last dimension),
            or ``None`` when there is no extension.

        Returns
        -------
        tuple[torch.Tensor | None, torch.Tensor | None]
            ``(self(x), x_ext)`` — layer-normalised main tensor and unmodified
            extension tensor.  ``None`` inputs propagate as ``None`` outputs.
        """
        return self(x) if x is not None else None, x_ext

    def get_growth_info(self) -> dict:
        """
        Get information about the growth of this layer.

        Returns
        -------
        dict
            Dictionary containing growth information
        """
        return {
            "normalized_shape": tuple(self.normalized_shape),
            "name": self.name,
        }

    def extra_repr(self) -> str:
        """
        Extra representation string for the layer.
        """
        return f"{super().extra_repr()}, name={self.name}"

    @torch.no_grad()
    def prune(self, indices_to_remove: np.ndarray | list[int]) -> None:
        """
        Prune the LayerNorm layer by removing specified features along the first dimension.

        Parameters
        ----------
        indices_to_remove : np.ndarray | list[int]
            Feature indices to remove.
            Validated by ``check_prune_indices``, which raises TypeError,
            IndexError or ValueError.
        """
        old_shape = tuple(int(v) for v in self.normalized_shape)
        first_dim = old_shape[0]
        indices = check_prune_indices(indices_to_remove, first_dim)
        if indices.size == 0:
            return

        keep_mask = torch.ones(
            first_dim,
            dtype=torch.bool,
            device=self.weight.device if self.elementwise_affine else "cpu",
        )
        keep_mask[indices] = False

        new_normalized_shape = (int(keep_mask.sum().item()), *old_shape[1:])
        self.normalized_shape = new_normalized_shape

        if getattr(self, "elementwise_affine", False):
            weight_requires_grad = self.weight.requires_grad
            bias_requires_grad = (
                self.bias.requires_grad if self.bias is not None else False
            )

            self.weight = nn.Parameter(
                self.weight[keep_mask].clone(), requires_grad=weight_requires_grad
            )
            if self.bias is not None:
                self.bias = nn.Parameter(
                    self.bias[keep_mask].clone(), requires_grad=bias_requires_grad
                )


class GrowingGroupNorm(nn.GroupNorm):
    """Growing GroupNorm module.

    This class provides the common functionality for growing GroupNorm
    modules by growing the number of channels.
    GroupNorm has no running stats.

    Parameters
    ----------
    num_groups : int
        number of groups to separate the channels into
    num_channels : int
        number of channels expected in input
    eps : float
        a value added to the denominator for numerical stability, by default 1e-5
    affine : bool
        a boolean value that when set to True, this module has learnable per-channel affine parameters initialized to ones (for weights) and zeros (for biases), by default True
    device : torch.device | str | None
        expected device, by default None
    dtype : torch.dtype | None
        data type for parameters, by default None
    name : str
        name of the layer, by default "growing_group_norm"
    """

    def __init__(
        self,
        num_groups: int,
        num_channels: int,
        eps: float = 1e-5,
        affine: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        name: str = "growing_group_norm",
    ):
        super().__init__(
            num_groups=num_groups,
            num_channels=num_channels,
            eps=eps,
            affine=affine,
            device=device,
            dtype=dtype,
        )
        self.name = name

    def _extend_parameter(
        self,
        param_name: str,
        additional_channels: int,
        new_values: torch.Tensor | None,
        default_value_fn: Callable,
        device: torch.device,
        as_parameter: bool = True,
    ) -> None:
        current_param = getattr(self, param_name, None)
        if current_param is None:
            return

        if new_values is None:
            new_values = default_value_fn(
                additional_channels, device=device, dtype=current_param.dtype
            )
        else:
            if new_values.ndim != 1 or new_values.shape[0] != additional_channels:
                raise ValueError(
                    f"new_{param_name} must have shape ({additional_channels},), got {tuple(new_values.shape)}"
                )
            if new_values.device != device:
                new_values = new_values.to(device)
            if new_values.dtype != current_param.dtype:
                new_values = new_values.to(dtype=current_param.dtype)

        assert new_values is not None
        with torch.no_grad():
            extended_param = torch.cat([current_param.detach(), new_values], dim=0)

        if as_parameter:
            setattr(self, param_name, nn.Parameter(extended_param))
        else:
            self.register_buffer(param_name, extended_param)

    def grow(
        self,
        additional_channels: int,
        new_weights: torch.Tensor | None = None,
        new_biases: torch.Tensor | None = None,
        new_num_groups: int | None = None,
    ) -> None:
        """Grow the GroupNorm by adding more channels

        Parameters
        ----------
        additional_channels : int
            number of additional channels
        new_weights : torch.Tensor | None
            custom weights for the new channels, if None defaults to ones, by default None
        new_biases : torch.Tensor | None
            custom bias for the new channels, if None defaults to zeros, by default None
        new_num_groups : int | None
            updated number of groups, if None they are not updated, by default None

        Raises
        ------
        ValueError
            if `additional_channels` is not positive or the new total number of channels
            is not divisible by the number of groups
        """
        if additional_channels <= 0:
            raise ValueError(
                f"additional_channels must be positive, got {additional_channels}"
            )

        # Compute updated values without mutating yet
        updated_num_groups = (
            int(new_num_groups) if new_num_groups is not None else self.num_groups
        )
        updated_num_channels = self.num_channels + int(additional_channels)

        if updated_num_channels % updated_num_groups != 0:
            raise ValueError(
                f"After growth: num_channels ({updated_num_channels}) must be divisible by "
                f"num_groups ({updated_num_groups})."
            )

        # Apply mutations
        self.num_groups = updated_num_groups
        self.num_channels = updated_num_channels

        if getattr(self, "affine", False):
            assert isinstance(self.weight, torch.Tensor)
            device = self.weight.device

            self._extend_parameter(
                "weight",
                additional_channels,
                new_weights,
                torch.ones,
                device,
                as_parameter=True,
            )
            self._extend_parameter(
                "bias",
                additional_channels,
                new_biases,
                torch.zeros,
                device,
                as_parameter=True,
            )

    def extended_forward(
        self, x: torch.Tensor | None, x_ext: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Apply group normalisation to the main tensor; pass the extension through unchanged.

        Group normalisation is tied to ``num_channels`` and cannot process the
        extension tensor, which has a different number of channels.  The correct
        behaviour for the extension part is the identity.

        Parameters
        ----------
        x: torch.Tensor | None
            Main pre-activation tensor (num_channels channels), or ``None``
            when the main path is irrelevant.
        x_ext: torch.Tensor | None
            Extension pre-activation tensor (M channels), or ``None`` when
            there is no extension.

        Returns
        -------
        tuple[torch.Tensor | None, torch.Tensor | None]
            ``(self(x), x_ext)`` — group-normalised main tensor and unmodified
            extension tensor.  ``None`` inputs propagate as ``None`` outputs.
        """
        return self(x) if x is not None else None, x_ext

    def get_growth_info(self) -> dict:
        """
        Get information about the growth of this layer.

        Returns
        -------
        dict
            Dictionary containing growth information
        """
        return {
            "num_channels": self.num_channels,
            "num_groups": self.num_groups,
            "name": self.name,
        }

    def extra_repr(self) -> str:
        """
        Extra representation string for the layer.
        """
        return f"{super().extra_repr()}, name={self.name}"

    @torch.no_grad()
    def prune(self, indices_to_remove: np.ndarray | list[int]) -> None:
        """
        Prune the GroupNorm layer by removing specified channels.

        Parameters
        ----------
        indices_to_remove : np.ndarray | list[int]
            1D array of channel indices to remove.
            Validated by ``check_prune_indices``, which raises TypeError,
            IndexError or ValueError.

        Raises
        ------
        ValueError
            If the groups do not all lose the same number of channels.
        """
        indices = check_prune_indices(indices_to_remove, self.num_channels)
        if indices.size == 0:
            return
        # Removing as many channels from every group keeps the others in their group
        # (their statistics still change, as the group loses members).
        group_size = self.num_channels // self.num_groups
        removed = np.bincount(indices // group_size, minlength=self.num_groups)
        if np.any(removed != removed[0]):
            raise ValueError(
                f"The same number of channels must be removed from each group, "
                f"got {removed.tolist()} for {self.num_groups} groups."
            )

        keep_mask = torch.ones(
            self.num_channels,
            dtype=torch.bool,
            device=self.weight.device if self.affine else "cpu",
        )
        keep_mask[indices] = False

        self.num_channels = int(keep_mask.sum().item())

        if getattr(self, "affine", False):
            weight_requires_grad = self.weight.requires_grad
            bias_requires_grad = (
                self.bias.requires_grad if self.bias is not None else False
            )

            self.weight = nn.Parameter(
                self.weight[keep_mask].clone(), requires_grad=weight_requires_grad
            )
            if self.bias is not None:
                self.bias = nn.Parameter(
                    self.bias[keep_mask].clone(), requires_grad=bias_requires_grad
                )
