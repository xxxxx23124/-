from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import cast

import torch
import torch.nn as nn

_torch_dynamo_is_compiling: Callable[[], bool] | None
try:
    from torch._dynamo import is_compiling as _torch_dynamo_is_compiling
except Exception:
    _torch_dynamo_is_compiling = None


def append_dims(x: torch.Tensor, target_ndim: int) -> torch.Tensor:
    while x.ndim < target_ndim:
        x = x.unsqueeze(-1)
    return x


def randn(
    shape: tuple[int, ...] | torch.Size,
    *,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    return torch.randn(shape, device=device, dtype=dtype, generator=generator)


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_dynamo_compiling() -> bool:
    if _torch_dynamo_is_compiling is None:
        return False
    try:
        return bool(_torch_dynamo_is_compiling())
    except Exception:
        return False


def ensure_sample_shape(
    shape: Sequence[int] | torch.Size,
    *,
    channels: int | None = 3,
    name: str = "shape",
) -> tuple[int, int, int, int]:
    shape_tuple = tuple(shape)
    if len(shape_tuple) != 4:
        raise ValueError(f"{name} must be a 4D NCHW shape, got {shape_tuple}.")
    if not all(_is_positive_int(dim) for dim in shape_tuple):
        raise ValueError(f"{name} dimensions must be positive integers, got {shape_tuple}.")
    if channels is not None and shape_tuple[1] != channels:
        raise ValueError(f"{name} must have {channels} channels, got {shape_tuple[1]}.")
    return cast(tuple[int, int, int, int], shape_tuple)


def ensure_finite_tensor(name: str, tensor: torch.Tensor) -> torch.Tensor:
    if _is_dynamo_compiling():
        return tensor
    if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"{name} must contain only finite values.")
    return tensor


def ensure_finite_scalar(name: str, tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim != 0:
        raise ValueError(f"{name} must be a scalar tensor, got shape {tuple(tensor.shape)}.")
    return ensure_finite_tensor(name, tensor)


def ensure_image_batch(
    name: str,
    tensor: torch.Tensor,
    *,
    channels: int | None = 3,
) -> torch.Tensor:
    if tensor.ndim != 4:
        raise ValueError(f"{name} must be an NCHW tensor, got shape {tuple(tensor.shape)}.")
    ensure_sample_shape(tensor.shape, channels=channels, name=f"{name} shape")
    return ensure_finite_tensor(name, tensor)


def ensure_same_shape(
    name: str,
    tensor: torch.Tensor,
    expected: torch.Tensor | Sequence[int] | torch.Size,
    *,
    expected_name: str = "expected",
) -> torch.Tensor:
    expected_shape = tuple(expected.shape) if torch.is_tensor(expected) else tuple(expected)
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(
            f"{name} shape must match {expected_name} shape {expected_shape}, "
            f"got {tuple(tensor.shape)}."
        )
    return tensor


def ensure_positive_sigma(name: str, sigma: torch.Tensor) -> torch.Tensor:
    ensure_finite_tensor(name, sigma)
    if _is_dynamo_compiling():
        return sigma
    if not bool((sigma > 0).all().item()):
        raise ValueError(f"{name} values must be positive.")
    return sigma


def as_batch_sigma(
    sigma: torch.Tensor | float,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    sigma = torch.as_tensor(sigma, device=device, dtype=dtype)
    if sigma.ndim == 0:
        sigma = sigma.expand(batch_size)
    sigma = sigma.reshape(-1)
    if sigma.numel() == 1:
        sigma = sigma.expand(batch_size)
    if sigma.shape[0] != batch_size:
        raise ValueError(f"sigma must have one value or {batch_size} values, got {sigma.shape[0]}.")
    return ensure_positive_sigma("sigma", sigma)


def unwrap_compiled_module(model: nn.Module) -> nn.Module:
    while hasattr(model, "_orig_mod"):
        original = cast(nn.Module, model._orig_mod)
        if original is model:
            break
        model = original
    return model
