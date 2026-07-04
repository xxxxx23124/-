from __future__ import annotations

import torch
import torch.nn as nn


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
    return sigma


def unwrap_compiled_module(model: nn.Module) -> nn.Module:
    while hasattr(model, "_orig_mod"):
        original = getattr(model, "_orig_mod")
        if original is model:
            break
        model = original
    return model
