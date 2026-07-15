from __future__ import annotations

from typing import Any, cast

import torch
import torch.nn as nn

from src.diffusion_toybox.diffusion.config import EDMConfig
from src.diffusion_toybox.diffusion.tensors import (
    append_dims,
    as_batch_sigma,
    ensure_finite_tensor,
    ensure_image_batch,
    ensure_same_shape,
    unwrap_compiled_module,
)


class EDMPrecond(nn.Module):
    """EDM preconditioning wrapper around a denoising network."""

    def __init__(self, model: nn.Module, config: EDMConfig | None = None):
        super().__init__()
        self.model = model
        self.config = config or EDMConfig()
        self.config.validate()

    def _network_condition(self, sigma: torch.Tensor) -> torch.Tensor:
        if self.config.noise_conditioning == "sigma":
            return sigma
        return sigma.log() / 4.0

    def forward(
        self,
        x: torch.Tensor,
        sigma: torch.Tensor | float,
        token_ids: torch.Tensor | None = None,
        token_mask: torch.Tensor | None = None,
        task_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = ensure_image_batch("x", x)
        sigma = as_batch_sigma(sigma, x.shape[0], x.device, x.dtype)
        sigma_img = append_dims(sigma, x.ndim)
        sigma_data = torch.as_tensor(self.config.sigma_data, device=x.device, dtype=x.dtype)

        c_skip = sigma_data.square() / (sigma_img.square() + sigma_data.square())
        c_out = sigma_img * sigma_data / torch.sqrt(sigma_img.square() + sigma_data.square())
        c_in = torch.rsqrt(sigma_img.square() + sigma_data.square())
        c_noise = self._network_condition(sigma)

        if token_ids is None and token_mask is None and task_ids is None:
            model_out = cast(Any, self.model)(c_in * x, c_noise)
        elif token_ids is None or token_mask is None:
            raise ValueError("token_ids and token_mask must be provided together.")
        elif task_ids is None:
            model_out = cast(Any, self.model)(c_in * x, c_noise, token_ids, token_mask)
        else:
            model_out = cast(Any, self.model)(c_in * x, c_noise, token_ids, token_mask, task_ids)
        if not torch.is_tensor(model_out):
            raise TypeError("denoiser output must be a Tensor.")
        ensure_same_shape("denoiser output", model_out, x, expected_name="x")
        ensure_finite_tensor("denoiser output", model_out)
        return ensure_finite_tensor("preconditioned output", c_skip * x + c_out * model_out)


def raw_model(model: nn.Module) -> nn.Module:
    model = unwrap_compiled_module(model)
    return model.model if isinstance(model, EDMPrecond) else model


def as_edm_precond(model: nn.Module) -> EDMPrecond | None:
    model = unwrap_compiled_module(model)
    return model if isinstance(model, EDMPrecond) else None


def set_router_auxiliary_loss_enabled(model: nn.Module, enabled: bool) -> bool:
    raw = raw_model(model)
    setter = getattr(raw, "set_router_auxiliary_loss_enabled", None)
    if callable(setter):
        setter(bool(enabled))
        return True
    return False


def get_router_auxiliary_loss_enabled(model: nn.Module) -> bool | None:
    raw = raw_model(model)
    config = getattr(raw, "config", None)
    if config is not None and hasattr(config, "collect_router_auxiliary_loss"):
        return bool(config.collect_router_auxiliary_loss)
    return None
