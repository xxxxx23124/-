from __future__ import annotations

import torch
import torch.nn as nn

from src.diffusion_toybox.diffusion.config import EDMConfig
from src.diffusion_toybox.diffusion.tensors import append_dims, as_batch_sigma, unwrap_compiled_module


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

    def forward(self, x: torch.Tensor, sigma: torch.Tensor | float) -> torch.Tensor:
        sigma = as_batch_sigma(sigma, x.shape[0], x.device, x.dtype)
        sigma_img = append_dims(sigma, x.ndim)
        sigma_data = torch.as_tensor(self.config.sigma_data, device=x.device, dtype=x.dtype)

        c_skip = sigma_data.square() / (sigma_img.square() + sigma_data.square())
        c_out = sigma_img * sigma_data / torch.sqrt(sigma_img.square() + sigma_data.square())
        c_in = torch.rsqrt(sigma_img.square() + sigma_data.square())
        c_noise = self._network_condition(sigma)

        model_out = self.model(c_in * x, c_noise)
        return c_skip * x + c_out * model_out


def raw_model(model: nn.Module) -> nn.Module:
    model = unwrap_compiled_module(model)
    return model.model if isinstance(model, EDMPrecond) else model


def as_edm_precond(model: nn.Module) -> EDMPrecond | None:
    model = unwrap_compiled_module(model)
    return model if isinstance(model, EDMPrecond) else None


def set_router_auxiliary_loss_enabled(model: nn.Module, enabled: bool) -> bool:
    raw = raw_model(model)
    if hasattr(raw, "set_router_auxiliary_loss_enabled"):
        raw.set_router_auxiliary_loss_enabled(bool(enabled))
        return True
    return False


def get_router_auxiliary_loss_enabled(model: nn.Module) -> bool | None:
    raw = raw_model(model)
    config = getattr(raw, "config", None)
    if config is not None and hasattr(config, "collect_router_auxiliary_loss"):
        return bool(config.collect_router_auxiliary_loss)
    return None
