from __future__ import annotations

import torch
import torch.nn as nn

from src.diffusion_toybox.diffusion.config import EDMConfig
from src.diffusion_toybox.diffusion.preconditioning import as_edm_precond, raw_model
from src.diffusion_toybox.diffusion.tensors import append_dims, as_batch_sigma, randn


def use_ortho_auxiliary_loss(config: EDMConfig) -> bool:
    legacy_enabled = getattr(config, "use_auxiliary_loss", None)
    if legacy_enabled is not None:
        return bool(legacy_enabled)
    return bool(config.use_ortho_auxiliary_loss)


def sample_training_sigmas(
    batch_size: int,
    config: EDMConfig,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    rnd = randn((batch_size,), device=device, dtype=dtype, generator=generator)
    sigmas = (rnd * config.p_std + config.p_mean).exp()
    if config.clamp_training_sigmas:
        sigmas = sigmas.clamp(config.sigma_min, config.sigma_max)
    return sigmas


def edm_loss(
    denoiser: nn.Module,
    images: torch.Tensor,
    config: EDMConfig | None = None,
    *,
    generator: torch.Generator | None = None,
    noise: torch.Tensor | None = None,
    sigmas: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    precond = as_edm_precond(denoiser)
    config = config or (precond.config if precond is not None else EDMConfig())
    config.validate()

    images = images.float()
    if sigmas is None:
        sigmas = sample_training_sigmas(
            images.shape[0],
            config,
            images.device,
            images.dtype,
            generator=generator,
        )
    else:
        sigmas = as_batch_sigma(sigmas, images.shape[0], images.device, images.dtype)

    if noise is None:
        noise = randn(images.shape, device=images.device, dtype=images.dtype, generator=generator)
    else:
        noise = noise.to(device=images.device, dtype=images.dtype)

    sigma_img = append_dims(sigmas, images.ndim)
    noisy_images = images + noise * sigma_img
    denoised = denoiser(noisy_images, sigmas)

    sigma_data = torch.as_tensor(config.sigma_data, device=images.device, dtype=images.dtype)
    weight = (sigma_img.square() + sigma_data.square()) / (sigma_img * sigma_data).square()
    per_sample_loss = (weight * (denoised - images).square()).flatten(1).mean(dim=1)
    loss = per_sample_loss.mean()

    logs = {
        "denoising_loss": loss.detach(),
        "sigma_mean": sigmas.mean().detach(),
        "sigma_min": sigmas.min().detach(),
        "sigma_max": sigmas.max().detach(),
    }
    return loss, logs


def get_auxiliary_losses(
    model: nn.Module,
    config: EDMConfig,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    raw = raw_model(model)
    total = torch.zeros((), device=device, dtype=dtype)
    logs: dict[str, torch.Tensor] = {}

    if use_ortho_auxiliary_loss(config) and hasattr(raw, "get_ortho_auxiliary_loss"):
        ortho_loss = raw.get_ortho_auxiliary_loss()
        if ortho_loss is not None:
            total = total + ortho_loss
            logs["ortho_auxiliary_loss"] = ortho_loss.detach()

    if config.use_router_auxiliary_loss and hasattr(raw, "get_router_auxiliary_loss"):
        router_loss = raw.get_router_auxiliary_loss()
        if router_loss is not None:
            total = total + router_loss
            logs["router_auxiliary_loss"] = router_loss.detach()

    return total, logs
