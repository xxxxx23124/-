from __future__ import annotations

import torch
import torch.nn as nn

from src.diffusion_toybox.diffusion.config import EDMConfig
from src.diffusion_toybox.diffusion.preconditioning import as_edm_precond, raw_model
from src.diffusion_toybox.diffusion.tensors import (
    append_dims,
    as_batch_sigma,
    ensure_finite_scalar,
    ensure_finite_tensor,
    ensure_image_batch,
    ensure_positive_sigma,
    ensure_same_shape,
    randn,
)
from src.diffusion_toybox.models.transunet.conditioning import (
    FULL_IMAGE_TASK_ID,
    MOSAIC_2X2_TASK_ID,
)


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
    return ensure_positive_sigma("training sigmas", sigmas)


def _scalar_debug_value(tensor: torch.Tensor) -> float:
    return float(tensor.detach().cpu())


def _nonfinite_denoiser_message(
    denoised: torch.Tensor,
    images: torch.Tensor,
    noisy_images: torch.Tensor,
    sigmas: torch.Tensor,
) -> str:
    finite = torch.isfinite(denoised)
    bad_count = int((~finite).sum().detach().cpu())
    return (
        "denoiser output must contain only finite values "
        f"({bad_count}/{denoised.numel()} non-finite). "
        f"batch_shape={tuple(images.shape)}, "
        f"sigma_min={_scalar_debug_value(sigmas.min()):.6g}, "
        f"sigma_mean={_scalar_debug_value(sigmas.mean()):.6g}, "
        f"sigma_max={_scalar_debug_value(sigmas.max()):.6g}, "
        f"image_abs_max={_scalar_debug_value(images.detach().abs().max()):.6g}, "
        f"noisy_abs_max={_scalar_debug_value(noisy_images.detach().abs().max()):.6g}."
    )


def edm_loss(
    denoiser: nn.Module,
    images: torch.Tensor,
    config: EDMConfig | None = None,
    *,
    generator: torch.Generator | None = None,
    noise: torch.Tensor | None = None,
    sigmas: torch.Tensor | None = None,
    token_ids: torch.Tensor | None = None,
    token_mask: torch.Tensor | None = None,
    task_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    precond = as_edm_precond(denoiser)
    config = config or (precond.config if precond is not None else EDMConfig())
    config.validate()

    images = ensure_image_batch("images", images.float())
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
    ensure_same_shape("noise", noise, images, expected_name="images")
    ensure_finite_tensor("noise", noise)

    sigma_img = append_dims(sigmas, images.ndim)
    noisy_images = images + noise * sigma_img
    if token_ids is None and token_mask is None and task_ids is None:
        denoised = denoiser(noisy_images, sigmas)
    elif token_ids is None or token_mask is None:
        raise ValueError("token_ids and token_mask must be provided together.")
    elif task_ids is None:
        denoised = denoiser(noisy_images, sigmas, token_ids, token_mask)
    else:
        denoised = denoiser(noisy_images, sigmas, token_ids, token_mask, task_ids)
    if not torch.is_tensor(denoised):
        raise TypeError("denoiser output must be a Tensor.")
    ensure_same_shape("denoiser output", denoised, images, expected_name="images")
    if not bool(torch.isfinite(denoised).all().item()):
        raise ValueError(_nonfinite_denoiser_message(denoised, images, noisy_images, sigmas))

    sigma_data = torch.as_tensor(config.sigma_data, device=images.device, dtype=images.dtype)
    weight = (sigma_img.square() + sigma_data.square()) / (sigma_img * sigma_data).square()
    per_sample_loss = (weight * (denoised - images).square()).flatten(1).mean(dim=1)
    loss = ensure_finite_scalar("denoising_loss", per_sample_loss.mean())

    logs = {
        "denoising_loss": loss.detach(),
        "sigma_mean": sigmas.mean().detach(),
        "sigma_min": sigmas.min().detach(),
        "sigma_max": sigmas.max().detach(),
    }
    if task_ids is not None:
        task_ids = task_ids.to(device=per_sample_loss.device, dtype=torch.long)
        for task_id, task_name in (
            (FULL_IMAGE_TASK_ID, "full_image"),
            (MOSAIC_2X2_TASK_ID, "mosaic_2x2"),
        ):
            selected = (task_ids == task_id).to(dtype=per_sample_loss.dtype)
            count = selected.sum()
            task_loss = (per_sample_loss * selected).sum() / count.clamp_min(1.0)
            logs[f"denoising_loss_{task_name}"] = task_loss.detach()
            logs[f"sample_count_{task_name}"] = count.detach()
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

    ortho_loss_fn = getattr(raw, "get_ortho_auxiliary_loss", None)
    if callable(ortho_loss_fn):
        ortho_loss = ortho_loss_fn()
        if ortho_loss is not None:
            if not torch.is_tensor(ortho_loss):
                raise TypeError("ortho auxiliary loss must be a Tensor.")
            ensure_finite_scalar("ortho auxiliary loss", ortho_loss)
            total = total + ortho_loss
            logs["ortho_auxiliary_loss"] = ortho_loss.detach()

    router_loss_fn = getattr(raw, "get_router_auxiliary_loss", None)
    if callable(router_loss_fn):
        router_loss = router_loss_fn()
        if router_loss is not None:
            if not torch.is_tensor(router_loss):
                raise TypeError("router auxiliary loss must be a Tensor.")
            ensure_finite_scalar("router auxiliary loss", router_loss)
            total = total + router_loss
            logs["router_auxiliary_loss"] = router_loss.detach()

    expert_metrics_fn = getattr(raw, "get_expert_metrics", None)
    if callable(expert_metrics_fn):
        expert_metrics = expert_metrics_fn()
        if not isinstance(expert_metrics, dict):
            raise TypeError("expert metrics must be a dict.")
        for name, value in expert_metrics.items():
            if not torch.is_tensor(value):
                raise TypeError(f"expert metric {name!r} must be a Tensor.")
            ensure_finite_scalar(f"expert metric {name}", value)
            logs[name] = value.detach()

    return total, logs
