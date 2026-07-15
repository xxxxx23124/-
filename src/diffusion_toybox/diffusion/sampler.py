from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn as nn

from src.diffusion_toybox.diffusion.config import EDMConfig
from src.diffusion_toybox.diffusion.preconditioning import (
    EDMPrecond,
    as_edm_precond,
    get_router_auxiliary_loss_enabled,
    raw_model,
    set_router_auxiliary_loss_enabled,
)
from src.diffusion_toybox.diffusion.tensors import (
    ensure_finite_tensor,
    ensure_positive_sigma,
    ensure_same_shape,
    ensure_sample_shape,
    randn,
)
from src.diffusion_toybox.models.transunet.conditioning import NUM_CONDITION_TASKS


def edm_sigma_schedule(
    config: EDMConfig,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    num_steps: int | None = None,
) -> torch.Tensor:
    num_steps = config.num_steps if num_steps is None else num_steps
    if num_steps < 1:
        raise ValueError("num_steps must be at least 1.")
    ramp = torch.linspace(0, 1, num_steps, device=device, dtype=dtype)
    min_inv_rho = config.sigma_min ** (1.0 / config.rho)
    max_inv_rho = config.sigma_max ** (1.0 / config.rho)
    sigmas = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** config.rho
    return torch.cat([sigmas, sigmas.new_zeros(1)])


@torch.no_grad()
def sample_edm(
    model: nn.Module | EDMPrecond,
    shape: tuple[int, int, int, int],
    config: EDMConfig | None = None,
    *,
    device: torch.device | str | None = None,
    generator: torch.Generator | None = None,
    latents: torch.Tensor | None = None,
    clamp: bool = False,
    num_steps: int | None = None,
    token_ids: torch.Tensor | None = None,
    token_mask: torch.Tensor | None = None,
    task_ids: torch.Tensor | None = None,
    guidance_scale: float | None = None,
) -> torch.Tensor:
    precond_model = as_edm_precond(model)
    config = config or (precond_model.config if precond_model is not None else EDMConfig())
    config.validate()
    shape = ensure_sample_shape(shape)
    if precond_model is not None:
        precond_model.config = config
        denoiser = model
        state_module = precond_model
    else:
        denoiser = EDMPrecond(model, config)
        state_module = denoiser
    raw = raw_model(denoiser)
    device = torch.device(device) if device is not None else next(raw.parameters()).device
    dtype = torch.float32
    guidance_scale = config.guidance_scale if guidance_scale is None else float(guidance_scale)
    if guidance_scale < 0:
        raise ValueError("guidance_scale must be non-negative.")
    if (token_ids is None and token_mask is not None) or (token_ids is not None and token_mask is None):
        raise ValueError("token_ids and token_mask must be provided together.")
    if token_ids is not None and token_mask is not None:
        if token_ids.shape != token_mask.shape or token_ids.ndim != 3:
            raise ValueError("token_ids and token_mask must have matching [B, 4, L] shapes.")
        if token_ids.shape[0] != shape[0]:
            raise ValueError("Condition batch size must match sample batch size.")
        token_ids = token_ids.to(device=device, dtype=torch.long)
        token_mask = token_mask.to(device=device, dtype=torch.bool)
    elif task_ids is not None:
        raise ValueError("task_ids requires token_ids and token_mask.")
    if task_ids is not None:
        if task_ids.shape != (shape[0],):
            raise ValueError("task_ids must have shape [B] and match the sample batch size.")
        task_ids = task_ids.to(device=device, dtype=torch.long)
        if bool(((task_ids < 0) | (task_ids >= NUM_CONDITION_TASKS)).any().item()):
            raise ValueError("task_ids contains an unsupported condition task.")

    def denoise(input_images: torch.Tensor, sigma_batch: torch.Tensor) -> torch.Tensor:
        if token_ids is None or token_mask is None:
            return denoiser(input_images, sigma_batch)
        if task_ids is None:
            if guidance_scale == 0:
                return denoiser(input_images, sigma_batch, token_ids, torch.zeros_like(token_mask))
            conditioned = denoiser(input_images, sigma_batch, token_ids, token_mask)
            if guidance_scale == 1:
                return conditioned
            unconditioned = denoiser(input_images, sigma_batch, token_ids, torch.zeros_like(token_mask))
            return unconditioned + guidance_scale * (conditioned - unconditioned)
        if guidance_scale == 0:
            return denoiser(input_images, sigma_batch, token_ids, torch.zeros_like(token_mask), task_ids)
        conditioned = denoiser(input_images, sigma_batch, token_ids, token_mask, task_ids)
        if guidance_scale == 1:
            return conditioned
        unconditioned = denoiser(
            input_images,
            sigma_batch,
            token_ids,
            torch.zeros_like(token_mask),
            task_ids,
        )
        return unconditioned + guidance_scale * (conditioned - unconditioned)

    was_training = raw.training
    previous_router_enabled = get_router_auxiliary_loss_enabled(denoiser)
    state_module.eval()
    set_router_auxiliary_loss_enabled(denoiser, False)

    try:
        sigmas = edm_sigma_schedule(config, device=device, dtype=dtype, num_steps=num_steps)
        ensure_finite_tensor("sampling sigmas", sigmas)
        ensure_positive_sigma("sampling sigmas", sigmas[:-1])
        if latents is None:
            x = randn(shape, device=device, dtype=dtype, generator=generator) * sigmas[0]
        else:
            ensure_same_shape("latents", latents, shape, expected_name="sample")
            ensure_finite_tensor("latents", latents)
            x = latents.to(device=device, dtype=dtype) * sigmas[0]

        batch_size = shape[0]
        for step_idx in range(sigmas.numel() - 1):
            sigma_cur = sigmas[step_idx]
            sigma_next = sigmas[step_idx + 1]
            gamma = 0.0
            if config.s_churn > 0 and config.s_min <= float(sigma_cur) <= config.s_max:
                gamma = min(config.s_churn / max(sigmas.numel() - 1, 1), 2.0 ** 0.5 - 1.0)

            sigma_hat = sigma_cur * (1.0 + gamma)
            x_hat = x
            if gamma > 0:
                eps = randn(x.shape, device=device, dtype=dtype, generator=generator)
                noise_scale = torch.sqrt(sigma_hat.square() - sigma_cur.square()) * config.s_noise
                x_hat = x_hat + eps * noise_scale

            sigma_hat_batch = sigma_hat.expand(batch_size)
            denoised = denoise(x_hat, sigma_hat_batch)
            if not torch.is_tensor(denoised):
                raise TypeError("denoiser output must be a Tensor.")
            ensure_same_shape("denoiser output", denoised, x_hat, expected_name="x_hat")
            ensure_finite_tensor("denoiser output", denoised)
            d_cur = (x_hat - denoised) / sigma_hat
            x_euler = x_hat + (sigma_next - sigma_hat) * d_cur

            if sigma_next > 0:
                sigma_next_batch = sigma_next.expand(batch_size)
                denoised_next = denoise(x_euler, sigma_next_batch)
                if not torch.is_tensor(denoised_next):
                    raise TypeError("denoiser output must be a Tensor.")
                ensure_same_shape(
                    "denoiser output",
                    denoised_next,
                    x_euler,
                    expected_name="x_euler",
                )
                ensure_finite_tensor("denoiser output", denoised_next)
                d_next = (x_euler - denoised_next) / sigma_next
                x = x_hat + (sigma_next - sigma_hat) * (0.5 * d_cur + 0.5 * d_next)
            else:
                x = x_euler

        if clamp:
            x = x.clamp(-1.0, 1.0)
        return ensure_finite_tensor("samples", x)
    finally:
        state_module.train(was_training)
        restore_router_enabled = config.use_router_auxiliary_loss
        if previous_router_enabled is not None:
            restore_router_enabled = previous_router_enabled
        set_router_auxiliary_loss_enabled(denoiser, restore_router_enabled)


def maybe_ema_context(ema, model: nn.Module, use_ema: bool):
    if use_ema and ema is not None:
        return ema.average_parameters(model)
    return nullcontext()
