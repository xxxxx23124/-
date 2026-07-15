from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn

from src.diffusion_toybox.diffusion.config import EDMConfig, TorchCompileConfig
from src.diffusion_toybox.diffusion.ema import EMAModel
from src.diffusion_toybox.diffusion.losses import edm_loss, get_auxiliary_losses
from src.diffusion_toybox.diffusion.preconditioning import (
    EDMPrecond,
    raw_model,
    set_router_auxiliary_loss_enabled,
)
from src.diffusion_toybox.diffusion.runtime import (
    compile_model_for_edm,
    set_tf32_enabled,
    to_channels_last_4d,
)
from src.diffusion_toybox.diffusion.sampler import maybe_ema_context, sample_edm
from src.diffusion_toybox.diffusion.tensors import ensure_image_batch
from src.diffusion_toybox.models.transunet.conditioning import (
    FULL_IMAGE_TASK_ID,
    MOSAIC_2X2_TASK_ID,
    NUM_CONDITION_TASKS,
)


class EDMTrainer:
    """Single-GPU, full-precision EDM trainer with gradient accumulation."""

    def __init__(
        self,
        model: nn.Module | EDMPrecond,
        optimizer: torch.optim.Optimizer,
        config: EDMConfig | None = None,
        *,
        device: torch.device | str | None = None,
    ):
        self.config = config or (model.config if isinstance(model, EDMPrecond) else EDMConfig())
        self.config.validate()
        if isinstance(model, EDMPrecond):
            model.config = self.config
            self.denoiser = model
        else:
            self.denoiser = EDMPrecond(model, self.config)
        self.model = raw_model(self.denoiser)
        self.optimizer = optimizer
        self.device = torch.device(device) if device is not None else next(self.model.parameters()).device
        self.global_step = 0
        self.micro_step = 0
        self._accumulated_steps = 0

        self.model.to(self.device)
        if self.config.channels_last:
            to_channels_last_4d(self.model)
        set_tf32_enabled(self.config.allow_tf32)
        torch_compile_config = self.config.torch_compile
        if not isinstance(torch_compile_config, TorchCompileConfig):
            raise TypeError("torch_compile must resolve to a TorchCompileConfig.")

        set_router_auxiliary_loss_enabled(self.model, self.config.use_router_auxiliary_loss)
        self.forward_denoiser, self.torch_compile_enabled, self.torch_compile_skip_reason = compile_model_for_edm(
            self.denoiser,
            torch_compile_config,
        )
        self.ema = EMAModel(self.model, self.config.ema_decay) if self.config.ema_decay is not None else None
        self.optimizer.zero_grad(set_to_none=True)

    def set_router_auxiliary_loss_enabled(self, enabled: bool) -> bool:
        self.config.use_router_auxiliary_loss = bool(enabled)
        return set_router_auxiliary_loss_enabled(self.model, enabled)

    def _extract_images(self, batch: Any) -> torch.Tensor:
        if torch.is_tensor(batch):
            images = batch
        elif isinstance(batch, Mapping):
            if self.config.image_key is None:
                tensor_keys = [key for key, value in batch.items() if torch.is_tensor(value)]
                if not tensor_keys:
                    raise ValueError("Mapping batch does not contain a tensor image value.")
                images = batch[tensor_keys[0]]
            else:
                images = batch[self.config.image_key]
        elif isinstance(batch, (tuple, list)) and batch and torch.is_tensor(batch[0]):
            images = batch[0]
        else:
            raise TypeError("Batch must be a Tensor, mapping, or sequence whose first item is a Tensor.")

        if images.ndim != 4:
            raise ValueError(f"Images must be NCHW tensors, got shape {tuple(images.shape)}.")
        return images

    def prepare_images(self, batch: Any) -> torch.Tensor:
        images = self._extract_images(batch)
        images = images.to(
            device=self.device,
            dtype=torch.float32,
            non_blocking=self.config.non_blocking_to_device and self.device.type == "cuda",
        )
        if self.config.channels_last:
            images = images.contiguous(memory_format=torch.channels_last)
        return ensure_image_batch("batch images", images)

    def prepare_conditioning(
        self,
        batch: Any,
        batch_size: int,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if not isinstance(batch, Mapping):
            return None, None, None
        token_ids = batch.get("token_ids")
        token_mask = batch.get("token_mask")
        if token_ids is None and token_mask is None:
            return None, None, None
        if not torch.is_tensor(token_ids) or not torch.is_tensor(token_mask):
            raise TypeError("Mapping batch token_ids and token_mask must both be tensors.")
        if token_ids.shape != token_mask.shape or token_ids.ndim != 3:
            raise ValueError("Batch token_ids and token_mask must have matching [B, 4, L] shapes.")
        if token_ids.shape[0] != batch_size:
            raise ValueError("Condition batch size must match image batch size.")
        task_ids = batch.get("task_ids")
        if task_ids is None:
            task_ids = torch.full((batch_size,), MOSAIC_2X2_TASK_ID, dtype=torch.long)
        if not torch.is_tensor(task_ids) or task_ids.shape != (batch_size,):
            raise ValueError("Batch task_ids must be a tensor shaped [B].")
        task_ids = task_ids.to(dtype=torch.long)
        if bool(((task_ids < 0) | (task_ids >= NUM_CONDITION_TASKS)).any().item()):
            raise ValueError("Batch task_ids contains an unsupported condition task.")
        prompt_present = token_mask.to(dtype=torch.bool).any(dim=2)
        full_valid = prompt_present[:, 0] & ~prompt_present[:, 1:].any(dim=1)
        mosaic_valid = prompt_present.all(dim=1)
        valid = torch.where(task_ids == FULL_IMAGE_TASK_ID, full_valid, mosaic_valid)
        if not bool(valid.all().item()):
            raise ValueError("Batch prompt slots do not match their task_ids.")
        non_blocking = self.config.non_blocking_to_device and self.device.type == "cuda"
        return (
            token_ids.to(device=self.device, dtype=torch.long, non_blocking=non_blocking),
            token_mask.to(device=self.device, dtype=torch.bool, non_blocking=non_blocking),
            task_ids.to(device=self.device, dtype=torch.long, non_blocking=non_blocking),
        )

    def train_batch(
        self,
        batch: Any,
        *,
        generator: torch.Generator | None = None,
    ) -> dict[str, float | int | bool | None]:
        self.model.train()
        batch_global_step = self.global_step
        batch_micro_step = self.micro_step + 1
        images = self.prepare_images(batch)
        token_ids, token_mask, task_ids = self.prepare_conditioning(batch, images.shape[0])
        if token_mask is not None and self.config.condition_dropout > 0:
            dropped = torch.rand(
                (images.shape[0],),
                device=self.device,
                generator=generator,
            ) < self.config.condition_dropout
            token_mask = token_mask & ~dropped[:, None, None]

        loss, logs = edm_loss(
            self.forward_denoiser,
            images,
            self.config,
            generator=generator,
            token_ids=token_ids,
            token_mask=token_mask,
            task_ids=task_ids,
        )
        aux_loss, aux_logs = get_auxiliary_losses(self.model, self.config, images.device, images.dtype)
        total_loss = loss + aux_loss

        total_loss.backward()
        self.micro_step += 1
        self._accumulated_steps += 1

        stepped = False
        grad_norm: float | None = None
        if self._accumulated_steps >= self.config.gradient_accumulation_steps:
            grad_norm = self._step_optimizer()
            stepped = True

        out: dict[str, float | int | bool | None] = {
            "loss": float(total_loss.detach().cpu()),
            "denoising_loss": float(logs["denoising_loss"].cpu()),
            "batch_loss_is_outlier": False,
            "batch_global_step": batch_global_step,
            "batch_micro_step": batch_micro_step,
            "optimizer_stepped": stepped,
            "global_step": self.global_step,
            "micro_step": self.micro_step,
            "accumulated_steps": self._accumulated_steps,
            "grad_norm": grad_norm,
            "torch_compile_enabled": self.torch_compile_enabled,
            "sigma_mean": float(logs["sigma_mean"].cpu()),
            "sigma_min": float(logs["sigma_min"].cpu()),
            "sigma_max": float(logs["sigma_max"].cpu()),
        }
        for key, value in aux_logs.items():
            out[key] = float(value.cpu())
        for key, value in logs.items():
            if key.startswith("denoising_loss_") or key.startswith("sample_count_"):
                out[key] = float(value.cpu())
        return out

    def _step_optimizer(self) -> float | None:
        scale = 1.0 / float(self._accumulated_steps)
        for param in self.model.parameters():
            if param.grad is not None:
                param.grad.mul_(scale)
        self._ensure_finite_gradients()

        grad_norm: float | None = None
        if self.config.max_grad_norm is not None:
            try:
                grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.max_grad_norm,
                    error_if_nonfinite=True,
                )
            except RuntimeError as exc:
                raise FloatingPointError(f"Gradient norm must be finite before optimizer step: {exc}") from exc
            grad_norm = float(grad_norm_tensor.detach().cpu())

        self.optimizer.step()
        if self.ema is not None:
            self.ema.update(self.model)
        self.optimizer.zero_grad(set_to_none=True)
        self.global_step += 1
        self._accumulated_steps = 0
        return grad_norm

    def _ensure_finite_gradients(self) -> None:
        for name, param in self.model.named_parameters():
            grad = param.grad
            if grad is None:
                continue
            finite = torch.isfinite(grad)
            if bool(finite.all().item()):
                continue
            bad_count = int((~finite).sum().detach().cpu())
            raise FloatingPointError(
                "Gradient must contain only finite values before optimizer step: "
                f"{name} has {bad_count}/{grad.numel()} non-finite values."
            )

    def flush(self) -> dict[str, float | int | bool | None]:
        if self._accumulated_steps == 0:
            return {
                "optimizer_stepped": False,
                "global_step": self.global_step,
                "micro_step": self.micro_step,
                "accumulated_steps": 0,
                "grad_norm": None,
            }
        grad_norm = self._step_optimizer()
        return {
            "optimizer_stepped": True,
            "global_step": self.global_step,
            "micro_step": self.micro_step,
            "accumulated_steps": self._accumulated_steps,
            "grad_norm": grad_norm,
        }

    @torch.no_grad()
    def sample(
        self,
        shape: tuple[int, int, int, int],
        *,
        use_ema: bool = True,
        generator: torch.Generator | None = None,
        latents: torch.Tensor | None = None,
        clamp: bool = False,
        token_ids: torch.Tensor | None = None,
        token_mask: torch.Tensor | None = None,
        task_ids: torch.Tensor | None = None,
        guidance_scale: float | None = None,
    ) -> torch.Tensor:
        with maybe_ema_context(self.ema, self.model, use_ema):
            return sample_edm(
                self.forward_denoiser,
                shape,
                self.config,
                device=self.device,
                generator=generator,
                latents=latents,
                clamp=clamp,
                token_ids=token_ids,
                token_mask=token_mask,
                task_ids=task_ids,
                guidance_scale=guidance_scale,
            )

    def state_dict(self) -> dict[str, Any]:
        return {
            "global_step": self.global_step,
            "micro_step": self.micro_step,
            "ema": None if self.ema is None else self.ema.state_dict(),
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        self.global_step = int(state_dict.get("global_step", 0))
        self.micro_step = int(state_dict.get("micro_step", 0))
        if self.ema is not None and state_dict.get("ema") is not None:
            self.ema.load_state_dict(state_dict["ema"])
