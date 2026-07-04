from __future__ import annotations

import platform
import warnings
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.diffusion_toybox.config.loader import load_train_config_dict


_TRAIN_DEFAULTS = load_train_config_dict()
_DATA_DEFAULTS = _TRAIN_DEFAULTS["data"]
_OPTIMIZER_DEFAULTS = _TRAIN_DEFAULTS["optimizer"]
_EDM_DEFAULTS = _TRAIN_DEFAULTS["edm"]
_RUNTIME_DEFAULTS = _TRAIN_DEFAULTS["runtime"]


@dataclass
class TorchCompileConfig:
    """Configuration for optional torch.compile acceleration."""

    enabled: bool = _RUNTIME_DEFAULTS["torch_compile"]
    backend: str | None = _RUNTIME_DEFAULTS["compile_backend"]
    mode: str | None = _RUNTIME_DEFAULTS["compile_mode"]
    fullgraph: bool = _RUNTIME_DEFAULTS["compile_fullgraph"]
    dynamic: bool | None = _RUNTIME_DEFAULTS["compile_dynamic"]
    require_cuda: bool = _RUNTIME_DEFAULTS["compile_require_cuda"]
    disable_on_windows: bool = _RUNTIME_DEFAULTS["compile_disable_on_windows"]
    suppress_errors: bool = _RUNTIME_DEFAULTS["compile_suppress_errors"]
    fallback_to_eager: bool = _RUNTIME_DEFAULTS["compile_fallback_to_eager"]
    warn_on_skip: bool = _RUNTIME_DEFAULTS["compile_warn_on_skip"]

    def validate(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("torch_compile.enabled must be a bool.")
        if self.backend is not None and not isinstance(self.backend, str):
            raise TypeError("torch_compile.backend must be a string or None.")
        if isinstance(self.backend, str) and not self.backend:
            raise ValueError("torch_compile.backend must not be empty.")
        if self.mode is not None and not isinstance(self.mode, str):
            raise TypeError("torch_compile.mode must be a string or None.")
        if isinstance(self.mode, str) and not self.mode:
            raise ValueError("torch_compile.mode must not be empty.")
        if self.dynamic is not None and not isinstance(self.dynamic, bool):
            raise TypeError("torch_compile.dynamic must be a bool or None.")
        for name in ("require_cuda", "disable_on_windows", "suppress_errors", "fallback_to_eager", "warn_on_skip"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"torch_compile.{name} must be a bool.")


@dataclass
class EDMConfig:
    """Configuration for EDM training and sampling in full precision."""

    sigma_data: float = _EDM_DEFAULTS["sigma_data"]
    p_mean: float = _EDM_DEFAULTS["p_mean"]
    p_std: float = _EDM_DEFAULTS["p_std"]
    sigma_min: float = _EDM_DEFAULTS["sigma_min"]
    sigma_max: float = _EDM_DEFAULTS["sigma_max"]
    rho: float = _EDM_DEFAULTS["rho"]
    num_steps: int = _EDM_DEFAULTS["sample_num_steps"]
    s_churn: float = _EDM_DEFAULTS["s_churn"]
    s_min: float = _EDM_DEFAULTS["s_min"]
    s_max: float = _EDM_DEFAULTS["s_max"]
    s_noise: float = _EDM_DEFAULTS["s_noise"]
    noise_conditioning: str = _EDM_DEFAULTS["noise_conditioning"]  # "edm" uses log(sigma) / 4.
    clamp_training_sigmas: bool = _EDM_DEFAULTS["clamp_training_sigmas"]
    use_ortho_auxiliary_loss: bool = _EDM_DEFAULTS["use_ortho_auxiliary_loss"]
    use_auxiliary_loss: bool | None = None  # Backward-compatible alias for use_ortho_auxiliary_loss.
    use_router_auxiliary_loss: bool = _EDM_DEFAULTS["use_router_auxiliary_loss"]
    gradient_accumulation_steps: int = _DATA_DEFAULTS["gradient_accumulation_steps"]
    max_grad_norm: float | None = _OPTIMIZER_DEFAULTS["max_grad_norm"]
    ema_decay: float | None = _EDM_DEFAULTS["ema_decay"]
    channels_last: bool = _RUNTIME_DEFAULTS["channels_last"]
    allow_tf32: bool = _RUNTIME_DEFAULTS["allow_tf32"]
    image_key: str | None = _EDM_DEFAULTS["image_key"]
    non_blocking_to_device: bool = _EDM_DEFAULTS["non_blocking_to_device"]
    torch_compile: TorchCompileConfig | Mapping[str, Any] | None = field(default_factory=TorchCompileConfig)

    def validate(self) -> None:
        if isinstance(self.torch_compile, Mapping):
            self.torch_compile = TorchCompileConfig(**self.torch_compile)
        if self.torch_compile is None:
            self.torch_compile = TorchCompileConfig(enabled=False)
        self.torch_compile.validate()
        if self.use_auxiliary_loss is not None:
            self.use_ortho_auxiliary_loss = bool(self.use_auxiliary_loss)

        if self.sigma_data <= 0:
            raise ValueError("sigma_data must be positive.")
        if self.p_std <= 0:
            raise ValueError("p_std must be positive.")
        if self.sigma_min <= 0 or self.sigma_max <= 0:
            raise ValueError("sigma_min and sigma_max must be positive.")
        if self.sigma_min >= self.sigma_max:
            raise ValueError("sigma_min must be smaller than sigma_max.")
        if self.rho <= 0:
            raise ValueError("rho must be positive.")
        if self.num_steps < 1:
            raise ValueError("num_steps must be at least 1.")
        if self.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be at least 1.")
        if self.max_grad_norm is not None and self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive when it is set.")
        if self.ema_decay is not None and not (0.0 <= self.ema_decay < 1.0):
            raise ValueError("ema_decay must be in [0, 1) or None.")
        if self.noise_conditioning not in {"edm", "sigma"}:
            raise ValueError("noise_conditioning must be either 'edm' or 'sigma'.")


def _append_dims(x: torch.Tensor, target_ndim: int) -> torch.Tensor:
    while x.ndim < target_ndim:
        x = x.unsqueeze(-1)
    return x


def _randn(shape: tuple[int, ...] | torch.Size,
           *,
           device: torch.device,
           dtype: torch.dtype,
           generator: torch.Generator | None = None) -> torch.Tensor:
    return torch.randn(shape, device=device, dtype=dtype, generator=generator)


def _as_batch_sigma(sigma: torch.Tensor | float,
                    batch_size: int,
                    device: torch.device,
                    dtype: torch.dtype) -> torch.Tensor:
    sigma = torch.as_tensor(sigma, device=device, dtype=dtype)
    if sigma.ndim == 0:
        sigma = sigma.expand(batch_size)
    sigma = sigma.reshape(-1)
    if sigma.numel() == 1:
        sigma = sigma.expand(batch_size)
    if sigma.shape[0] != batch_size:
        raise ValueError(f"sigma must have one value or {batch_size} values, got {sigma.shape[0]}.")
    return sigma


def _raw_model(model: nn.Module) -> nn.Module:
    model = _unwrap_compiled_module(model)
    return model.model if isinstance(model, EDMPrecond) else model


def _unwrap_compiled_module(model: nn.Module) -> nn.Module:
    while hasattr(model, "_orig_mod"):
        original = getattr(model, "_orig_mod")
        if original is model:
            break
        model = original
    return model


def _as_edm_precond(model: nn.Module) -> EDMPrecond | None:
    model = _unwrap_compiled_module(model)
    return model if isinstance(model, EDMPrecond) else None


def _use_ortho_auxiliary_loss(config: EDMConfig) -> bool:
    legacy_enabled = getattr(config, "use_auxiliary_loss", None)
    if legacy_enabled is not None:
        return bool(legacy_enabled)
    return bool(config.use_ortho_auxiliary_loss)


def set_router_auxiliary_loss_enabled(model: nn.Module, enabled: bool) -> bool:
    """Enable/disable router auxiliary collection if the model implements it."""
    model = _raw_model(model)
    if hasattr(model, "set_router_auxiliary_loss_enabled"):
        model.set_router_auxiliary_loss_enabled(bool(enabled))
        return True
    return False


def _get_router_auxiliary_loss_enabled(model: nn.Module) -> bool | None:
    raw = _raw_model(model)
    config = getattr(raw, "config", None)
    if config is not None and hasattr(config, "collect_router_auxiliary_loss"):
        return bool(config.collect_router_auxiliary_loss)
    return None


def _set_tf32_enabled(enabled: bool) -> None:
    # Keep default training numerics strict; use the new API when PyTorch provides it.
    precision = "tf32" if enabled else "ieee"
    try:
        torch.backends.cuda.matmul.fp32_precision = precision
        torch.backends.cudnn.conv.fp32_precision = precision
    except AttributeError:
        torch.backends.cuda.matmul.allow_tf32 = enabled
        torch.backends.cudnn.allow_tf32 = enabled


def _to_channels_last_4d(module: nn.Module) -> None:
    """Convert only rank-4 tensors; PyTorch rejects channels_last for Linear/scale params."""
    with torch.no_grad():
        for tensor in module.parameters():
            if tensor.ndim == 4:
                tensor.data = tensor.data.contiguous(memory_format=torch.channels_last)
            if tensor.grad is not None and tensor.grad.ndim == 4:
                tensor.grad.data = tensor.grad.data.contiguous(memory_format=torch.channels_last)

        for tensor in module.buffers():
            if tensor.ndim == 4:
                tensor.data = tensor.data.contiguous(memory_format=torch.channels_last)


def _module_device(model: nn.Module) -> torch.device:
    raw = _raw_model(model)
    try:
        return next(raw.parameters()).device
    except StopIteration:
        try:
            return next(raw.buffers()).device
        except StopIteration:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compile_model_for_edm(model: nn.Module,
                          config: TorchCompileConfig) -> tuple[nn.Module, bool, str | None]:
    """Compile an EDM callable when the platform supports torch.compile well."""
    config.validate()
    if not config.enabled:
        return model, False, "disabled"

    def skip(reason: str) -> tuple[nn.Module, bool, str]:
        if config.warn_on_skip:
            warnings.warn(f"torch.compile skipped: {reason}", RuntimeWarning, stacklevel=2)
        return model, False, reason

    if not hasattr(torch, "compile"):
        return skip("current PyTorch build does not provide torch.compile")
    if config.disable_on_windows and platform.system().lower().startswith("win"):
        return skip("disabled on Windows; use the Linux Docker environment for torch.compile")

    device = _module_device(model)
    if config.require_cuda and device.type != "cuda":
        return skip(f"requires CUDA device, got {device.type}")

    if config.suppress_errors:
        try:
            torch_dynamo = __import__("torch._dynamo", fromlist=["config"])

            torch_dynamo.config.suppress_errors = True
        except Exception:
            pass

    compile_kwargs: dict[str, Any] = {
        "backend": config.backend,
        "fullgraph": config.fullgraph,
    }
    if config.mode is not None:
        compile_kwargs["mode"] = config.mode
    if config.dynamic is not None:
        compile_kwargs["dynamic"] = config.dynamic

    try:
        compiled = torch.compile(model, **compile_kwargs)
    except Exception as exc:
        if not config.fallback_to_eager:
            raise
        return skip(f"failed to initialize torch.compile: {exc}")

    return compiled, True, None


class EDMPrecond(nn.Module):
    """EDM preconditioning wrapper around DiffusionTransUNet-like models."""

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
        sigma = _as_batch_sigma(sigma, x.shape[0], x.device, x.dtype)
        sigma_img = _append_dims(sigma, x.ndim)
        sigma_data = torch.as_tensor(self.config.sigma_data, device=x.device, dtype=x.dtype)

        c_skip = sigma_data.square() / (sigma_img.square() + sigma_data.square())
        c_out = sigma_img * sigma_data / torch.sqrt(sigma_img.square() + sigma_data.square())
        c_in = torch.rsqrt(sigma_img.square() + sigma_data.square())
        c_noise = self._network_condition(sigma)

        model_out = self.model(c_in * x, c_noise)
        return c_skip * x + c_out * model_out


def sample_training_sigmas(batch_size: int,
                           config: EDMConfig,
                           device: torch.device,
                           dtype: torch.dtype,
                           generator: torch.Generator | None = None) -> torch.Tensor:
    rnd = _randn((batch_size,), device=device, dtype=dtype, generator=generator)
    sigmas = (rnd * config.p_std + config.p_mean).exp()
    if config.clamp_training_sigmas:
        sigmas = sigmas.clamp(config.sigma_min, config.sigma_max)
    return sigmas


def edm_loss(denoiser: nn.Module | EDMPrecond,
             images: torch.Tensor,
             config: EDMConfig | None = None,
             *,
             generator: torch.Generator | None = None,
             noise: torch.Tensor | None = None,
             sigmas: torch.Tensor | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the weighted EDM denoising loss for clean images in [-1, 1]."""
    precond = _as_edm_precond(denoiser)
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
        sigmas = _as_batch_sigma(sigmas, images.shape[0], images.device, images.dtype)

    if noise is None:
        noise = _randn(images.shape, device=images.device, dtype=images.dtype, generator=generator)
    else:
        noise = noise.to(device=images.device, dtype=images.dtype)

    sigma_img = _append_dims(sigmas, images.ndim)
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


def get_auxiliary_losses(model: nn.Module,
                         config: EDMConfig,
                         device: torch.device,
                         dtype: torch.dtype) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Collect optional model auxiliary losses with hasattr-based compatibility."""
    raw = _raw_model(model)
    total = torch.zeros((), device=device, dtype=dtype)
    logs: dict[str, torch.Tensor] = {}

    if _use_ortho_auxiliary_loss(config) and hasattr(raw, "get_ortho_auxiliary_loss"):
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


class EMAModel:
    """Lightweight EMA helper for better sampling without changing training grads."""

    def __init__(self, model: nn.Module, decay: float, device: torch.device | str | None = None):
        if not (0.0 <= decay < 1.0):
            raise ValueError("EMA decay must be in [0, 1).")
        self.decay = decay
        self.device = torch.device(device) if device is not None else None
        self.shadow_params = [
            p.detach().clone().to(self.device if self.device is not None else p.device)
            for p in model.parameters()
            if p.requires_grad
        ]
        for p in self.shadow_params:
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        shadow_idx = 0
        for param in model.parameters():
            if not param.requires_grad:
                continue
            shadow = self.shadow_params[shadow_idx]
            value = param.detach().to(device=shadow.device, dtype=shadow.dtype)
            shadow.lerp_(value, 1.0 - self.decay)
            shadow_idx += 1

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        shadow_idx = 0
        for param in model.parameters():
            if not param.requires_grad:
                continue
            param.copy_(self.shadow_params[shadow_idx].to(device=param.device, dtype=param.dtype))
            shadow_idx += 1

    @contextmanager
    def average_parameters(self, model: nn.Module):
        backup = [p.detach().clone() for p in model.parameters() if p.requires_grad]
        self.copy_to(model)
        try:
            yield model
        finally:
            backup_idx = 0
            with torch.no_grad():
                for param in model.parameters():
                    if not param.requires_grad:
                        continue
                    param.copy_(backup[backup_idx].to(device=param.device, dtype=param.dtype))
                    backup_idx += 1

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "shadow_params": [p.cpu() for p in self.shadow_params],
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        self.decay = float(state_dict["decay"])
        shadow_params = state_dict["shadow_params"]
        if len(shadow_params) != len(self.shadow_params):
            raise ValueError("EMA state has a different number of parameters.")
        for dst, src in zip(self.shadow_params, shadow_params):
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))


class EDMTrainer:
    """Single-GPU, full-precision EDM trainer with gradient accumulation."""

    def __init__(self,
                 model: nn.Module | EDMPrecond,
                 optimizer: torch.optim.Optimizer,
                 config: EDMConfig | None = None,
                 *,
                 device: torch.device | str | None = None):
        self.config = config or (model.config if isinstance(model, EDMPrecond) else EDMConfig())
        self.config.validate()
        if isinstance(model, EDMPrecond):
            model.config = self.config
            self.denoiser = model
        else:
            self.denoiser = EDMPrecond(model, self.config)
        self.model = _raw_model(self.denoiser)
        self.optimizer = optimizer
        self.device = torch.device(device) if device is not None else next(self.model.parameters()).device
        self.global_step = 0
        self.micro_step = 0
        self._accumulated_steps = 0

        self.model.to(self.device)
        if self.config.channels_last:
            _to_channels_last_4d(self.model)
        _set_tf32_enabled(self.config.allow_tf32)

        set_router_auxiliary_loss_enabled(self.model, self.config.use_router_auxiliary_loss)
        self.forward_denoiser, self.torch_compile_enabled, self.torch_compile_skip_reason = compile_model_for_edm(
            self.denoiser,
            self.config.torch_compile,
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
        return images

    def train_batch(self,
                    batch: Any,
                    *,
                    generator: torch.Generator | None = None) -> dict[str, float | int | bool | None]:
        self.model.train()
        images = self.prepare_images(batch)

        loss, logs = edm_loss(self.forward_denoiser, images, self.config, generator=generator)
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
        return out

    def _step_optimizer(self) -> float | None:
        scale = 1.0 / float(self._accumulated_steps)
        for param in self.model.parameters():
            if param.grad is not None:
                param.grad.mul_(scale)

        grad_norm: float | None = None
        if self.config.max_grad_norm is not None:
            grad_norm_tensor = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            grad_norm = float(grad_norm_tensor.detach().cpu())

        self.optimizer.step()
        if self.ema is not None:
            self.ema.update(self.model)
        self.optimizer.zero_grad(set_to_none=True)
        self.global_step += 1
        self._accumulated_steps = 0
        return grad_norm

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

    def train_epoch(self,
                    dataloader: Any,
                    *,
                    max_batches: int | None = None,
                    flush_at_end: bool = True,
                    generator: torch.Generator | None = None) -> dict[str, float | int | bool | None]:
        totals: dict[str, float] = {}
        count = 0
        last_logs: dict[str, float | int | bool | None] = {}

        for batch_idx, batch in enumerate(dataloader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            last_logs = self.train_batch(batch, generator=generator)
            count += 1
            for key, value in last_logs.items():
                if key in {"global_step", "micro_step", "accumulated_steps", "optimizer_stepped"}:
                    continue
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    totals[key] = totals.get(key, 0.0) + float(value)

        if flush_at_end:
            last_logs.update(self.flush())

        averages = {f"mean_{key}": value / max(count, 1) for key, value in totals.items()}
        averages.update(last_logs)
        averages["batches"] = count
        return averages

    @torch.no_grad()
    def sample(self,
               shape: tuple[int, int, int, int],
               *,
               use_ema: bool = True,
               generator: torch.Generator | None = None,
               latents: torch.Tensor | None = None,
               clamp: bool = False) -> torch.Tensor:
        ctx = self.ema.average_parameters(self.model) if use_ema and self.ema is not None else nullcontext()
        with ctx:
            return sample_edm(
                self.forward_denoiser,
                shape,
                self.config,
                device=self.device,
                generator=generator,
                latents=latents,
                clamp=clamp,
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


def edm_sigma_schedule(config: EDMConfig,
                       device: torch.device,
                       dtype: torch.dtype = torch.float32,
                       num_steps: int | None = None) -> torch.Tensor:
    num_steps = config.num_steps if num_steps is None else num_steps
    if num_steps < 1:
        raise ValueError("num_steps must be at least 1.")
    ramp = torch.linspace(0, 1, num_steps, device=device, dtype=dtype)
    min_inv_rho = config.sigma_min ** (1.0 / config.rho)
    max_inv_rho = config.sigma_max ** (1.0 / config.rho)
    sigmas = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** config.rho
    return torch.cat([sigmas, sigmas.new_zeros(1)])


@torch.no_grad()
def sample_edm(model: nn.Module | EDMPrecond,
               shape: tuple[int, int, int, int],
               config: EDMConfig | None = None,
               *,
               device: torch.device | str | None = None,
               generator: torch.Generator | None = None,
               latents: torch.Tensor | None = None,
               clamp: bool = False,
               num_steps: int | None = None) -> torch.Tensor:
    precond_model = _as_edm_precond(model)
    config = config or (precond_model.config if precond_model is not None else EDMConfig())
    config.validate()
    if precond_model is not None:
        precond_model.config = config
        denoiser = model
        state_module = precond_model
    else:
        denoiser = EDMPrecond(model, config)
        state_module = denoiser
    raw = _raw_model(denoiser)
    device = torch.device(device) if device is not None else next(raw.parameters()).device
    dtype = torch.float32

    was_training = raw.training
    previous_router_enabled = _get_router_auxiliary_loss_enabled(denoiser)
    state_module.eval()
    set_router_auxiliary_loss_enabled(denoiser, False)

    try:
        sigmas = edm_sigma_schedule(config, device=device, dtype=dtype, num_steps=num_steps)
        if latents is None:
            x = _randn(shape, device=device, dtype=dtype, generator=generator) * sigmas[0]
        else:
            if tuple(latents.shape) != tuple(shape):
                raise ValueError(f"latents shape must be {shape}, got {tuple(latents.shape)}.")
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
                eps = _randn(x.shape, device=device, dtype=dtype, generator=generator)
                noise_scale = torch.sqrt(sigma_hat.square() - sigma_cur.square()) * config.s_noise
                x_hat = x_hat + eps * noise_scale

            sigma_hat_batch = sigma_hat.expand(batch_size)
            denoised = denoiser(x_hat, sigma_hat_batch)
            d_cur = (x_hat - denoised) / sigma_hat
            x_euler = x_hat + (sigma_next - sigma_hat) * d_cur

            if sigma_next > 0:
                sigma_next_batch = sigma_next.expand(batch_size)
                denoised_next = denoiser(x_euler, sigma_next_batch)
                d_next = (x_euler - denoised_next) / sigma_next
                x = x_hat + (sigma_next - sigma_hat) * (0.5 * d_cur + 0.5 * d_next)
            else:
                x = x_euler

        if clamp:
            x = x.clamp(-1.0, 1.0)
        return x
    finally:
        state_module.train(was_training)
        restore_router_enabled = config.use_router_auxiliary_loss
        if previous_router_enabled is not None:
            restore_router_enabled = previous_router_enabled
        set_router_auxiliary_loss_enabled(denoiser, restore_router_enabled)


def save_checkpoint(path: str | Path,
                    model: nn.Module,
                    optimizer: torch.optim.Optimizer | None = None,
                    trainer: EDMTrainer | None = None,
                    extra: Mapping[str, Any] | None = None) -> None:
    payload: dict[str, Any] = {"model": _raw_model(model).state_dict()}
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if trainer is not None:
        payload["trainer"] = trainer.state_dict()
    if extra is not None:
        payload["extra"] = dict(extra)
    torch.save(payload, Path(path))


def load_checkpoint(path: str | Path,
                    model: nn.Module,
                    optimizer: torch.optim.Optimizer | None = None,
                    trainer: EDMTrainer | None = None,
                    map_location: str | torch.device = "cpu") -> dict[str, Any]:
    payload = torch.load(Path(path), map_location=map_location)
    _raw_model(model).load_state_dict(payload["model"])
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    if trainer is not None and "trainer" in payload:
        trainer.load_state_dict(payload["trainer"])
    return payload
