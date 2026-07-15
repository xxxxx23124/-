from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class TorchCompileConfig:
    enabled: bool = True
    backend: str | None = "inductor"
    mode: str | None = "default"
    fullgraph: bool = False
    dynamic: bool | None = None
    require_cuda: bool = True
    disable_on_windows: bool = True
    suppress_errors: bool = False
    fallback_to_eager: bool = True
    warn_on_skip: bool = True

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("torch_compile.enabled must be a bool.")
        for name in ("backend", "mode"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise TypeError(f"torch_compile.{name} must be a string or None.")
            if value == "":
                raise ValueError(f"torch_compile.{name} must not be empty.")
        if self.dynamic is not None and not isinstance(self.dynamic, bool):
            raise TypeError("torch_compile.dynamic must be a bool or None.")
        for name in ("require_cuda", "disable_on_windows", "suppress_errors", "fallback_to_eager", "warn_on_skip"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"torch_compile.{name} must be a bool.")


@dataclass
class EDMConfig:
    sigma_data: float = 0.5
    p_mean: float = -1.2
    p_std: float = 1.2
    sigma_min: float = 0.002
    sigma_max: float = 80.0
    rho: float = 7.0
    num_steps: int = 32
    s_churn: float = 0.0
    s_min: float = 0.0
    s_max: float = 1.0e20
    s_noise: float = 1.0
    noise_conditioning: Literal["edm", "sigma"] = "edm"
    clamp_training_sigmas: bool = True
    use_ortho_auxiliary_loss: bool = True
    use_router_auxiliary_loss: bool = False
    gradient_accumulation_steps: int = 8
    max_grad_norm: float | None = 1.0
    ema_decay: float | None = 0.999
    channels_last: bool = True
    allow_tf32: bool = True
    image_key: str | None = None
    non_blocking_to_device: bool = True
    condition_dropout: float = 0.0
    guidance_scale: float = 1.0
    torch_compile: TorchCompileConfig | Mapping[str, Any] | None = field(default_factory=TorchCompileConfig)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if isinstance(self.torch_compile, Mapping):
            self.torch_compile = TorchCompileConfig(**self.torch_compile)
        if self.torch_compile is None:
            self.torch_compile = TorchCompileConfig(enabled=False)
        self.torch_compile.validate()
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
        if self.s_churn < 0:
            raise ValueError("s_churn must be non-negative.")
        if self.s_min < 0 or self.s_max < 0:
            raise ValueError("s_min and s_max must be non-negative.")
        if self.s_min > self.s_max:
            raise ValueError("s_min must be less than or equal to s_max.")
        if self.s_noise < 0:
            raise ValueError("s_noise must be non-negative.")
        if self.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be at least 1.")
        if self.max_grad_norm is not None and self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive when it is set.")
        if self.ema_decay is not None and not (0.0 <= self.ema_decay < 1.0):
            raise ValueError("ema_decay must be in [0, 1) or None.")
        if self.noise_conditioning not in {"edm", "sigma"}:
            raise ValueError("noise_conditioning must be either 'edm' or 'sigma'.")
        if not 0.0 <= self.condition_dropout <= 1.0:
            raise ValueError("condition_dropout must be in [0, 1].")
        if self.guidance_scale < 0:
            raise ValueError("guidance_scale must be non-negative.")
