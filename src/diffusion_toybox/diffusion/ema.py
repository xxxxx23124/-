from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn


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
        for param in self.shadow_params:
            param.requires_grad_(False)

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
        for dst, src in zip(self.shadow_params, shadow_params, strict=False):
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
