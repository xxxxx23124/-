from __future__ import annotations

import platform
import warnings
from typing import Any

import torch
import torch.nn as nn

from src.diffusion_toybox.diffusion.config import TorchCompileConfig
from src.diffusion_toybox.diffusion.preconditioning import raw_model


def set_tf32_enabled(enabled: bool) -> None:
    precision = "tf32" if enabled else "ieee"
    try:
        torch.backends.cuda.matmul.fp32_precision = precision
        torch.backends.cudnn.conv.fp32_precision = precision
    except AttributeError:
        torch.backends.cuda.matmul.allow_tf32 = enabled
        torch.backends.cudnn.allow_tf32 = enabled


def to_channels_last_4d(module: nn.Module) -> None:
    with torch.no_grad():
        for tensor in module.parameters():
            if tensor.ndim == 4:
                tensor.data = tensor.data.contiguous(memory_format=torch.channels_last)
            if tensor.grad is not None and tensor.grad.ndim == 4:
                tensor.grad.data = tensor.grad.data.contiguous(memory_format=torch.channels_last)

        for tensor in module.buffers():
            if tensor.ndim == 4:
                tensor.data = tensor.data.contiguous(memory_format=torch.channels_last)


def module_device(model: nn.Module) -> torch.device:
    raw = raw_model(model)
    try:
        return next(raw.parameters()).device
    except StopIteration:
        try:
            return next(raw.buffers()).device
        except StopIteration:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compile_model_for_edm(model: nn.Module, config: TorchCompileConfig) -> tuple[nn.Module, bool, str | None]:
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

    device = module_device(model)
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
