from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.diffusion_toybox.diffusion.preconditioning import raw_model

CHECKPOINT_SCHEMA_VERSION = 2


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    trainer: Any | None = None,
    extra: Mapping[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model": raw_model(model).state_dict(),
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if trainer is not None:
        payload["trainer"] = trainer.state_dict()
    if extra is not None:
        payload["extra"] = dict(extra)
    torch.save(payload, Path(path))


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    trainer: Any | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location=map_location)
    if not isinstance(payload, Mapping) or "model" not in payload:
        raise ValueError("Checkpoint must contain a 'model' state dict in the new schema.")
    schema_version = payload.get("schema_version")
    if schema_version != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(f"Checkpoint schema_version must be {CHECKPOINT_SCHEMA_VERSION}, got {schema_version!r}.")
    raw_model(model).load_state_dict(payload["model"])
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    if trainer is not None and "trainer" in payload:
        trainer.load_state_dict(payload["trainer"])
    return dict(payload)
