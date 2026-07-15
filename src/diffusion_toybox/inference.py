from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import torch

from src.diffusion_toybox.config import TrainConfig
from src.diffusion_toybox.diffusion.checkpoint import CHECKPOINT_SCHEMA_VERSION
from src.diffusion_toybox.training.factory import (
    create_model,
    create_optimizer,
    create_trainer,
    resolve_device,
)
from src.diffusion_toybox.training.loop import sample_and_save


def config_from_checkpoint(path: str | Path) -> tuple[TrainConfig, dict[str, Any]]:
    checkpoint_path = Path(path)
    payload = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(payload, Mapping):
        raise ValueError("Checkpoint payload must be a mapping.")
    if payload.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            f"Checkpoint schema_version must be {CHECKPOINT_SCHEMA_VERSION}, "
            f"got {payload.get('schema_version')!r}."
        )
    extra = payload.get("extra")
    if not isinstance(extra, Mapping) or not isinstance(extra.get("train_config"), Mapping):
        raise ValueError("Checkpoint does not contain extra.train_config for inference.")
    config = TrainConfig.from_mapping(dict(extra["train_config"]), merge_defaults=False)
    config.runtime.torch_compile = False
    return config, dict(payload)


def sample_checkpoint(
    checkpoint: str | Path,
    output_dir: str | Path,
    *,
    mode: str,
    prompt: str | None = None,
    prompts: Sequence[str] | None = None,
    guidance_scale: float | None = None,
    command_id: str = "offline",
) -> Path:
    checkpoint_path = Path(checkpoint).resolve()
    config, payload = config_from_checkpoint(checkpoint_path)
    if config.image_size_square != 128:
        raise ValueError(
            f"This inference path requires a 128x128 checkpoint, got {config.image_size_square}."
        )

    device = resolve_device(config.runtime.device)
    model = create_model(config)
    optimizer = create_optimizer(model, config)
    trainer = create_trainer(model, optimizer, config, device)
    model_state = payload.get("model")
    if not isinstance(model_state, Mapping):
        raise ValueError("Checkpoint does not contain a model state dict.")
    trainer.model.load_state_dict(model_state)
    trainer_state = payload.get("trainer")
    if isinstance(trainer_state, Mapping):
        trainer.load_state_dict(trainer_state)

    extra = payload.get("extra")
    step = int(extra.get("step", trainer.global_step)) if isinstance(extra, Mapping) else trainer.global_step
    del payload
    normalized_prompts = None
    if prompts is not None:
        values = tuple(str(value) for value in prompts)
        if len(values) != 4:
            raise ValueError("mosaic_2x2 inference requires exactly four prompts.")
        normalized_prompts = cast(tuple[str, str, str, str], values)
    return sample_and_save(
        trainer,
        config,
        step,
        Path(output_dir),
        command_id=command_id,
        mode=mode,
        prompt=prompt,
        prompts=normalized_prompts,
        guidance_scale=guidance_scale,
        checkpoint=str(checkpoint_path),
    )
