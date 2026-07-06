from __future__ import annotations

from typing import Any, cast

from src.diffusion_toybox.config.models import (
    ConfigBase,
    TrainConfig,
    train_config_schema,
)


def get_config_schema() -> dict[str, Any]:
    return train_config_schema()


def iter_field_keys() -> dict[str, str]:
    out: dict[str, str] = {}
    for group_name, group_field in TrainConfig.model_fields.items():
        group_model = cast(type[ConfigBase], group_field.annotation)
        for field_name in group_model.model_fields:
            out[field_name] = group_name
    return out
