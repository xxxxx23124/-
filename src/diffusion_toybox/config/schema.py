from __future__ import annotations

from typing import Any

from src.diffusion_toybox.config.models import TrainConfig, train_config_schema


def get_config_schema() -> dict[str, Any]:
    return train_config_schema()


def iter_field_keys() -> dict[str, str]:
    return {
        field_name: group_name
        for group_name, group_field in TrainConfig.model_fields.items()
        for field_name in group_field.annotation.model_fields
    }
