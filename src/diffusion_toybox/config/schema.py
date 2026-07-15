from __future__ import annotations

from typing import Any

from src.diffusion_toybox.config.models import train_config_schema


def get_config_schema() -> dict[str, Any]:
    return train_config_schema()
