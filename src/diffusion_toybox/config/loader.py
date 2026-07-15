from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping

from src.diffusion_toybox.config.models import (
    DEFAULT_TRAIN_CONFIG_PATH,
    PROJECT_ROOT,
    SAVED_CONFIG_DIR,
    TrainConfig,
    load_train_config_data,
    save_train_config,
)

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def load_yaml(path: str | Path) -> dict[str, Any]:
    return load_train_config_data(path)


def load_train_config_dict(path: str | Path | None = None) -> dict[str, Any]:
    return TrainConfig.from_file(path or DEFAULT_TRAIN_CONFIG_PATH).as_plain_dict()


def sanitize_config_name(name: str) -> str:
    safe = _SAFE_NAME_RE.sub("_", name.strip()).strip("._")
    return safe or "train_config"


def save_named_config(name: str, config: Mapping[str, Any], directory: str | Path | None = None) -> Path:
    directory = Path(directory) if directory is not None else SAVED_CONFIG_DIR
    filename = sanitize_config_name(name)
    if not filename.endswith((".yaml", ".yml")):
        filename = f"{filename}.yaml"
    return save_train_config(directory / filename, TrainConfig.from_mapping(dict(config)))


def list_saved_configs(directory: str | Path | None = None) -> list[dict[str, Any]]:
    directory = Path(directory) if directory is not None else SAVED_CONFIG_DIR
    if not directory.exists():
        return []
    configs = []
    for path in sorted(directory.glob("*.y*ml")):
        configs.append({"name": path.stem, "path": str(path.relative_to(PROJECT_ROOT))})
    return configs
