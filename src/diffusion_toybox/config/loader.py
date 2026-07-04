from __future__ import annotations

import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

import yaml

from src.diffusion_toybox.config.models import (
    DEFAULT_TRAIN_CONFIG_PATH,
    PROJECT_ROOT,
    SAVED_CONFIG_DIR,
    TrainConfig,
    load_train_config_data,
    save_train_config,
)
from src.diffusion_toybox.config.schema import iter_field_keys


_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def load_yaml(path: str | Path) -> dict[str, Any]:
    return load_train_config_data(path)


def write_yaml(path: str | Path, data: Mapping[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(dict(data), f, sort_keys=False, allow_unicode=True)
    return path


def load_train_config_dict(path: str | Path | None = None) -> dict[str, Any]:
    return TrainConfig.from_file(path or DEFAULT_TRAIN_CONFIG_PATH).as_plain_dict()


def flatten_train_config(config: Mapping[str, Any]) -> dict[str, Any]:
    field_to_group = iter_field_keys()
    values: dict[str, Any] = {}
    for field_name, group_name in field_to_group.items():
        group = config.get(group_name, {})
        if not isinstance(group, Mapping):
            raise TypeError(f"Config group {group_name!r} must be a mapping.")
        if field_name in group:
            values[field_name] = deepcopy(group[field_name])
    return values


def nest_train_config(values: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    field_to_group = iter_field_keys()
    nested: dict[str, dict[str, Any]] = {}
    for field_name, value in values.items():
        group_name = field_to_group.get(field_name)
        if group_name is None:
            continue
        nested.setdefault(group_name, {})[field_name] = deepcopy(value)
    return nested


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
