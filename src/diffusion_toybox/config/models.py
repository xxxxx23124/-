from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Literal, Mapping, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _tuple(value: Any) -> tuple:
    if value is None:
        return ()
    if isinstance(value, tuple):
        return value
    if isinstance(value, list):
        return tuple(value)
    return tuple(value)


def _optional_tuple(value: Any) -> tuple | None:
    if value is None:
        return None
    return _tuple(value)


class ConfigBase(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    def as_plain_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class PathsConfig(ConfigBase):
    data_root: str | None = Field("generated_fractals/fractals.h5", description="HDF5 file or image directory.")
    output_dir: str = Field("runs/fractal_edm_128", description="Directory for metrics, samples, checkpoints, and config snapshots.")
    resume: str | None = Field(None, description="Checkpoint used to resume full training state.")
    init_from: str | None = Field(None, description="Checkpoint or state dict used only to initialize model weights.")
    strict_init: bool = Field(True, description="Require init_from weights to match the model exactly.")


class DataConfig(ConfigBase):
    image_size: int | tuple[int, int] = Field(128, description="Training image size. The dataset pipeline expects square images.")
    total_steps: int = Field(200_000, ge=1, description="Number of optimizer steps to run.")
    batch_size: int = Field(16, ge=1, description="Images per micro-batch.")
    gradient_accumulation_steps: int = Field(8, ge=1, description="Micro-batches per optimizer step.")
    sample_mode: Literal["single", "mosaic_2x2", "mixed"] = Field(
        "mixed",
        description="Return unconditioned images, conditioned mosaics, or a balanced full-image/mosaic mix.",
    )
    num_workers: int = Field(4, ge=0, description="DataLoader worker count.")
    pin_memory: bool = Field(True, description="Use pinned host memory when training on CUDA.")
    prefetch_factor: int = Field(2, ge=1, description="Prefetched batches per worker.")
    random_horizontal_flip: bool = Field(True, description="Use random horizontal flips.")
    random_geometric_augment: bool = Field(True, description="Use square dihedral rotations/reflections.")
    bad_sample_policy: Literal["raise", "skip"] = Field(
        "raise",
        description="How the dataset handles unreadable samples: raise immediately or skip with bounded retries.",
    )
    max_bad_sample_retries: int = Field(8, ge=0, description="Maximum alternate samples tried when bad_sample_policy is skip.")

    @field_validator("image_size", mode="before")
    @classmethod
    def _coerce_image_size(cls, value: Any) -> int | tuple[int, int]:
        if isinstance(value, list):
            return tuple(value)
        return value

    @model_validator(mode="after")
    def _validate_image_size(self) -> DataConfig:
        if isinstance(self.image_size, int):
            if self.image_size <= 0:
                raise ValueError("image_size must be positive.")
            return self
        if len(self.image_size) != 2:
            raise ValueError("image_size must be an int or a pair of ints.")
        height, width = self.image_size
        if height <= 0 or width <= 0:
            raise ValueError("image_size dimensions must be positive.")
        return self


class OptimizerConfig(ConfigBase):
    lr: float = Field(1.0e-4, gt=0, description="AdamW learning rate.")
    min_lr_ratio: float = Field(0.1, ge=0.0, le=1.0, description="Final cosine LR as a ratio of lr.")
    warmup_steps: int = Field(2_000, ge=0, description="Linear warmup steps.")
    weight_decay: float = Field(1.0e-4, ge=0.0, description="AdamW weight decay for decay parameters.")
    adam_beta1: float = Field(0.9, ge=0.0, lt=1.0, description="AdamW beta1.")
    adam_beta2: float = Field(0.95, ge=0.0, lt=1.0, description="AdamW beta2.")
    adam_eps: float = Field(1.0e-8, gt=0, description="AdamW epsilon.")
    adamw_foreach: bool | None = Field(False, description="Force AdamW foreach implementation; null lets PyTorch decide.")
    max_grad_norm: float | None = Field(1.0, description="Optional gradient clipping norm.")

    @field_validator("max_grad_norm")
    @classmethod
    def _validate_grad_norm(cls, value: float | None) -> float | None:
        if value is not None and value <= 0:
            raise ValueError("max_grad_norm must be positive when set.")
        return value


class EDMSettings(ConfigBase):
    sigma_data: float = Field(0.5, gt=0, description="Typical data standard deviation used by EDM preconditioning.")
    p_mean: float = Field(-1.2, description="Mean of log-normal training sigma distribution.")
    p_std: float = Field(1.2, gt=0, description="Stddev of log-normal training sigma distribution.")
    sigma_min: float = Field(0.002, gt=0, description="Minimum sampling sigma.")
    sigma_max: float = Field(80.0, gt=0, description="Maximum sampling sigma.")
    rho: float = Field(7.0, gt=0, description="Karras schedule curvature.")
    sample_num_steps: int = Field(32, ge=1, description="Sampler step count.")
    s_churn: float = Field(0.0, ge=0.0, description="EDM stochastic churn amount.")
    s_min: float = Field(0.0, ge=0.0, description="Minimum sigma for churn.")
    s_max: float = Field(1.0e20, ge=0.0, description="Maximum sigma for churn.")
    s_noise: float = Field(1.0, ge=0.0, description="Churn noise multiplier.")
    noise_conditioning: Literal["edm", "sigma"] = Field("edm", description="Conditioning value passed to the network: edm or sigma.")
    clamp_training_sigmas: bool = Field(True, description="Clamp training sigmas into the sampler range.")
    ema_decay: float | None = Field(0.999, description="EMA decay; null disables EMA.")
    use_ortho_auxiliary_loss: bool = Field(True, description="Enable model orthogonal auxiliary loss when supported.")
    use_router_auxiliary_loss: bool = Field(False, description="Enable router auxiliary loss collection when supported.")
    image_key: str | None = Field(None, description="Image tensor key for mapping batches.")
    non_blocking_to_device: bool = Field(True, description="Use non-blocking CUDA copies when possible.")

    @model_validator(mode="after")
    def _validate_edm(self) -> EDMSettings:
        if self.sigma_min >= self.sigma_max:
            raise ValueError("sigma_min must be smaller than sigma_max.")
        if self.ema_decay is not None and not (0.0 <= self.ema_decay < 1.0):
            raise ValueError("ema_decay must be in [0, 1) or null.")
        return self


class ModelConfig(ConfigBase):
    sigma_emb_dim: int = Field(192, ge=1)
    sigma_hidden_dim: int = Field(384, ge=1)
    sigma_layers: int = Field(4, ge=1)
    sigma_fourier_scale: float = Field(16.0, gt=0)
    num_experts: int = Field(4, ge=1)
    attn_head_dim: int = Field(64, ge=1)
    rope_base: float = Field(500.0, gt=0)
    rope_max_size: int | tuple[int, int] | None = None
    groups: int = Field(4, ge=1)
    dense_inc: int = Field(12, ge=1)
    dual_path_expansion_ratio: int = Field(4, ge=1)
    stem_channels: int = Field(48, ge=1)
    encoder_channels: tuple[int, ...] = (48, 96, 220)
    encoder_blocks: tuple[int, ...] = (1, 2, 3)
    decoder_blocks: tuple[int, ...] = (3, 2, 1)
    decoder_channels: tuple[int, ...] | None = (220, 96, 48)
    bottleneck_channels: int = Field(384, ge=1)
    bottleneck_inner_channels: int = Field(512, ge=1)
    bottleneck_layers: int = Field(4, ge=1)
    bottleneck_heads: int = Field(8, ge=1)
    bottleneck_ffn_mult: float = Field(4.0, gt=0)
    stage_transformer_blocks: int = Field(1, ge=0)
    stage_transformer_ffn_mult: float = Field(2.0, gt=0)
    use_qk_norm: bool = True
    mp_residual: bool = True
    encoder_attn_levels: tuple[int, ...] = (2,)
    decoder_attn_levels: tuple[int, ...] = (0,)
    encoder_attn_heads: int = Field(4, ge=1)
    decoder_attn_heads: int = Field(4, ge=1)
    ortho_weight: float = Field(1.0e-6, ge=0.0)
    router_temperature: float = Field(1.0, gt=0)
    router_balance_weight: float = Field(1.0e-6, ge=0.0)
    router_entropy_weight: float = Field(0.0, ge=0.0)
    sigma_cond_conv_roles: tuple[str, ...] = ("dual_path_spatial", "bottleneck_proj", "final")
    gradient_checkpointing: bool = False

    @field_validator(
        "encoder_channels",
        "encoder_blocks",
        "decoder_blocks",
        "decoder_channels",
        "encoder_attn_levels",
        "decoder_attn_levels",
        "sigma_cond_conv_roles",
        mode="before",
    )
    @classmethod
    def _coerce_tuple_fields(cls, value: Any) -> Any:
        if value is None:
            return None
        return _tuple(value)

    @field_validator("rope_max_size", mode="before")
    @classmethod
    def _coerce_rope_max_size(cls, value: Any) -> Any:
        if isinstance(value, list):
            return tuple(value)
        return value

    @model_validator(mode="after")
    def _validate_stage_lengths(self) -> ModelConfig:
        stages = len(self.encoder_channels)
        if stages == 0:
            raise ValueError("encoder_channels must contain at least one stage.")
        if len(self.encoder_blocks) != stages:
            raise ValueError("encoder_blocks must match encoder_channels length.")
        if len(self.decoder_blocks) != stages:
            raise ValueError("decoder_blocks must match encoder_channels length.")
        if self.decoder_channels is not None and len(self.decoder_channels) != stages:
            raise ValueError("decoder_channels must be null or match encoder_channels length.")
        return self


class ConditioningConfig(ConfigBase):
    enabled: bool = Field(True, description="Enable four-slot metadata text conditioning.")
    max_prompt_bytes: int = Field(96, ge=4, description="Maximum UTF-8 bytes per tile prompt, including markers.")
    text_dim: int = Field(256, ge=1, description="Text token and slot-context width.")
    text_layers: int = Field(2, ge=1, description="Shared per-prompt Transformer layer count.")
    text_heads: int = Field(8, ge=1, description="Text Transformer attention head count.")
    text_ffn_mult: float = Field(4.0, gt=0, description="Text Transformer SwiGLU expansion ratio.")
    condition_dropout: float = Field(0.1, ge=0.0, le=1.0, description="Whole-sample condition dropout for CFG training.")
    guidance_scale: float = Field(3.0, ge=0.0, description="Default classifier-free guidance scale for sampling.")

    @model_validator(mode="after")
    def _validate_attention_width(self) -> ConditioningConfig:
        if self.text_dim % self.text_heads != 0:
            raise ValueError("text_dim must be divisible by text_heads.")
        return self


class RuntimeConfig(ConfigBase):
    allow_tf32: bool = True
    channels_last: bool = True
    torch_compile: bool = True
    compile_backend: str | None = "inductor"
    compile_mode: str | None = "default"
    compile_fullgraph: bool = False
    compile_dynamic: bool | None = None
    compile_require_cuda: bool = True
    compile_disable_on_windows: bool = True
    compile_suppress_errors: bool = False
    compile_fallback_to_eager: bool = False
    compile_warn_on_skip: bool = True
    seed: int = 42
    sample_seed: int = 12_345
    device: str = "auto"
    profile_timing: bool = False

    @field_validator("compile_backend", "compile_mode")
    @classmethod
    def _validate_optional_strings(cls, value: str | None) -> str | None:
        if value is not None and value == "":
            return None
        return value


class OutputsConfig(ConfigBase):
    log_every: int = Field(50, ge=1)
    checkpoint_every: int | None = Field(
        1000,
        ge=1,
        description="Save a periodic training checkpoint every N optimizer steps; null disables periodic checkpoints.",
    )
    checkpoint_keep_last: int | None = Field(
        3,
        ge=1,
        description="Number of periodic checkpoints to keep; null keeps all periodic checkpoints.",
    )
    sample_batch_size: int = Field(16, ge=1)
    sample_nrow: int = Field(4, ge=1)
    sample_use_ema: bool = True
    loss_spike_threshold: float | None = Field(
        2.0,
        description="Emit a loss_spike event when a micro-batch loss is at least this value; null disables loss checks.",
    )
    grad_norm_spike_threshold: float | None = Field(
        1000.0,
        description="Emit a loss_spike event when optimizer-step grad norm is at least this value; null disables grad checks.",
    )

    @field_validator("loss_spike_threshold", "grad_norm_spike_threshold")
    @classmethod
    def _validate_spike_threshold(cls, value: float | None) -> float | None:
        if value is not None and value <= 0:
            raise ValueError("spike thresholds must be positive when set.")
        return value


def _default_paths_config() -> PathsConfig:
    return PathsConfig.model_validate({})


def _default_data_config() -> DataConfig:
    return DataConfig.model_validate({})


def _default_optimizer_config() -> OptimizerConfig:
    return OptimizerConfig.model_validate({})


def _default_edm_settings() -> EDMSettings:
    return EDMSettings.model_validate({})


def _default_model_config() -> ModelConfig:
    return ModelConfig.model_validate({})


def _default_conditioning_config() -> ConditioningConfig:
    return ConditioningConfig.model_validate({})


def _default_runtime_config() -> RuntimeConfig:
    return RuntimeConfig.model_validate({})


def _default_outputs_config() -> OutputsConfig:
    return OutputsConfig.model_validate({})


class TrainConfig(ConfigBase):
    paths: PathsConfig = Field(default_factory=_default_paths_config)
    data: DataConfig = Field(default_factory=_default_data_config)
    optimizer: OptimizerConfig = Field(default_factory=_default_optimizer_config)
    edm: EDMSettings = Field(default_factory=_default_edm_settings)
    model: ModelConfig = Field(default_factory=_default_model_config)
    conditioning: ConditioningConfig = Field(default_factory=_default_conditioning_config)
    runtime: RuntimeConfig = Field(default_factory=_default_runtime_config)
    outputs: OutputsConfig = Field(default_factory=_default_outputs_config)

    @model_validator(mode="after")
    def _validate_paths(self) -> TrainConfig:
        if self.paths.resume and self.paths.init_from:
            raise ValueError("Use either resume or init_from, not both.")
        conditioned_modes = {"mosaic_2x2", "mixed"}
        if self.conditioning.enabled and self.data.sample_mode not in conditioned_modes:
            raise ValueError("conditioning.enabled requires a conditioned data.sample_mode.")
        if not self.conditioning.enabled and self.data.sample_mode in conditioned_modes:
            raise ValueError("Conditioned data.sample_mode requires conditioning.enabled.")
        if self.data.sample_mode in conditioned_modes and self.image_size_square % 2 != 0:
            raise ValueError("Conditioned mosaic training requires an even square image_size.")
        if self.data.sample_mode == "mixed" and self.data.batch_size % 2 != 0:
            raise ValueError("data.sample_mode='mixed' requires an even batch_size for a 1:1 task mix.")
        return self

    @property
    def effective_batch_size(self) -> int:
        return self.data.batch_size * self.data.gradient_accumulation_steps

    @property
    def image_size_square(self) -> int:
        value = self.data.image_size
        if isinstance(value, int):
            return value
        height, width = value
        if height != width:
            raise ValueError("The current training dataset pipeline expects a square image_size.")
        return int(height)

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any] | TrainConfig, *, merge_defaults: bool = True) -> TrainConfig:
        if isinstance(config, cls):
            return config
        data = dict(config)
        if merge_defaults:
            data = merge_train_config_data(load_train_config_data(DEFAULT_TRAIN_CONFIG_PATH), data)
        return cls.model_validate(data)

    @classmethod
    def from_file(cls, path: str | Path | None = None) -> TrainConfig:
        config_path = DEFAULT_TRAIN_CONFIG_PATH if path is None else Path(path)
        data = load_train_config_data(config_path)
        merge_defaults = not _same_path(config_path, DEFAULT_TRAIN_CONFIG_PATH)
        if not merge_defaults:
            assert_complete_default_config_data(data)
        return cls.from_mapping(data, merge_defaults=merge_defaults)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TRAIN_CONFIG_PATH = PROJECT_ROOT / "configs" / "defaults" / "train.yaml"
SAVED_CONFIG_DIR = PROJECT_ROOT / "configs" / "saved"


def _same_path(left: str | Path, right: str | Path) -> bool:
    return Path(left).resolve() == Path(right).resolve()


def merge_train_config_data(defaults: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    merged = deepcopy(dict(defaults))
    for key, value in overrides.items():
        base_value = merged.get(key)
        if isinstance(base_value, Mapping) and isinstance(value, Mapping):
            merged[key] = merge_train_config_data(base_value, value)
        else:
            merged[key] = deepcopy(value)
    return merged


def missing_default_config_keys(data: Mapping[str, Any]) -> list[str]:
    missing: list[str] = []
    for group_name, group_field in TrainConfig.model_fields.items():
        if group_name not in data:
            missing.append(group_name)
            continue
        group_data = data[group_name]
        if not isinstance(group_data, Mapping):
            continue
        group_model = cast(type[ConfigBase], group_field.annotation)
        for field_name in group_model.model_fields:
            if field_name not in group_data:
                missing.append(f"{group_name}.{field_name}")
    return missing


def assert_complete_default_config_data(data: Mapping[str, Any]) -> None:
    missing = missing_default_config_keys(data)
    if missing:
        preview = ", ".join(missing[:8])
        suffix = "" if len(missing) <= 8 else f", ... ({len(missing)} total)"
        raise ValueError(f"Default train config is missing required default keys: {preview}{suffix}")


def load_train_config_data(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path is not None else DEFAULT_TRAIN_CONFIG_PATH
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise TypeError(f"Config file must contain a mapping at the top level: {config_path}")
    return data


def save_train_config(path: str | Path, config: TrainConfig | dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = config.as_plain_dict() if isinstance(config, TrainConfig) else TrainConfig.from_mapping(config).as_plain_dict()
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)
    return path


def default_train_config() -> TrainConfig:
    data = load_train_config_data(DEFAULT_TRAIN_CONFIG_PATH)
    assert_complete_default_config_data(data)
    return TrainConfig.from_mapping(data, merge_defaults=False)


def train_config_schema() -> dict[str, Any]:
    defaults = default_train_config().as_plain_dict()
    groups = []
    for group_key, title in (
        ("paths", "路径"),
        ("data", "数据和 Batch"),
        ("optimizer", "优化器和学习率"),
        ("edm", "EDM 噪声和采样"),
        ("model", "模型结构"),
        ("conditioning", "文字条件"),
        ("runtime", "运行时"),
        ("outputs", "日志和手动采样"),
    ):
        group_model = cast(type[ConfigBase], TrainConfig.model_fields[group_key].annotation)
        fields = []
        for field_key, field_info in group_model.model_fields.items():
            annotation = str(field_info.annotation)
            field_type = "string"
            if "bool" in annotation:
                field_type = "boolean"
            elif "int" in annotation and "tuple" not in annotation:
                field_type = "integer"
            elif "float" in annotation:
                field_type = "number"
            elif "tuple" in annotation:
                field_type = "list"
            nullable = "NoneType" in annotation or "| None" in annotation
            fields.append(
                {
                    "key": field_key,
                    "label": field_key,
                    "type": field_type,
                    "nullable": nullable,
                    "help": field_info.description or "",
                    "default": defaults[group_key][field_key],
                }
            )
        groups.append({"key": group_key, "title": title, "fields": fields})
    return {"groups": groups}
