from dataclasses import dataclass

from src.diffusion_toybox.config.loader import load_train_config_dict

_TRAIN_DEFAULTS = load_train_config_dict()
_DATA_DEFAULTS = _TRAIN_DEFAULTS["data"]
_EDM_DEFAULTS = _TRAIN_DEFAULTS["edm"]
_MODEL_DEFAULTS = _TRAIN_DEFAULTS["model"]
_CONDITIONING_DEFAULTS = _TRAIN_DEFAULTS["conditioning"]


def _tuple_default(name: str) -> tuple:
    return tuple(_MODEL_DEFAULTS[name])


def _optional_tuple_default(name: str) -> tuple | None:
    value = _MODEL_DEFAULTS[name]
    return None if value is None else tuple(value)


def _default_rope_size() -> int:
    image_size = _DATA_DEFAULTS["image_size"]
    return image_size if isinstance(image_size, int) else int(image_size[0])

@dataclass
class TransUNetConfig:
    image_size: int | tuple[int, int] = _DATA_DEFAULTS["image_size"]
    sigma_emb_dim: int = _MODEL_DEFAULTS["sigma_emb_dim"]
    sigma_hidden_dim: int = _MODEL_DEFAULTS["sigma_hidden_dim"]
    sigma_layers: int = _MODEL_DEFAULTS["sigma_layers"]
    sigma_fourier_scale: float = _MODEL_DEFAULTS["sigma_fourier_scale"]
    num_experts: int = _MODEL_DEFAULTS["num_experts"]
    attn_head_dim: int = _MODEL_DEFAULTS["attn_head_dim"]
    rope_base: float = _MODEL_DEFAULTS["rope_base"]
    rope_max_size: int | tuple[int, int] | None = _MODEL_DEFAULTS["rope_max_size"]
    groups: int = _MODEL_DEFAULTS["groups"]
    dense_inc: int = _MODEL_DEFAULTS["dense_inc"]
    dual_path_expansion_ratio: int = _MODEL_DEFAULTS["dual_path_expansion_ratio"]
    stem_channels: int = _MODEL_DEFAULTS["stem_channels"]
    encoder_channels: tuple[int, ...] = _tuple_default("encoder_channels")
    encoder_blocks: tuple[int, ...] = _tuple_default("encoder_blocks")
    decoder_blocks: tuple[int, ...] = _tuple_default("decoder_blocks")
    decoder_channels: tuple[int, ...] | None = _optional_tuple_default("decoder_channels")
    bottleneck_channels: int = _MODEL_DEFAULTS["bottleneck_channels"]
    bottleneck_inner_channels: int = _MODEL_DEFAULTS["bottleneck_inner_channels"]
    bottleneck_layers: int = _MODEL_DEFAULTS["bottleneck_layers"]
    bottleneck_heads: int = _MODEL_DEFAULTS["bottleneck_heads"]
    bottleneck_ffn_mult: float = _MODEL_DEFAULTS["bottleneck_ffn_mult"]
    stage_transformer_blocks: int = _MODEL_DEFAULTS["stage_transformer_blocks"]
    stage_transformer_ffn_mult: float = _MODEL_DEFAULTS["stage_transformer_ffn_mult"]
    use_qk_norm: bool = _MODEL_DEFAULTS["use_qk_norm"]
    mp_residual: bool = _MODEL_DEFAULTS["mp_residual"]
    encoder_attn_levels: tuple[int, ...] = _tuple_default("encoder_attn_levels")
    decoder_attn_levels: tuple[int, ...] = _tuple_default("decoder_attn_levels")
    encoder_attn_heads: int = _MODEL_DEFAULTS["encoder_attn_heads"]
    decoder_attn_heads: int = _MODEL_DEFAULTS["decoder_attn_heads"]
    ortho_weight: float = _MODEL_DEFAULTS["ortho_weight"]
    router_temperature: float = _MODEL_DEFAULTS["router_temperature"]
    router_balance_weight: float = _MODEL_DEFAULTS["router_balance_weight"]
    router_entropy_weight: float = _MODEL_DEFAULTS["router_entropy_weight"]
    collect_router_auxiliary_loss: bool = _EDM_DEFAULTS["use_router_auxiliary_loss"]
    sigma_cond_conv_roles: tuple[str, ...] = _tuple_default("sigma_cond_conv_roles")
    gradient_checkpointing: bool = _MODEL_DEFAULTS["gradient_checkpointing"]
    conditioning_enabled: bool = _CONDITIONING_DEFAULTS["enabled"]
    text_max_length: int = _CONDITIONING_DEFAULTS["max_prompt_bytes"]
    text_dim: int = _CONDITIONING_DEFAULTS["text_dim"]
    text_layers: int = _CONDITIONING_DEFAULTS["text_layers"]
    text_heads: int = _CONDITIONING_DEFAULTS["text_heads"]
    text_ffn_mult: float = _CONDITIONING_DEFAULTS["text_ffn_mult"]


def _to_2tuple(value: int | tuple[int, int], name: str) -> tuple[int, int]:
    if isinstance(value, int):
        return value, value
    if isinstance(value, tuple) and len(value) == 2:
        return int(value[0]), int(value[1])
    raise ValueError(f"{name} must be an int or a tuple of two ints, got {value!r}.")

