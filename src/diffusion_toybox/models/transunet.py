import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.diffusion_toybox.config.loader import load_train_config_dict

_TRAIN_DEFAULTS = load_train_config_dict()
_DATA_DEFAULTS = _TRAIN_DEFAULTS["data"]
_EDM_DEFAULTS = _TRAIN_DEFAULTS["edm"]
_MODEL_DEFAULTS = _TRAIN_DEFAULTS["model"]


def _tuple_default(name: str) -> tuple:
    return tuple(_MODEL_DEFAULTS[name])


def _optional_tuple_default(name: str) -> tuple | None:
    value = _MODEL_DEFAULTS[name]
    return None if value is None else tuple(value)


def _default_rope_size() -> int:
    image_size = _DATA_DEFAULTS["image_size"]
    return image_size if isinstance(image_size, int) else int(image_size[0])


def _make_activation() -> nn.Module:
    return nn.SiLU()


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


def _to_2tuple(value: int | tuple[int, int], name: str) -> tuple[int, int]:
    if isinstance(value, int):
        return value, value
    if isinstance(value, tuple) and len(value) == 2:
        return int(value[0]), int(value[1])
    raise ValueError(f"{name} must be an int or a tuple of two ints, got {value!r}.")


_SIGMA_COND_CONV_ROLE_ALL = "all"
_VALID_SIGMA_COND_CONV_ROLES = frozenset({
    _SIGMA_COND_CONV_ROLE_ALL,
    "stem",
    "dual_path_input",
    "dual_path_spatial",
    "dual_path_expand",
    "dual_path_residual",
    "dual_path_dense",
    "downsample",
    "upsample",
    "fusion",
    "bottleneck_proj",
    "final",
})


def _normalize_sigma_cond_conv_roles(roles) -> tuple[str, ...]:
    if isinstance(roles, str):
        raise ValueError("sigma_cond_conv_roles must be an iterable of role names, not a single string.")

    normalized = tuple(roles)
    invalid_roles = [role for role in normalized if role not in _VALID_SIGMA_COND_CONV_ROLES]
    if invalid_roles:
        valid_roles = ", ".join(sorted(_VALID_SIGMA_COND_CONV_ROLES))
        raise ValueError(f"sigma_cond_conv_roles contains invalid roles {invalid_roles}; valid roles: {valid_roles}.")
    return normalized


def _mp_residual_add(residual: torch.Tensor, update: torch.Tensor, gate: torch.Tensor, enabled: bool) -> torch.Tensor:
    gated_update = update * gate
    if not enabled:
        return residual + gated_update

    denom = torch.sqrt(1.0 + gate.square()).clamp_min(1e-6)
    return (residual + gated_update) / denom


class SigmaAgnosticConv2d(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: int,
                 stride: int = 1,
                 padding: int = 0,
                 groups: int = 1,
                 bias: bool = False):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=bias
        )

    @property
    def weight(self) -> torch.Tensor:
        return self.conv.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.conv.bias

    def forward(self, x: torch.Tensor, sigma_emb: torch.Tensor | None = None) -> torch.Tensor:
        return self.conv(x)


class Factory:
    def __init__(self,
                 sigma_emb_dim,
                 convolution_kernel_group=_MODEL_DEFAULTS["num_experts"],
                 attn_head_dim=_MODEL_DEFAULTS["attn_head_dim"],
                 rope_height=_default_rope_size(),
                 rope_width=_default_rope_size(),
                 rope_base=_MODEL_DEFAULTS["rope_base"],
                 router_temperature=_MODEL_DEFAULTS["router_temperature"],
                 collect_router_auxiliary_loss=_EDM_DEFAULTS["use_router_auxiliary_loss"],
                 sigma_cond_conv_roles=_tuple_default("sigma_cond_conv_roles"),
                 use_qk_norm=_MODEL_DEFAULTS["use_qk_norm"],
                 mp_residual=_MODEL_DEFAULTS["mp_residual"],):
        self.sigma_emb_dim = sigma_emb_dim
        self.convolution_kernel_group = convolution_kernel_group
        self.attn_head_dim = attn_head_dim
        self.router_temperature = router_temperature
        self.collect_router_auxiliary_loss = collect_router_auxiliary_loss
        self.sigma_cond_conv_roles = _normalize_sigma_cond_conv_roles(sigma_cond_conv_roles)
        self.sigma_cond_conv_role_set = set(self.sigma_cond_conv_roles)
        self.use_qk_norm = bool(use_qk_norm)
        self.mp_residual = bool(mp_residual)
        self.rope = RoPE2D(
            dim=self.attn_head_dim,
            height=rope_height,
            width=rope_width,
            base=rope_base
        )

    def uses_sigma_cond_conv(self, role: str | None) -> bool:
        if role is not None and role not in _VALID_SIGMA_COND_CONV_ROLES:
            raise ValueError(f"Unknown sigma-conditioned convolution role: {role!r}.")
        return (
            _SIGMA_COND_CONV_ROLE_ALL in self.sigma_cond_conv_role_set
            or role in self.sigma_cond_conv_role_set
        )

    def get_conv(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 padding=0,
                 groups=1,
                 bias=False,
                 role: str | None = None):
        bias = False
        if self.uses_sigma_cond_conv(role):
            return self.get_condconv(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=bias
            )

        return SigmaAgnosticConv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=bias
        )

    def get_condconv(self, in_channels, out_channels, kernel_size, stride=1, padding=0, groups=1, bias=False):
        bias = False
        return SigmaCondConv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            sigma_emb_dim=self.sigma_emb_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=bias,
            num_experts=self.convolution_kernel_group,
            router_temperature=self.router_temperature,
            collect_router_auxiliary_loss=self.collect_router_auxiliary_loss,
            activation_factory=self.get_act
        )

    def get_sigma_embedding(self, hidden_dim=512, num_layers=5, fourier_scale=16.0):
        return SigmaEmbedding(
            sigma_emb_dim=self.sigma_emb_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            fourier_scale=fourier_scale,
            activation_factory=self.get_act
        )

    def get_act(self):
        return _make_activation()

    def get_rms(self, channels):
        return RMSNorm(channels=channels)

    def get_selfattn(self, channels, num_heads):
        return SelfAttention(
            channels=channels,
            num_heads=num_heads,
            rope=self.rope,
            use_qk_norm=self.use_qk_norm
        )

    def get_crossattn(self, channels, num_heads):
        return CrossAttention(
            channels=channels,
            num_heads=num_heads,
            rope=self.rope,
            use_qk_norm=self.use_qk_norm
        )

    def get_swiglu(self, channels, inner_channels):
        return SigmaFiLMSwiGLU(
            channels=channels,
            inner_channels=inner_channels,
            sigma_emb_dim=self.sigma_emb_dim,
            activation_factory=self.get_act
        )


class RoPE2D(nn.Module):
    inv_freq: torch.Tensor

    def __init__(
            self,
            dim: int = 64,
            height: int = 256,
            width: int = 256,
            base: float = 500.0
    ):
        super().__init__()

        if dim % 4 != 0:
            raise ValueError(f"dim must be 4*n, got 4*{dim // 4}+{dim % 4}")

        self.dim = dim
        self.height = height
        self.width = width
        self.base = base

        half_dim = dim // 2
        quarter_dim = half_dim // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, quarter_dim, dtype=torch.float) / quarter_dim))
        self.register_buffer("inv_freq", inv_freq)

    def _build_freqs(self, height: int, width: int, device: torch.device, dtype: torch.dtype):
        if height > self.height or width > self.width:
            raise ValueError(
                f"RoPE2D cache supports up to {(self.height, self.width)}, got {(height, width)}."
            )

        half_dim = self.dim // 2
        inv_freq = self.inv_freq.to(device=device)

        t_y = torch.arange(height, device=device, dtype=inv_freq.dtype)
        freqs_y = torch.einsum('i,j->ij', t_y, inv_freq)
        emb_y = torch.cat((freqs_y, freqs_y), dim=-1)
        emb_y = emb_y.unsqueeze(1).expand(-1, width, -1).reshape(1, 1, height * width, half_dim)

        t_x = torch.arange(width, device=device, dtype=inv_freq.dtype)
        freqs_x = torch.einsum('i,j->ij', t_x, inv_freq)
        emb_x = torch.cat((freqs_x, freqs_x), dim=-1)
        emb_x = emb_x.unsqueeze(0).expand(height, -1, -1).reshape(1, 1, height * width, half_dim)

        return emb_y.cos().to(dtype), emb_y.sin().to(dtype), emb_x.cos().to(dtype), emb_x.sin().to(dtype)

    def forward(self,
                q: torch.Tensor,
                k: torch.Tensor,
                height: int | None = None,
                width: int | None = None,
                ) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = q.shape[2]

        if height is None or width is None:
            side = int(math.sqrt(seq_len))
            if side * side != seq_len:
                raise ValueError("RoPE2D needs height and width for non-square sequences.")
            height = width = side

        if seq_len != height * width:
            raise ValueError(f"RoPE2D got seq_len={seq_len}, but height*width={height * width}.")

        cos_y, sin_y, cos_x, sin_x = self._build_freqs(height, width, q.device, q.dtype)

        def main_path(x_in: torch.Tensor):
            y_part, x_part = x_in.chunk(2, dim=-1)

            y_out = y_part * cos_y + self.rotate_half(y_part) * sin_y
            x_out = x_part * cos_x + self.rotate_half(x_part) * sin_x

            return torch.cat((y_out, x_out), dim=-1)

        q_embed = main_path(q)
        k_embed = main_path(k)

        return q_embed, k_embed

    def rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2:]
        return torch.cat((-x2, x1), dim=-1)


class GaussianFourierProjection(nn.Module):
    W: torch.Tensor

    def __init__(self, embed_dim, scale=16.0):
        super().__init__()
        W = torch.randn(embed_dim // 2) * scale
        self.register_buffer("W", W)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_proj = x[:, None] * self.W[None, :] * 2 * torch.pi
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)


class ResMLPBlock(nn.Module):
    def __init__(self, dim, activation_factory: Callable[[], nn.Module] = _make_activation):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim, bias=False),
            activation_factory(),
            nn.Linear(dim, dim, bias=False),
        )
        self.act = activation_factory()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class SigmaEmbedding(nn.Module):
    def __init__(self,
                 sigma_emb_dim=256,
                 hidden_dim=512,
                 num_layers=6,
                 fourier_scale=16.0,
                 activation_factory: Callable[[], nn.Module] = _make_activation):
        super().__init__()
        self.fourier = GaussianFourierProjection(hidden_dim, scale=fourier_scale)
        self.input_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            activation_factory()
        )
        self.mapping = nn.ModuleList([
            ResMLPBlock(hidden_dim, activation_factory=activation_factory) for _ in range(num_layers)
        ])
        self.out_proj = nn.Linear(hidden_dim, sigma_emb_dim, bias=False)

    def forward(self, sigma: torch.Tensor) -> torch.Tensor:
        if sigma.dtype == torch.long:
            sigma = sigma.float()
        if sigma.ndim == 0:
            sigma = sigma[None]
        sigma = sigma.reshape(sigma.shape[0], -1)
        if sigma.shape[1] != 1:
            raise ValueError(f"sigma must be a scalar per batch item, got shape {tuple(sigma.shape)}.")
        x = self.fourier(sigma[:, 0])
        x = self.input_proj(x)
        for block in self.mapping:
            x = block(x)
        return self.out_proj(x)


class Modulator(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 activation_factory: Callable[[], nn.Module] = _make_activation):
        super().__init__()
        hidden_dim = max(64, in_channels // 4)
        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden_dim, bias=False),
            activation_factory(),
            nn.Linear(hidden_dim, in_channels, bias=False),
        )
        self.act = activation_factory()
        self.to_out = nn.Linear(in_channels, out_channels, bias=False)

        self._init_weights()

    def _init_weights(self):
        nn.init.zeros_(self.to_out.weight)

    def forward(self, sigma_emb: torch.Tensor) -> torch.Tensor:
        sigma_emb = self.act(sigma_emb + self.net(sigma_emb))
        return self.to_out(sigma_emb)


class TinyContentEncoder(nn.Module):
    def __init__(
            self,
            in_channels,
            out_channels=None,
            eps=1e-6,
            activation_factory: Callable[[], nn.Module] = _make_activation
    ):
        super().__init__()
        out_channels = out_channels if out_channels is not None else min(64, max(16, in_channels // 4))
        self.feat_channels = out_channels
        self.out_channels = out_channels * 2
        self.eps = eps
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            activation_factory(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, groups=out_channels, bias=False),
            activation_factory(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.net(x)
        feat_mean = feat.mean(dim=(2, 3))
        feat_std = feat.std(dim=(2, 3), unbiased=False) + self.eps
        return torch.cat([feat_mean, feat_std], dim=1)


class ContentAwareModulator(nn.Module):
    def __init__(self,
                 in_channels,
                 sigma_emb_dim,
                 out_channels,
                 hidden_dim=None,
                 eps=1e-6,
                 activation_factory: Callable[[], nn.Module] = _make_activation):
        super().__init__()
        self.hidden_dim = hidden_dim if hidden_dim is not None else max(64, in_channels // 4)
        self.eps = eps
        self.content_encoder = TinyContentEncoder(in_channels, activation_factory=activation_factory)
        content_dim = in_channels * 2 + self.content_encoder.out_channels
        self.to_q = nn.Linear(sigma_emb_dim, self.hidden_dim, bias=False)
        self.to_k = nn.Linear(content_dim, self.hidden_dim, bias=False)
        self.to_v = nn.Linear(content_dim, self.hidden_dim, bias=False)
        self.mixer = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim, bias=False),
            activation_factory(),
            nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        )
        self.to_out = nn.Linear(self.hidden_dim, out_channels, bias=False)

        self._init_weights()

    def _init_weights(self):
        nn.init.zeros_(self.to_out.weight)

    def _compute_stats(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=(2, 3))
        std = x.std(dim=(2, 3), unbiased=False) + self.eps
        tiny_feat = self.content_encoder(x)
        # 均值/方差提供稳定全局统计，小卷积补充局部纹理信息。
        return torch.cat([mu, std, tiny_feat], dim=1)

    def forward(self, x: torch.Tensor, sigma_emb: torch.Tensor) -> torch.Tensor:
        stats = self._compute_stats(x)
        q = self.to_q(sigma_emb)
        k = self.to_k(stats)
        v = self.to_v(stats)

        attn = torch.sigmoid(q * k)
        x_hidden = v * attn
        x_mixed = x_hidden + self.mixer(x_hidden)
        return self.to_out(x_mixed)


class CondConvRouter(nn.Module):
    def __init__(self,
                 channels,
                 sigma_emb_dim,
                 num_experts=4,
                 hidden_dim=64,
                 activation_factory: Callable[[], nn.Module] = _make_activation):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.modulator = ContentAwareModulator(
            in_channels=channels,
            sigma_emb_dim=sigma_emb_dim,
            out_channels=num_experts,
            hidden_dim=hidden_dim,
            activation_factory=activation_factory
        )

    def forward(self, x: torch.Tensor, sigma_emb: torch.Tensor) -> torch.Tensor:
        return self.modulator(x, sigma_emb)


class SigmaCondConv2d(nn.Module):
    weight: torch.nn.Parameter
    bias: torch.nn.Parameter | None
    ortho_offdiag_mask: torch.Tensor

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 sigma_emb_dim: int,
                 kernel_size: int,
                 stride: int = 1,
                 padding: int = 0,
                 groups: int = 1,
                 bias: bool = False,
                 num_experts: int = 4,
                 router_temperature: float = 1.0,
                 collect_router_auxiliary_loss: bool = True,
                 activation_factory: Callable[[], nn.Module] = _make_activation):
        super().__init__()

        if groups <= 0:
            raise ValueError("groups must be positive.")
        if in_channels % groups != 0:
            raise ValueError("in_channels must be divisible by groups.")
        if out_channels % groups != 0:
            raise ValueError("out_channels must be divisible by groups.")
        if num_experts <= 0:
            raise ValueError("num_experts must be positive.")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.sigma_emb_dim = sigma_emb_dim
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.groups = groups
        self.num_experts = num_experts
        self.router_temperature = router_temperature
        self.collect_router_auxiliary_loss = collect_router_auxiliary_loss

        if self.router_temperature <= 0:
            raise ValueError("router_temperature must be positive.")

        self.weight = nn.Parameter(
            torch.randn(num_experts, out_channels, in_channels // groups, self.kernel_size, self.kernel_size)
        )

        self.register_parameter('bias', None)

        self.router = CondConvRouter(
            in_channels,
            sigma_emb_dim,
            num_experts,
            activation_factory=activation_factory
        )
        ortho_mask = torch.ones(num_experts, num_experts) - torch.eye(num_experts)
        self.register_buffer("ortho_offdiag_mask", ortho_mask)
        self._last_routing_weights: torch.Tensor | None = None

        self._init_weights()

    def _init_weights(self):
        fan_in = (self.in_channels // self.groups) * (self.kernel_size ** 2)

        std = math.sqrt(2.0 / fan_in)

        nn.init.normal_(self.weight, mean=0.0, std=std)

    def get_ortho_loss(self):
        w = self.weight
        n_exp, out_c = w.shape[:2]

        # 逐输出通道约束专家方向不同，只惩罚专家间的非对角相似度。
        w_per_channel = w.permute(1, 0, 2, 3, 4).reshape(out_c, n_exp, -1)
        w_norm = F.normalize(w_per_channel, p=2, dim=2, eps=1e-6)
        gram = torch.bmm(w_norm, w_norm.transpose(1, 2).contiguous())
        offdiag_mask = self.ortho_offdiag_mask.to(dtype=gram.dtype, device=gram.device)
        off_diag = gram * offdiag_mask
        offdiag_count = offdiag_mask.sum().clamp_min(1.0)

        return off_diag.square().sum(dim=(1, 2)).div(offdiag_count).mean()

    def set_router_auxiliary_loss_enabled(self, enabled: bool):
        self.collect_router_auxiliary_loss = bool(enabled)
        if not self.collect_router_auxiliary_loss:
            self._last_routing_weights = None

    def get_router_loss(self, balance_weight=1e-6, entropy_weight=0.0):
        routing_weights = self._last_routing_weights
        if routing_weights is None:
            return None

        loss = routing_weights.new_zeros(())

        if balance_weight > 0:
            avg_prob = routing_weights.mean(dim=0)
            target = torch.full_like(avg_prob, 1.0 / self.num_experts)
            loss = loss + balance_weight * F.mse_loss(avg_prob, target)

        if entropy_weight > 0:
            probs = routing_weights.clamp_min(1e-8)
            entropy = -(probs * probs.log()).sum(dim=1).mean()
            loss = loss + entropy_weight * (math.log(self.num_experts) - entropy)

        return loss

    def forward(self, x: torch.Tensor, sigma_emb: torch.Tensor) -> torch.Tensor:
        routing_logits = self.router(x, sigma_emb)
        routing_weights = F.softmax(routing_logits / self.router_temperature, dim=1)
        if self.training and self.collect_router_auxiliary_loss:
            self._last_routing_weights = routing_weights
        else:
            self._last_routing_weights = None

        out = None
        for expert_idx in range(self.num_experts):
            expert_bias = self.bias[expert_idx] if self.bias is not None else None
            expert_out = F.conv2d(
                x,
                self.weight[expert_idx],
                expert_bias,
                stride=self.stride,
                padding=self.padding,
                dilation=1,
                groups=self.groups
            )
            expert_out = expert_out * routing_weights[:, expert_idx].view(-1, 1, 1, 1)
            out = expert_out if out is None else out + expert_out

        if out is None:
            raise RuntimeError("SigmaCondConv2d requires at least one expert.")
        return out


class RMSNorm(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.dim = channels
        self.scale = nn.Parameter(torch.ones(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm_x * self.scale


class SelfAttention(nn.Module):
    def __init__(self,
                 channels: int,
                 num_heads: int,
                 rope: RoPE2D,
                 use_qk_norm: bool = True):
        super().__init__()
        self.num_heads = num_heads
        head_dim = rope.dim
        self.head_dim = head_dim
        inner_dim = num_heads * head_dim

        self.to_qkv = nn.Linear(channels, inner_dim * 3, bias=False)
        self.to_out = nn.Linear(inner_dim, channels, bias=False)
        self.q_norm = RMSNorm(head_dim) if use_qk_norm else None
        self.k_norm = RMSNorm(head_dim) if use_qk_norm else None

        self.rope = rope

    def forward(self,
                x: torch.Tensor,
                height: int | None = None,
                width: int | None = None) -> torch.Tensor:
        B, N, C = x.shape

        if height is None or width is None:
            side = int(math.sqrt(N))
            if side * side != N:
                raise ValueError("SelfAttention needs height and width for non-square sequences.")
            height = width = side

        if N != height * width:
            raise ValueError(f"SelfAttention got N={N}, but height*width={height * width}.")

        qkv = self.to_qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        k = k.view(B, N, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        v = v.view(B, N, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k = self.rope(q, k, height=height, width=width)

        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(B, N, -1)
        return self.to_out(out)


class CrossAttention(nn.Module):
    def __init__(self,
                 channels: int,
                 num_heads: int,
                 rope: RoPE2D,
                 use_qk_norm: bool = True):
        super().__init__()
        self.num_heads = num_heads
        head_dim = rope.dim
        self.head_dim = head_dim
        inner_dim = num_heads * head_dim

        self.to_q = nn.Linear(channels, inner_dim, bias=False)
        self.to_k = nn.Linear(channels, inner_dim, bias=False)
        self.to_v = nn.Linear(channels, inner_dim, bias=False)
        self.to_out = nn.Linear(inner_dim, channels, bias=False)
        self.q_norm = RMSNorm(head_dim) if use_qk_norm else None
        self.k_norm = RMSNorm(head_dim) if use_qk_norm else None

        self.rope = rope
        self._init_weights()

    def _init_weights(self):
        nn.init.zeros_(self.to_out.weight)

    def forward(self,
                query: torch.Tensor,
                context: torch.Tensor,
                height: int | None = None,
                width: int | None = None) -> torch.Tensor:
        B, Nq, _ = query.shape
        _, Nk, _ = context.shape

        if height is None or width is None:
            side = int(math.sqrt(Nq))
            if side * side != Nq:
                raise ValueError("CrossAttention needs height and width for non-square sequences.")
            height = width = side

        if Nq != height * width or Nk != height * width:
            raise ValueError(
                f"CrossAttention got Nq={Nq}, Nk={Nk}, but height*width={height * width}."
            )

        q = self.to_q(query)
        k = self.to_k(context)
        v = self.to_v(context)

        q = q.view(B, Nq, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        k = k.view(B, Nk, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        v = v.view(B, Nk, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k = self.rope(q, k, height=height, width=width)

        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(B, Nq, -1)
        return self.to_out(out)


class SigmaFiLMSwiGLU(nn.Module):
    def __init__(self,
                 channels: int,
                 inner_channels: int,
                 sigma_emb_dim: int,
                 activation_factory: Callable[[], nn.Module] = _make_activation):
        super().__init__()
        self.w_gate = nn.Linear(channels, inner_channels, bias=False)
        self.w_val = nn.Linear(channels, inner_channels, bias=False)
        self.sigma_mod = Modulator(sigma_emb_dim, 2 * inner_channels, activation_factory=activation_factory)
        self.w_out = nn.Linear(inner_channels, channels, bias=False)

        self.act = activation_factory()

    def forward(self, x: torch.Tensor, sigma_emb: torch.Tensor) -> torch.Tensor:
        c_gate = self.w_gate(x)
        val = self.w_val(x)
        gate_scale, val_scale = self.sigma_mod(sigma_emb).unsqueeze(1).chunk(2, dim=-1)
        gate = self.act(c_gate * (1 + gate_scale))
        val = val * (1 + val_scale)
        out = self.w_out(gate * val)
        return out


class DualPathBlock(nn.Module):
    def __init__(self,
                 in_channels: int,
                 res_channels: int,
                 dense_inc: int,
                 groups: int,
                 factory: Factory,
                 dual_path_expansion_ratio: int = 4, ):
        super().__init__()
        if groups <= 0:
            raise ValueError("groups must be positive.")
        if res_channels % groups != 0:
            raise ValueError(f"res_channels:{res_channels} must be divisible by groups:{groups}.")
        self.res_channels = res_channels
        self.conv1 = factory.get_conv(in_channels=in_channels,
                                      out_channels=res_channels,
                                      kernel_size=1,
                                      bias=False,
                                      role="dual_path_input")

        self.conv2 = factory.get_conv(in_channels=res_channels,
                                      out_channels=res_channels,
                                      kernel_size=7,
                                      padding=3,
                                      groups=groups,
                                      bias=False,
                                      role="dual_path_spatial")

        mid_channels = res_channels * dual_path_expansion_ratio
        self.conv3_up = factory.get_conv(in_channels=res_channels,
                                         out_channels=mid_channels * 2,
                                         kernel_size=1,
                                         bias=False,
                                         role="dual_path_expand")
        self.sigma_scale = Modulator(factory.sigma_emb_dim, mid_channels, activation_factory=factory.get_act)

        self.act = factory.get_act()

        self.conv3_res = factory.get_conv(in_channels=mid_channels,
                                          out_channels=res_channels,
                                          kernel_size=1,
                                          bias=False,
                                          role="dual_path_residual")
        self.conv3_dense = factory.get_conv(in_channels=mid_channels,
                                            out_channels=dense_inc,
                                            kernel_size=1,
                                            bias=False,
                                            role="dual_path_dense")

        self.gamma_res = nn.Parameter(1e-6 * torch.ones(res_channels), requires_grad=True)

        self.gamma_dense = nn.Parameter(1e-2 * torch.ones(dense_inc), requires_grad=True)
        self.mp_residual = factory.mp_residual

    def forward(self, x, sigma_emb) -> torch.Tensor:
        def main_path(x_in: torch.Tensor, sigma_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            out = self.conv1(x_in, sigma_emb)
            out = self.conv2(out, sigma_emb)
            out = self.conv3_up(out, sigma_emb)
            gate, val = out.chunk(2, dim=1)
            out = self.act(gate) * val
            out = out * (1 + self.sigma_scale(sigma_emb).view(sigma_emb.shape[0], -1, 1, 1))
            out_res = self.conv3_res(out, sigma_emb)
            out_dense = self.conv3_dense(out, sigma_emb)
            return out_res, out_dense

        new_res, new_dense = main_path(x, sigma_emb)

        prev_res = x[:, :self.res_channels, :, :]
        prev_dense = x[:, self.res_channels:, :, :]
        residual = _mp_residual_add(
            prev_res,
            new_res,
            self.gamma_res.view(1, -1, 1, 1),
            self.mp_residual
        )
        if prev_dense.size(1) > 0:
            dense = torch.cat((prev_dense, new_dense * self.gamma_dense.view(1, -1, 1, 1)), dim=1)
        else:
            dense = new_dense * self.gamma_dense.view(1, -1, 1, 1)

        return torch.cat((residual, dense), dim=1)


class DualPathStage(nn.Module):
    def __init__(self,
                 in_channels: int,
                 res_channels: int,
                 num_blocks: int,
                 dense_inc: int,
                 groups: int,
                 factory: Factory,
                 gradient_checkpointing: bool = False,
                 dual_path_expansion_ratio: int = 4):
        super().__init__()

        initial_dense = in_channels - res_channels
        if initial_dense < 0:
            raise ValueError("res_channels cannot be greater than in_channels.")
        self.gradient_checkpointing = bool(gradient_checkpointing)

        current_channels = in_channels

        self.blocks = nn.ModuleList()

        for _ in range(num_blocks):
            block = DualPathBlock(
                in_channels=current_channels,
                res_channels=res_channels,
                dense_inc=dense_inc,
                groups=groups,
                factory=factory,
                dual_path_expansion_ratio=dual_path_expansion_ratio
            )
            self.blocks.append(block)
            current_channels += dense_inc

        self.out_channels = current_channels

    def forward(self, x: torch.Tensor, sigma_emb: torch.Tensor) -> torch.Tensor:
        def main_path(x_in: torch.Tensor, sigma_emb_in: torch.Tensor) -> torch.Tensor:

            for block in self.blocks:
                x_in = block(x_in, sigma_emb_in)
            return x_in

        if self.training and self.gradient_checkpointing:
            return checkpoint(main_path, x, sigma_emb, use_reentrant=False)
        else:
            return main_path(x, sigma_emb)


class DownsampleLayer(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 dense_inc: int,
                 factory: Factory, ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.dense_inc = dense_inc

        self.conv = factory.get_conv(
            in_channels=in_channels,
            out_channels=out_channels + dense_inc,
            kernel_size=2,
            stride=2,
            padding=0,
            groups=1,
            bias=False,
            role="downsample"
        )

    def forward(self, x: torch.Tensor, sigma_emb: torch.Tensor) -> torch.Tensor:
        return self.conv(x, sigma_emb)


class PixelShuffleUpsampleLayer(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 dense_inc: int,
                 factory: Factory, ):
        super().__init__()
        target_out = out_channels + dense_inc
        expansion = 4

        inner_out = target_out * expansion

        self.conv = factory.get_conv(
            in_channels=in_channels,
            out_channels=inner_out,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=1,
            bias=False,
            role="upsample"
        )

        self.pixel_shuffle = nn.PixelShuffle(upscale_factor=2)
        self._init_weights()

    def _init_weights(self):
        weight = self.conv.weight
        if weight.ndim == 5:
            for expert_weight in weight:
                self._icnr_init(expert_weight, scale=2)
        elif weight.ndim == 4:
            self._icnr_init(weight, scale=2)
        else:
            raise ValueError(f"Expected 4D or 5D upsample conv weight, got shape {tuple(weight.shape)}.")

    def _icnr_init(self, tensor, scale=2):
        out_c, in_c, k, k = tensor.shape

        if out_c % (scale ** 2) != 0:
            raise ValueError(f"out_c % (scale ** 2) should be 0, now is {out_c % (scale ** 2)}")

        new_out_c = out_c // (scale ** 2)
        kernel = torch.randn(new_out_c, in_c, k, k) * 0.1
        kernel = kernel.repeat_interleave(scale ** 2, dim=0)

        with torch.no_grad():
            tensor.copy_(kernel)

    def forward(self, x, sigma_emb) -> torch.Tensor:
        x = self.conv(x, sigma_emb)
        x = self.pixel_shuffle(x)
        return x


class FeatureFusionBlock(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 factory: Factory, ):
        super().__init__()
        self.conv = factory.get_conv(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            groups=1,
            bias=False,
            role="fusion"
        )
        self.act = factory.get_act()

    def forward(self, x: torch.Tensor, sigma_emb: torch.Tensor) -> torch.Tensor:
        x = self.conv(x, sigma_emb)
        return self.act(x)


class TransformerBlock(nn.Module):
    def __init__(self,
                 channels: int,
                 factory: Factory,
                 num_heads: int = 8,
                 ffn_mult: float = 4.0, ):
        super().__init__()
        self.num_heads = num_heads

        self.rms1 = factory.get_rms(channels=channels)

        self.attn = factory.get_selfattn(channels=channels, num_heads=num_heads)
        self.attn_scale = nn.Parameter(1e-2 * torch.ones(channels), requires_grad=True)
        self.attn_sigma_scale = Modulator(factory.sigma_emb_dim, channels, activation_factory=factory.get_act)

        self.rms2 = factory.get_rms(channels=channels)

        inner_channels = max(1, int(channels * ffn_mult))
        self.ffn = factory.get_swiglu(channels=channels, inner_channels=inner_channels)
        self.ffn_scale = nn.Parameter(1e-2 * torch.ones(channels), requires_grad=True)
        self.mp_residual = factory.mp_residual

    def forward(self,
                x: torch.Tensor,
                sigma_emb: torch.Tensor,
                height: int | None = None,
                width: int | None = None) -> torch.Tensor:

        attn_out = self.attn(self.rms1(x), height=height, width=width)
        attn_out = attn_out * (1 + self.attn_sigma_scale(sigma_emb).unsqueeze(1))
        x = _mp_residual_add(
            x,
            attn_out,
            self.attn_scale.view(1, 1, -1),
            self.mp_residual
        )

        ffn_out = self.ffn(self.rms2(x), sigma_emb)
        x = _mp_residual_add(
            x,
            ffn_out,
            self.ffn_scale.view(1, 1, -1),
            self.mp_residual
        )
        return x


class SpatialTransformerStage(nn.Module):
    def __init__(self,
                 channels: int,
                 num_heads: int,
                 factory: Factory,
                 num_blocks: int = 1,
                 ffn_mult: float = 2.0,
                 gradient_checkpointing: bool = False):
        super().__init__()
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.blocks = nn.ModuleList([
            TransformerBlock(
                channels=channels,
                factory=factory,
                num_heads=num_heads,
                ffn_mult=ffn_mult
            )
            for _ in range(num_blocks)
        ])

    def forward(self, x: torch.Tensor, sigma_emb: torch.Tensor) -> torch.Tensor:
        if not self.blocks:
            return x

        def main_path(x_in: torch.Tensor, sigma_emb_in: torch.Tensor) -> torch.Tensor:
            B, C, H, W = x_in.shape
            tokens = x_in.flatten(2).transpose(1, 2).contiguous()
            for block in self.blocks:
                tokens = block(tokens, sigma_emb_in, height=H, width=W)
            return tokens.transpose(1, 2).reshape(B, C, H, W)

        if self.training and self.gradient_checkpointing:
            return checkpoint(main_path, x, sigma_emb, use_reentrant=False)
        return main_path(x, sigma_emb)


class SigmaIdentity(nn.Module):
    def forward(self, x: torch.Tensor, sigma_emb: torch.Tensor) -> torch.Tensor:
        return x


class AttentiveDualPathStage(nn.Module):
    def __init__(self,
                 in_channels: int,
                 res_channels: int,
                 num_blocks: int,
                 dense_inc: int,
                 groups: int,
                 factory: Factory,
                 attn_heads: int | None = None,
                 gradient_checkpointing: bool = False,
                 dual_path_expansion_ratio: int = 4,
                 stage_transformer_blocks: int = 1,
                 stage_transformer_ffn_mult: float = 2.0):
        super().__init__()
        self.stage = DualPathStage(
            in_channels=in_channels,
            res_channels=res_channels,
            num_blocks=num_blocks,
            dense_inc=dense_inc,
            groups=groups,
            factory=factory,
            gradient_checkpointing=gradient_checkpointing,
            dual_path_expansion_ratio=dual_path_expansion_ratio
        )
        self.out_channels = self.stage.out_channels
        self.attn = (
            SpatialTransformerStage(
                channels=self.out_channels,
                num_heads=attn_heads,
                factory=factory,
                num_blocks=stage_transformer_blocks,
                ffn_mult=stage_transformer_ffn_mult,
                gradient_checkpointing=gradient_checkpointing
            )
            if attn_heads is not None and stage_transformer_blocks > 0
            else SigmaIdentity()
        )

    def forward(self, x: torch.Tensor, sigma_emb: torch.Tensor) -> torch.Tensor:
        x = self.stage(x, sigma_emb)
        return self.attn(x, sigma_emb)


class CrossFusionBlock(nn.Module):
    def __init__(self,
                 channels: int,
                 num_heads: int,
                 factory: Factory):
        super().__init__()
        self.q_norm = factory.get_rms(channels=channels)
        self.kv_norm = factory.get_rms(channels=channels)
        self.cross_attn = factory.get_crossattn(channels=channels, num_heads=num_heads)
        self.gate = ContentAwareModulator(
            in_channels=channels,
            sigma_emb_dim=factory.sigma_emb_dim,
            out_channels=channels,
            hidden_dim=max(64, channels // 4),
            activation_factory=factory.get_act
        )
        self.layer_scale = nn.Parameter(1e-2 * torch.ones(channels), requires_grad=True)
        self.query_mix = nn.Parameter(torch.zeros(channels), requires_grad=True)
        self.mp_residual = factory.mp_residual

    def forward(self,
                cnn_tokens: torch.Tensor,
                state_tokens: torch.Tensor,
                sigma_emb: torch.Tensor,
                height: int,
                width: int) -> torch.Tensor:
        B, N, C = state_tokens.shape
        query_tokens = cnn_tokens + self.query_mix.view(1, 1, C) * (state_tokens - cnn_tokens)
        query_map = query_tokens.transpose(1, 2).reshape(B, C, height, width)
        cross_tokens = self.cross_attn(
            self.q_norm(query_tokens),
            self.kv_norm(state_tokens),
            height=height,
            width=width
        )

        cross_map = cross_tokens.transpose(1, 2).reshape(B, C, height, width)
        gate = 0.5 + 0.5 * torch.tanh(self.gate(query_map, sigma_emb))

        state_map = state_tokens.transpose(1, 2).reshape(B, C, height, width)
        state_map = _mp_residual_add(
            state_map,
            cross_map,
            gate.view(B, C, 1, 1) * self.layer_scale.view(1, C, 1, 1),
            self.mp_residual
        )
        return state_map.flatten(2).transpose(1, 2).contiguous()


class BottleneckTransformerStage(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 inner_channels: int,
                 num_layers: int,
                 num_heads: int,
                 factory: Factory,
                 gradient_checkpointing: bool = False,
                 ffn_mult: float = 4.0, ):
        super().__init__()
        self.gradient_checkpointing = bool(gradient_checkpointing)

        self.proj_in = factory.get_conv(
            in_channels=in_channels,
            out_channels=inner_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            groups=1,
            bias=False,
            role="bottleneck_proj"
        )

        self.layers = nn.ModuleList([
            TransformerBlock(
                channels=inner_channels,
                factory=factory,
                num_heads=num_heads,
                ffn_mult=ffn_mult
            )
            for _ in range(num_layers)
        ])

        self.cross_layers = nn.ModuleList([
            CrossFusionBlock(
                channels=inner_channels,
                num_heads=num_heads,
                factory=factory
            )
            for _ in range(num_layers)
        ])

        self.proj_out = factory.get_conv(
            in_channels=inner_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            groups=1,
            bias=False,
            role="bottleneck_proj"
        )

        self.trans_scale = nn.Parameter(1e-2 * torch.ones(inner_channels), requires_grad=True)
        self.mp_residual = factory.mp_residual

    def forward(self, x: torch.Tensor, sigma_emb: torch.Tensor) -> torch.Tensor:
        def main_path(x_in: torch.Tensor, sigma_emb_in: torch.Tensor) -> torch.Tensor:
            x_feat = self.proj_in(x_in, sigma_emb_in)
            B, C, H, W = x_feat.shape
            cnn_tokens = x_feat.flatten(2).transpose(1, 2).contiguous()
            state_tokens = cnn_tokens

            for layer, cross_layer in zip(self.layers, self.cross_layers, strict=False):
                state_tokens = layer(state_tokens, sigma_emb_in, height=H, width=W)
                state_tokens = cross_layer(
                    cnn_tokens=cnn_tokens,
                    state_tokens=state_tokens,
                    sigma_emb=sigma_emb_in,
                    height=H,
                    width=W
                )

            out = state_tokens.transpose(1, 2).reshape(B, C, H, W)
            out = _mp_residual_add(
                x_feat,
                out - x_feat,
                self.trans_scale.view(1, C, 1, 1),
                self.mp_residual
            )
            out = self.proj_out(out, sigma_emb_in)

            return out

        if self.training and self.gradient_checkpointing:
            return checkpoint(main_path, x, sigma_emb, use_reentrant=False)
        else:
            return main_path(x, sigma_emb)


class Stem(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 factory: Factory, ):
        super().__init__()

        if in_channels != 3:
            raise ValueError("in_channels should be 3.")

        self.conv = factory.get_conv(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=1,
            bias=False,
            role="stem"
        )

    def forward(self, x: torch.Tensor, sigma_emb: torch.Tensor) -> torch.Tensor:
        return self.conv(x, sigma_emb)


class SigmaToRGB(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 factory: Factory, ):
        super().__init__()
        if out_channels != 3:
            raise ValueError("out_channels should be 3.")
        self.conv = factory.get_conv(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=1,
            bias=False,
            role="final"
        )

    def forward(self, x: torch.Tensor, sigma_emb: torch.Tensor):
        return self.conv(x, sigma_emb)


class DiffusionTransUNet(nn.Module):
    def __init__(self,
                 in_channels=3,
                 out_channels=3,
                 config: TransUNetConfig | None = None):
        super().__init__()
        self.config = config or TransUNetConfig()
        self._validate_config()
        self.sigma_emb_dim = self.config.sigma_emb_dim

        c = self.config
        rope_size = c.rope_max_size if c.rope_max_size is not None else c.image_size
        rope_height, rope_width = _to_2tuple(rope_size, "rope_max_size" if c.rope_max_size is not None else "image_size")

        factory = Factory(
            sigma_emb_dim=c.sigma_emb_dim,
            convolution_kernel_group=c.num_experts,
            attn_head_dim=c.attn_head_dim,
            rope_height=rope_height,
            rope_width=rope_width,
            rope_base=c.rope_base,
            router_temperature=c.router_temperature,
            collect_router_auxiliary_loss=c.collect_router_auxiliary_loss,
            sigma_cond_conv_roles=c.sigma_cond_conv_roles,
            use_qk_norm=c.use_qk_norm,
            mp_residual=c.mp_residual
        )
        self.sigma_embedding = factory.get_sigma_embedding(
            hidden_dim=c.sigma_hidden_dim,
            num_layers=c.sigma_layers,
            fourier_scale=c.sigma_fourier_scale
        )

        self.stem = Stem(in_channels=in_channels, out_channels=c.stem_channels, factory=factory)

        num_stages = len(c.encoder_channels)
        decoder_channels = c.decoder_channels or tuple(reversed(c.encoder_channels))

        self.encoder_stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        self.skip_channels: list[int] = []

        current_channels = c.stem_channels
        for level, (res_channels, num_blocks) in enumerate(zip(c.encoder_channels, c.encoder_blocks, strict=False)):
            attn_heads = c.encoder_attn_heads if level in c.encoder_attn_levels else None
            stage = AttentiveDualPathStage(
                in_channels=current_channels,
                res_channels=res_channels,
                num_blocks=num_blocks,
                dense_inc=c.dense_inc,
                groups=c.groups,
                factory=factory,
                attn_heads=attn_heads,
                gradient_checkpointing=c.gradient_checkpointing,
                dual_path_expansion_ratio=c.dual_path_expansion_ratio,
                stage_transformer_blocks=c.stage_transformer_blocks,
                stage_transformer_ffn_mult=c.stage_transformer_ffn_mult
            )
            self.encoder_stages.append(stage)
            current_channels = stage.out_channels
            self.skip_channels.append(current_channels)

            down_out_channels = c.encoder_channels[level + 1] if level < num_stages - 1 else c.bottleneck_channels
            self.downsamples.append(
                DownsampleLayer(current_channels, down_out_channels, dense_inc=0, factory=factory)
            )
            current_channels = down_out_channels

        self.bot_stage = BottleneckTransformerStage(
            in_channels=c.bottleneck_channels,
            out_channels=c.bottleneck_channels,
            inner_channels=c.bottleneck_inner_channels,
            num_layers=c.bottleneck_layers,
            num_heads=c.bottleneck_heads,
            factory=factory,
            gradient_checkpointing=c.gradient_checkpointing,
            ffn_mult=c.bottleneck_ffn_mult
        )

        self.upsamples = nn.ModuleList()
        self.fusions = nn.ModuleList()
        self.decoder_stages = nn.ModuleList()

        current_channels = c.bottleneck_channels
        for level, (skip_channels, res_channels, num_blocks) in enumerate(
                zip(reversed(self.skip_channels), decoder_channels, c.decoder_blocks, strict=False)
        ):
            self.upsamples.append(
                PixelShuffleUpsampleLayer(current_channels, res_channels, dense_inc=0, factory=factory)
            )
            self.fusions.append(
                FeatureFusionBlock(res_channels + skip_channels, res_channels, factory=factory)
            )

            attn_heads = c.decoder_attn_heads if level in c.decoder_attn_levels else None
            stage = AttentiveDualPathStage(
                in_channels=res_channels,
                res_channels=res_channels,
                num_blocks=num_blocks,
                dense_inc=c.dense_inc,
                groups=c.groups,
                factory=factory,
                attn_heads=attn_heads,
                gradient_checkpointing=c.gradient_checkpointing,
                dual_path_expansion_ratio=c.dual_path_expansion_ratio,
                stage_transformer_blocks=c.stage_transformer_blocks,
                stage_transformer_ffn_mult=c.stage_transformer_ffn_mult
            )
            self.decoder_stages.append(stage)
            current_channels = stage.out_channels

        self.final = SigmaToRGB(in_channels=current_channels, out_channels=out_channels, factory=factory)

        # 在初始化时缓存所有 CondConv 层，避免每次计算 loss 时遍历整个网络
        self.cond_conv_layers = [
            m for m in self.modules() if isinstance(m, SigmaCondConv2d)
        ]

    def _validate_config(self):
        c = self.config
        num_stages = len(c.encoder_channels)
        if num_stages == 0:
            raise ValueError("encoder_channels must contain at least one stage.")
        if len(c.encoder_blocks) != num_stages:
            raise ValueError("encoder_blocks must have the same length as encoder_channels.")
        if len(c.decoder_blocks) != num_stages:
            raise ValueError("decoder_blocks must have the same length as encoder_channels.")
        if c.decoder_channels is not None and len(c.decoder_channels) != num_stages:
            raise ValueError("decoder_channels must be None or have the same length as encoder_channels.")
        if c.attn_head_dim <= 0:
            raise ValueError("attn_head_dim must be positive.")
        if c.attn_head_dim % 4 != 0:
            raise ValueError("attn_head_dim must be divisible by 4 for RoPE2D.")
        if c.router_temperature <= 0:
            raise ValueError("router_temperature must be positive.")
        if c.sigma_fourier_scale <= 0:
            raise ValueError("sigma_fourier_scale must be positive.")
        if c.bottleneck_ffn_mult <= 0:
            raise ValueError("bottleneck_ffn_mult must be positive.")
        if not isinstance(c.stage_transformer_blocks, int) or isinstance(c.stage_transformer_blocks, bool):
            raise ValueError("stage_transformer_blocks must be an integer.")
        if c.stage_transformer_blocks < 0:
            raise ValueError("stage_transformer_blocks must be non-negative.")
        if c.stage_transformer_ffn_mult <= 0:
            raise ValueError("stage_transformer_ffn_mult must be positive.")
        if not isinstance(c.dual_path_expansion_ratio, int) or isinstance(c.dual_path_expansion_ratio, bool):
            raise ValueError("dual_path_expansion_ratio must be an integer.")
        if c.dual_path_expansion_ratio <= 0:
            raise ValueError("dual_path_expansion_ratio must be positive.")
        if c.ortho_weight < 0:
            raise ValueError("ortho_weight must be non-negative.")
        if c.router_balance_weight < 0 or c.router_entropy_weight < 0:
            raise ValueError("router auxiliary weights must be non-negative.")

        image_height, image_width = _to_2tuple(c.image_size, "image_size")
        down_factor = 2 ** num_stages
        if image_height % down_factor != 0 or image_width % down_factor != 0:
            raise ValueError(f"image_size must be divisible by {down_factor}, got {(image_height, image_width)}.")

        self._validate_attention_levels(c.encoder_attn_levels, num_stages, "encoder_attn_levels")
        self._validate_attention_levels(c.decoder_attn_levels, num_stages, "decoder_attn_levels")

        decoder_channels = c.decoder_channels or tuple(reversed(c.encoder_channels))
        self._validate_attention_width(
            channels=c.bottleneck_inner_channels,
            num_heads=c.bottleneck_heads,
            head_dim=c.attn_head_dim,
            name="bottleneck attention"
        )

        current_channels = c.stem_channels
        for level, num_blocks in enumerate(c.encoder_blocks):
            attn_channels = current_channels + num_blocks * c.dense_inc
            if level in c.encoder_attn_levels:
                self._validate_attention_width(
                    channels=attn_channels,
                    num_heads=c.encoder_attn_heads,
                    head_dim=c.attn_head_dim,
                    name=f"encoder attention level {level}"
                )
            current_channels = c.encoder_channels[level + 1] if level < num_stages - 1 else c.bottleneck_channels

        for level, (res_channels, num_blocks) in enumerate(zip(decoder_channels, c.decoder_blocks, strict=False)):
            if level not in c.decoder_attn_levels:
                continue
            self._validate_attention_width(
                channels=res_channels + num_blocks * c.dense_inc,
                num_heads=c.decoder_attn_heads,
                head_dim=c.attn_head_dim,
                name=f"decoder attention level {level}"
            )

        stage_channels = list(c.encoder_channels)
        if c.decoder_channels is not None:
            stage_channels.extend(c.decoder_channels)
        stage_channels.append(c.bottleneck_channels)
        for channels in stage_channels:
            if channels % c.groups != 0:
                raise ValueError(f"stage channel {channels} must be divisible by groups={c.groups}.")
        if c.stem_channels < c.encoder_channels[0]:
            raise ValueError("stem_channels must be >= the first encoder channel.")

    @staticmethod
    def _validate_attention_levels(levels: tuple[int, ...], num_stages: int, name: str):
        invalid_levels = [level for level in levels if level < 0 or level >= num_stages]
        if invalid_levels:
            raise ValueError(f"{name} contains invalid levels {invalid_levels}; valid range is [0, {num_stages - 1}].")

    @staticmethod
    def _validate_attention_width(channels: int, num_heads: int, head_dim: int, name: str):
        if num_heads <= 0:
            raise ValueError(f"{name} num_heads must be positive, got {num_heads}.")
        expected_heads, remainder = divmod(channels, head_dim)
        if remainder != 0:
            raise ValueError(
                f"{name} channels must be divisible by attn_head_dim; "
                f"got channels={channels}, attn_head_dim={head_dim}, remainder={remainder}."
            )
        if num_heads != expected_heads:
            raise ValueError(
                f"{name} expects num_heads * attn_head_dim == channels; "
                f"got {num_heads} * {head_dim} = {num_heads * head_dim}, channels={channels}. "
                f"Set num_heads to {expected_heads} for attn_head_dim={head_dim}."
            )

    def forward(self, x, sigma):
        sigma_emb = self.sigma_embedding(sigma)
        x = self.stem(x, sigma_emb)

        skips = []
        for stage, downsample in zip(self.encoder_stages, self.downsamples, strict=False):
            x = stage(x, sigma_emb)
            skips.append(x)
            x = downsample(x, sigma_emb)

        x = self.bot_stage(x, sigma_emb)

        for upsample, fusion, stage, skip in zip(
                self.upsamples,
                self.fusions,
                self.decoder_stages,
                reversed(skips), strict=False
        ):
            x = upsample(x, sigma_emb)
            x = torch.cat([x, skip], dim=1)
            x = fusion(x, sigma_emb)
            x = stage(x, sigma_emb)

        return self.final(x, sigma_emb)

    def set_router_auxiliary_loss_enabled(self, enabled: bool):
        enabled = bool(enabled)
        self.config.collect_router_auxiliary_loss = enabled
        for module in self.cond_conv_layers:
            module.set_router_auxiliary_loss_enabled(enabled)

    def get_ortho_auxiliary_loss(self, ortho_weight=None):
        ortho_weight = self.config.ortho_weight if ortho_weight is None else ortho_weight
        if ortho_weight <= 0:
            return next(self.parameters()).new_zeros(())

        if not self.cond_conv_layers:
            return next(self.parameters()).new_zeros(())

        ortho_loss_total = next(self.parameters()).new_zeros(())
        for module in self.cond_conv_layers:
            ortho_loss_total += module.get_ortho_loss()

        return ortho_weight * ortho_loss_total / len(self.cond_conv_layers)

    def get_router_auxiliary_loss(self, balance_weight=None, entropy_weight=None):
        c = self.config
        if not c.collect_router_auxiliary_loss:
            return next(self.parameters()).new_zeros(())

        balance_weight = c.router_balance_weight if balance_weight is None else balance_weight
        entropy_weight = c.router_entropy_weight if entropy_weight is None else entropy_weight

        if balance_weight <= 0 and entropy_weight <= 0:
            return next(self.parameters()).new_zeros(())

        router_loss_total = next(self.parameters()).new_zeros(())
        router_loss_count = 0
        for module in self.cond_conv_layers:
            router_loss = module.get_router_loss(
                balance_weight=balance_weight,
                entropy_weight=entropy_weight
            )
            if router_loss is not None:
                router_loss_total = router_loss_total + router_loss
                router_loss_count += 1

        if router_loss_count == 0:
            return router_loss_total

        return router_loss_total / router_loss_count
