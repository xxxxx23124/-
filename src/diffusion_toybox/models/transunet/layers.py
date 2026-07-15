import math
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.diffusion_toybox.models.transunet.config import (
    _EDM_DEFAULTS,
    _MODEL_DEFAULTS,
    _default_rope_size,
    _tuple_default,
)


def _make_activation() -> nn.Module:
    return nn.SiLU()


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
