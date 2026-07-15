import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from src.diffusion_toybox.models.transunet.conditioning import TextCrossAttention
from src.diffusion_toybox.models.transunet.layers import (
    ContentAwareModulator,
    Factory,
    Modulator,
    _mp_residual_add,
)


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
                 text_context_dim: int | None = None,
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

        self.text_cross_layers = nn.ModuleList([
            TextCrossAttention(
                query_dim=inner_channels,
                context_dim=text_context_dim,
                num_heads=num_heads,
            )
            for _ in range(num_layers)
        ]) if text_context_dim is not None else nn.ModuleList()
        self.text_cross_scales = nn.ParameterList([
            nn.Parameter(1.0e-2 * torch.ones(inner_channels))
            for _ in range(num_layers)
        ]) if text_context_dim is not None else nn.ParameterList()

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

    def forward(
        self,
        x: torch.Tensor,
        sigma_emb: torch.Tensor,
        text_context: torch.Tensor | None = None,
        text_context_mask: torch.Tensor | None = None,
        task_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        def main_path(
            x_in: torch.Tensor,
            sigma_emb_in: torch.Tensor,
            text_context_in: torch.Tensor | None,
            text_context_mask_in: torch.Tensor | None,
            task_ids_in: torch.Tensor | None,
        ) -> torch.Tensor:
            x_feat = self.proj_in(x_in, sigma_emb_in)
            B, C, H, W = x_feat.shape
            cnn_tokens = x_feat.flatten(2).transpose(1, 2).contiguous()
            state_tokens = cnn_tokens

            for layer_idx, (layer, cross_layer) in enumerate(zip(self.layers, self.cross_layers, strict=False)):
                state_tokens = layer(state_tokens, sigma_emb_in, height=H, width=W)
                state_tokens = cross_layer(
                    cnn_tokens=cnn_tokens,
                    state_tokens=state_tokens,
                    sigma_emb=sigma_emb_in,
                    height=H,
                    width=W
                )
                if text_context_in is not None:
                    if text_context_mask_in is None or task_ids_in is None:
                        raise ValueError("Text context mask and task_ids are required with text context.")
                    text_update = self.text_cross_layers[layer_idx](
                        state_tokens,
                        text_context_in,
                        text_context_mask_in,
                        task_ids_in,
                        height=H,
                        width=W,
                    )
                    state_tokens = _mp_residual_add(
                        state_tokens,
                        text_update,
                        self.text_cross_scales[layer_idx].view(1, 1, C),
                        self.mp_residual,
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
            if text_context is None:
                return checkpoint(
                    lambda x_in, sigma_in: main_path(x_in, sigma_in, None, None, None),
                    x,
                    sigma_emb,
                    use_reentrant=False,
                )
            if text_context_mask is None or task_ids is None:
                raise ValueError("Text context mask and task_ids are required with text context.")
            return checkpoint(
                main_path,
                x,
                sigma_emb,
                text_context,
                text_context_mask,
                task_ids,
                use_reentrant=False,
            )
        return main_path(x, sigma_emb, text_context, text_context_mask, task_ids)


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
