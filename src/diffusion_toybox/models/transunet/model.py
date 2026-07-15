import torch
import torch.nn as nn

from src.diffusion_toybox.models.transunet.conditioning import (
    MOSAIC_2X2_TASK_ID,
    NUM_CONDITION_SLOTS,
    TextConditionEncoder,
)
from src.diffusion_toybox.models.transunet.config import TransUNetConfig, _to_2tuple
from src.diffusion_toybox.models.transunet.layers import Factory, SigmaCondConv2d
from src.diffusion_toybox.models.transunet.stages import (
    AttentiveDualPathStage,
    BottleneckTransformerStage,
    DownsampleLayer,
    FeatureFusionBlock,
    PixelShuffleUpsampleLayer,
    SigmaToRGB,
    Stem,
)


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
        self.text_conditioner = (
            TextConditionEncoder(
                max_length=c.text_max_length,
                dim=c.text_dim,
                num_layers=c.text_layers,
                num_heads=c.text_heads,
                ffn_mult=c.text_ffn_mult,
            )
            if c.conditioning_enabled
            else None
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
            text_context_dim=c.text_dim if c.conditioning_enabled else None,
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
        if c.dense_inc <= 0:
            raise ValueError("dense_inc must be positive.")
        if c.ortho_weight < 0:
            raise ValueError("ortho_weight must be non-negative.")
        if c.router_balance_weight < 0 or c.router_entropy_weight < 0:
            raise ValueError("router auxiliary weights must be non-negative.")
        if c.text_max_length < 4:
            raise ValueError("text_max_length must be at least 4.")
        if c.text_dim <= 0 or c.text_layers <= 0 or c.text_heads <= 0:
            raise ValueError("Text conditioning dimensions and layer counts must be positive.")
        if c.text_dim % c.text_heads != 0:
            raise ValueError("text_dim must be divisible by text_heads.")
        if c.text_ffn_mult <= 0:
            raise ValueError("text_ffn_mult must be positive.")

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

    def forward(
        self,
        x: torch.Tensor,
        sigma: torch.Tensor,
        token_ids: torch.Tensor | None = None,
        token_mask: torch.Tensor | None = None,
        task_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        sigma_emb = self.sigma_embedding(sigma)
        text_context = None
        text_context_mask = None
        if self.text_conditioner is not None:
            if token_ids is None and token_mask is None:
                token_ids = torch.zeros(
                    (x.shape[0], NUM_CONDITION_SLOTS, self.config.text_max_length),
                    device=x.device,
                    dtype=torch.long,
                )
                token_mask = torch.zeros_like(token_ids, dtype=torch.bool)
            elif token_ids is None or token_mask is None:
                raise ValueError("token_ids and token_mask must be provided together.")
            if task_ids is None:
                task_ids = torch.full(
                    (x.shape[0],),
                    MOSAIC_2X2_TASK_ID,
                    device=x.device,
                    dtype=torch.long,
                )
            text_context, text_context_mask = self.text_conditioner(
                token_ids.to(device=x.device),
                token_mask.to(device=x.device),
                task_ids.to(device=x.device),
            )
        elif token_ids is not None or token_mask is not None or task_ids is not None:
            raise ValueError("This model was created with conditioning disabled.")
        x = self.stem(x, sigma_emb)

        skips = []
        for stage, downsample in zip(self.encoder_stages, self.downsamples, strict=False):
            x = stage(x, sigma_emb)
            skips.append(x)
            x = downsample(x, sigma_emb)

        x = self.bot_stage(x, sigma_emb, text_context, text_context_mask, task_ids)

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
