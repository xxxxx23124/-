from __future__ import annotations

from copy import deepcopy
from typing import Any


CONFIG_FIELD_GROUPS: list[dict[str, Any]] = [
    {
        "key": "paths",
        "title": "路径",
        "description": "数据、输出目录、断点恢复和初始化权重。",
        "fields": [
            {"key": "data_root", "type": "string", "nullable": True, "label": "训练数据路径", "help": "HDF5 文件或图片目录。留空时由数据集模块自行处理。"},
            {"key": "output_dir", "type": "string", "label": "输出目录", "help": "samples、checkpoints、metrics 和本次配置快照都会写到这里。"},
            {"key": "resume", "type": "string", "nullable": True, "label": "恢复训练 checkpoint", "help": "完整恢复模型、优化器、EMA、scheduler 和 step。"},
            {"key": "init_from", "type": "string", "nullable": True, "label": "初始化模型权重", "help": "只加载模型权重，适合微调或换数据重新训练。"},
            {"key": "strict_init", "type": "boolean", "label": "严格加载 init_from", "help": "开启后要求 checkpoint 权重键完全匹配当前模型。"},
        ],
    },
    {
        "key": "data",
        "title": "数据和 Batch",
        "description": "训练分辨率、batch size、数据加载和数据增强。",
        "fields": [
            {"key": "image_size", "type": "integer", "label": "图片边长", "help": "训练时输入模型的正方形分辨率。"},
            {"key": "total_steps", "type": "integer", "label": "总 optimizer steps", "help": "训练会在达到这个 optimizer step 数后结束。"},
            {"key": "batch_size", "type": "integer", "label": "Batch size", "help": "每个 micro-batch 放进 GPU 的图片数，最直接影响显存。"},
            {"key": "gradient_accumulation_steps", "type": "integer", "label": "梯度累积", "help": "累积多少个 micro-batch 后执行一次 optimizer step。"},
            {"key": "num_workers", "type": "integer", "label": "DataLoader workers", "help": "后台读图和预处理进程数。"},
            {"key": "pin_memory", "type": "boolean", "label": "Pinned memory", "help": "CUDA 训练时通常可以加快 Host 到 GPU 的拷贝。"},
            {"key": "prefetch_factor", "type": "integer", "label": "Prefetch factor", "help": "每个 worker 预取多少个 batch。"},
            {"key": "random_horizontal_flip", "type": "boolean", "label": "随机水平翻转", "help": "数据增强开关。"},
            {"key": "random_geometric_augment", "type": "boolean", "label": "随机几何增强", "help": "随机旋转/翻转，让模型看到更多等价形态。"},
        ],
    },
    {
        "key": "optimizer",
        "title": "优化器和学习率",
        "description": "AdamW、warmup、余弦衰减和梯度裁剪。",
        "fields": [
            {"key": "lr", "type": "number", "label": "学习率", "help": "模型每次更新的步子大小。"},
            {"key": "min_lr_ratio", "type": "number", "label": "最低学习率比例", "help": "余弦衰减后最低学习率占初始学习率的比例。"},
            {"key": "warmup_steps", "type": "integer", "label": "Warmup steps", "help": "训练初期逐步升高学习率的 step 数。"},
            {"key": "weight_decay", "type": "number", "label": "Weight decay", "help": "AdamW 权重衰减。"},
            {"key": "adam_beta1", "type": "number", "label": "Adam beta1", "help": "AdamW 一阶动量参数。"},
            {"key": "adam_beta2", "type": "number", "label": "Adam beta2", "help": "AdamW 二阶动量参数。"},
            {"key": "adam_eps", "type": "number", "label": "Adam eps", "help": "AdamW 数值稳定项。"},
            {"key": "adamw_foreach", "type": "boolean", "nullable": True, "label": "AdamW foreach", "help": "是否强制使用 foreach 实现；null 表示交给 PyTorch 决定。"},
            {"key": "max_grad_norm", "type": "number", "nullable": True, "label": "最大梯度范数", "help": "梯度裁剪阈值；null 表示关闭裁剪。"},
        ],
    },
    {
        "key": "edm",
        "title": "EDM 噪声和采样",
        "description": "EDM 训练噪声分布、采样 schedule、EMA 和辅助 loss。",
        "fields": [
            {"key": "sigma_data", "type": "number", "label": "Sigma data", "help": "数据本身的典型幅度。"},
            {"key": "p_mean", "type": "number", "label": "p_mean", "help": "训练 sigma 采样的 log-normal 均值。"},
            {"key": "p_std", "type": "number", "label": "p_std", "help": "训练 sigma 采样的 log-normal 标准差。"},
            {"key": "sigma_min", "type": "number", "label": "Sigma min", "help": "最小噪声强度。"},
            {"key": "sigma_max", "type": "number", "label": "Sigma max", "help": "最大噪声强度。"},
            {"key": "rho", "type": "number", "label": "Rho", "help": "Karras sigma schedule 形状参数。"},
            {"key": "sample_num_steps", "type": "integer", "label": "采样步数", "help": "生成样本时的去噪步数。"},
            {"key": "s_churn", "type": "number", "label": "S churn", "help": "EDM 采样 stochastic churn 参数。"},
            {"key": "s_min", "type": "number", "label": "S min", "help": "启用 churn 的 sigma 下界。"},
            {"key": "s_max", "type": "number", "label": "S max", "help": "启用 churn 的 sigma 上界。"},
            {"key": "s_noise", "type": "number", "label": "S noise", "help": "churn 噪声倍率。"},
            {"key": "noise_conditioning", "type": "string", "label": "噪声条件形式", "help": "edm 表示 log(sigma)/4，sigma 表示直接传入 sigma。"},
            {"key": "clamp_training_sigmas", "type": "boolean", "label": "裁剪训练 sigma", "help": "把训练时采样的 sigma 限制在 sigma_min 和 sigma_max 内。"},
            {"key": "ema_decay", "type": "number", "nullable": True, "label": "EMA decay", "help": "EMA 权重衰减；null 表示关闭 EMA。"},
            {"key": "use_ortho_auxiliary_loss", "type": "boolean", "label": "Orthogonal auxiliary loss", "help": "鼓励 CondConv 多专家权重保持差异。"},
            {"key": "use_router_auxiliary_loss", "type": "boolean", "label": "Router auxiliary loss", "help": "收集路由器专家使用统计；更占显存。"},
            {"key": "image_key", "type": "string", "nullable": True, "label": "Batch image key", "help": "当 dataloader 返回 dict 时指定图像字段；null 表示自动取第一个 tensor。"},
            {"key": "non_blocking_to_device", "type": "boolean", "label": "Non-blocking device copy", "help": "CUDA 拷贝 batch 到设备时使用 non_blocking。"},
        ],
    },
    {
        "key": "model",
        "title": "模型结构",
        "description": "TransUNet、CondConv、多专家路由和 attention 结构。",
        "fields": [
            {"key": "sigma_emb_dim", "type": "integer", "label": "Sigma embedding dim", "help": "sigma 条件向量维度。"},
            {"key": "sigma_hidden_dim", "type": "integer", "label": "Sigma hidden dim", "help": "sigma MLP 隐藏层宽度。"},
            {"key": "sigma_layers", "type": "integer", "label": "Sigma layers", "help": "sigma MLP 层数。"},
            {"key": "sigma_fourier_scale", "type": "number", "label": "Sigma Fourier scale", "help": "Fourier sigma embedding 的频率缩放。"},
            {"key": "num_experts", "type": "integer", "label": "CondConv experts", "help": "每个条件卷积层的专家数量。"},
            {"key": "attn_head_dim", "type": "integer", "label": "Attention head dim", "help": "每个 attention head 的维度。"},
            {"key": "rope_base", "type": "number", "label": "RoPE base", "help": "二维 RoPE 位置编码 base。"},
            {"key": "rope_max_size", "type": "list", "nullable": True, "label": "RoPE 最大尺寸", "help": "null 表示跟随 image_size；也可写 [height, width]。"},
            {"key": "groups", "type": "integer", "label": "GroupNorm groups", "help": "RMS/group 相关通道分组数。"},
            {"key": "dense_inc", "type": "integer", "label": "Dense increment", "help": "DualPath 每个 block 增加的 dense 通道数。"},
            {"key": "dual_path_expansion_ratio", "type": "integer", "label": "DualPath expansion", "help": "DualPath 内部扩张比例。"},
            {"key": "stem_channels", "type": "integer", "label": "Stem channels", "help": "输入 stem 输出通道数。"},
            {"key": "encoder_channels", "type": "list", "label": "Encoder channels", "help": "各 encoder stage 的 residual 通道列表。"},
            {"key": "encoder_blocks", "type": "list", "label": "Encoder blocks", "help": "各 encoder stage 的 block 数。"},
            {"key": "decoder_blocks", "type": "list", "label": "Decoder blocks", "help": "各 decoder stage 的 block 数。"},
            {"key": "decoder_channels", "type": "list", "nullable": True, "label": "Decoder channels", "help": "各 decoder stage 通道；null 表示反转 encoder_channels。"},
            {"key": "bottleneck_channels", "type": "integer", "label": "Bottleneck channels", "help": "瓶颈层输入/输出通道数。"},
            {"key": "bottleneck_inner_channels", "type": "integer", "label": "Bottleneck inner channels", "help": "瓶颈 transformer 内部通道数。"},
            {"key": "bottleneck_layers", "type": "integer", "label": "Bottleneck layers", "help": "瓶颈 transformer 层数。"},
            {"key": "bottleneck_heads", "type": "integer", "label": "Bottleneck heads", "help": "瓶颈 attention head 数。"},
            {"key": "bottleneck_ffn_mult", "type": "number", "label": "Bottleneck FFN mult", "help": "瓶颈 FFN 扩张倍率。"},
            {"key": "encoder_attn_levels", "type": "list", "label": "Encoder attention levels", "help": "哪些 encoder stage 启用 attention。"},
            {"key": "decoder_attn_levels", "type": "list", "label": "Decoder attention levels", "help": "哪些 decoder stage 启用 attention。"},
            {"key": "encoder_attn_heads", "type": "integer", "label": "Encoder attention heads", "help": "encoder attention head 数。"},
            {"key": "decoder_attn_heads", "type": "integer", "label": "Decoder attention heads", "help": "decoder attention head 数。"},
            {"key": "ortho_weight", "type": "number", "label": "Ortho weight", "help": "orthogonal auxiliary loss 权重。"},
            {"key": "router_temperature", "type": "number", "label": "Router temperature", "help": "CondConv router softmax 温度。"},
            {"key": "router_balance_weight", "type": "number", "label": "Router balance weight", "help": "router 专家均衡 loss 权重。"},
            {"key": "router_entropy_weight", "type": "number", "label": "Router entropy weight", "help": "router entropy loss 权重。"},
            {"key": "sigma_cond_conv_roles", "type": "list", "label": "Sigma CondConv roles", "help": "哪些卷积角色使用 sigma-conditioned CondConv。"},
            {"key": "gradient_checkpointing", "type": "boolean", "label": "Activation checkpointing", "help": "重算中间激活以节省显存。"},
        ],
    },
    {
        "key": "runtime",
        "title": "运行时",
        "description": "设备、随机种子、TF32、channels-last 和 torch.compile。",
        "fields": [
            {"key": "allow_tf32", "type": "boolean", "label": "允许 TF32", "help": "NVIDIA GPU 上通常更快。"},
            {"key": "channels_last", "type": "boolean", "label": "Channels-last", "help": "使用对卷积更友好的内存布局。"},
            {"key": "torch_compile", "type": "boolean", "label": "torch.compile", "help": "在支持的平台编译 EDM denoiser。"},
            {"key": "compile_backend", "type": "string", "nullable": True, "label": "Compile backend", "help": "默认 inductor；null 表示交给 PyTorch。"},
            {"key": "compile_mode", "type": "string", "nullable": True, "label": "Compile mode", "help": "torch.compile mode，例如 default。"},
            {"key": "compile_fullgraph", "type": "boolean", "label": "Compile fullgraph", "help": "是否要求 fullgraph 编译。"},
            {"key": "compile_dynamic", "type": "boolean", "nullable": True, "label": "Compile dynamic", "help": "torch.compile dynamic 参数；null 表示默认。"},
            {"key": "compile_require_cuda", "type": "boolean", "label": "Compile 需要 CUDA", "help": "非 CUDA 时跳过 torch.compile。"},
            {"key": "compile_disable_on_windows", "type": "boolean", "label": "Windows 禁用 compile", "help": "Windows 上默认跳过 Inductor/Triton。"},
            {"key": "compile_suppress_errors", "type": "boolean", "label": "静默 compile 错误", "help": "Dynamo 错误时静默 fallback。"},
            {"key": "compile_fallback_to_eager", "type": "boolean", "label": "Compile 失败回退 eager", "help": "compile 初始化失败时继续 eager 训练。"},
            {"key": "compile_warn_on_skip", "type": "boolean", "label": "Compile 跳过时警告", "help": "跳过 compile 时输出 warning。"},
            {"key": "seed", "type": "integer", "label": "训练随机种子", "help": "控制训练随机性。"},
            {"key": "sample_seed", "type": "integer", "label": "采样随机种子", "help": "控制周期采样的随机 latents。"},
            {"key": "device", "type": "string", "label": "设备", "help": "auto、cuda、cpu 或 PyTorch 支持的设备字符串。"},
            {"key": "profile_timing", "type": "boolean", "label": "性能诊断", "help": "同步 CUDA 并记录数据/训练耗时。"},
        ],
    },
    {
        "key": "outputs",
        "title": "日志、采样和 Checkpoint",
        "description": "训练过程中的日志频率、采样频率和保存频率。",
        "fields": [
            {"key": "log_every", "type": "integer", "label": "日志间隔", "help": "每多少个 optimizer step 写一条 metrics.jsonl。"},
            {"key": "sample_every", "type": "integer", "label": "采样间隔", "help": "每多少个 optimizer step 保存一次 sample；0 表示关闭。"},
            {"key": "save_every", "type": "integer", "label": "Checkpoint 间隔", "help": "每多少个 optimizer step 保存一次 checkpoint；0 表示关闭。"},
            {"key": "sample_at_step_zero", "type": "boolean", "label": "Step 0 采样", "help": "训练前先保存一张随机初始化样本。"},
            {"key": "sample_batch_size", "type": "integer", "label": "采样 batch size", "help": "每次保存多少张样本。"},
            {"key": "sample_nrow", "type": "integer", "label": "采样网格列数", "help": "保存样本网格时每行图片数。"},
            {"key": "sample_use_ema", "type": "boolean", "label": "采样使用 EMA", "help": "生成样本时使用 EMA 权重。"},
            {"key": "save_at_end", "type": "boolean", "label": "结束时保存", "help": "训练完成后保存 latest 和 final checkpoint。"},
        ],
    },
]


def get_config_schema() -> dict[str, Any]:
    return {"groups": deepcopy(CONFIG_FIELD_GROUPS)}


def iter_field_keys() -> dict[str, str]:
    return {
        field["key"]: group["key"]
        for group in CONFIG_FIELD_GROUPS
        for field in group["fields"]
    }