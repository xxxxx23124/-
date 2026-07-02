# DiffusionToybox

继承来自 https://github.com/xxxxx23124/collect.git 的 experiment/DDPM 的模型实践。

## EDM 训练与采样

`edm.py` 提供了一套面向 `model.py` 里的 `DiffusionTransUNet` 的 EDM 训练/采样工具。默认全精度单卡运行，不使用 AMP/autocast；默认启用 `get_ortho_auxiliary_loss()`，默认关闭比较吃显存的 router auxiliary loss。`torch.compile` 默认开启，但 Windows 主机默认跳过；建议在下面的 Linux/CUDA Docker 环境里使用。

训练数据建议提前归一化到 `[-1, 1]`。batch 可以是 image tensor、`(image, label)`，或包含 image tensor 的 dict。

```python
import torch
from torch.utils.data import DataLoader

from model import DiffusionTransUNet
from edm import EDMConfig, EDMTrainer, TorchCompileConfig, save_checkpoint

device = "cuda" if torch.cuda.is_available() else "cpu"
model = DiffusionTransUNet()
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, betas=(0.9, 0.999), weight_decay=0.0)

config = EDMConfig(
    gradient_accumulation_steps=4,
    max_grad_norm=1.0,
    ema_decay=0.999,
    num_steps=32,
    use_ortho_auxiliary_loss=True,
    use_router_auxiliary_loss=False,
    torch_compile=TorchCompileConfig(enabled=True),
)
trainer = EDMTrainer(model, optimizer, config, device=device)

dataloader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=4, pin_memory=True)
for epoch in range(num_epochs):
    logs = trainer.train_epoch(dataloader)
    print(epoch, logs)
    save_checkpoint("checkpoint.pt", model, optimizer, trainer)
```

采样默认使用 EMA 权重和 EDM/Karras Heun 采样器：

```python
samples = trainer.sample((16, 3, 128, 128), use_ema=True, clamp=True)
```

如果确实想打开 router auxiliary loss，可以显式开启：

```python
trainer.set_router_auxiliary_loss_enabled(True)
```

这会通过 `hasattr` 检查模型是否实现 `set_router_auxiliary_loss_enabled()` 和 `get_router_auxiliary_loss()`；默认保持关闭以节省显存。

`use_auxiliary_loss` 仍保留为向后兼容别名，但新代码建议使用 `use_ortho_auxiliary_loss`，日志键也会输出为 `ortho_auxiliary_loss`。

## 推荐训练入口

`train.py` 和 `main.py` 是面向实际实验的外层入口；`edm.py` 仍作为底层训练/采样库保留。新训练循环不调用 `train_epoch()`，而是围绕 `EDMTrainer.train_batch()` 按 optimizer step 编排，因此可以精确控制采样、保存和恢复训练：

- step 0 默认采样一次，方便观察随机初始化输出。
- 每 `--sample-every` 个 optimizer step 保存一次采样图，默认 1000。
- 每 `--save-every` 个 optimizer step 保存一次 checkpoint，默认 4000。
- `--resume` 完整恢复 model、optimizer、EMA、scheduler 和 step。
- `--init-from` 只加载模型权重，适合微调或重新开始优化器状态。

默认配置针对 30 万张 512x512 分形叶子图、训练时缩放到 128x128：

```bash
python main.py --data-root generated_fractals/images --output-dir runs/fractal_edm_128
```

关键默认值：

- `--batch-size 16 --grad-accum 8`，有效 batch size 为 128。
- AdamW：`lr=1e-4`、`betas=(0.9, 0.95)`、`weight_decay=1e-4`、`foreach=False`，尽量避免 foreach 额外占显存。
- scheduler：2000 step warmup + cosine decay，最低学习率为初始学习率的 0.1。
- EMA：`--ema-decay 0.999`，默认采样使用 EMA 权重。
- 默认开启 `channels_last`、TF32、Docker/Linux CUDA 下的 `torch.compile`；Windows 主机默认跳过 compile。`torch.compile` 默认不再静默 suppress Dynamo 错误，方便发现真实回退原因。
- 默认开启 orthogonal auxiliary loss，关闭更占显存的 router auxiliary loss。
- 默认关闭 activation checkpointing；如果显存不足，可以加 `--gradient-checkpointing`，但它会用 backward 重算换显存，训练会明显变慢。

如果显存足够，可以提高单次 batch，保持 `--grad-accum 8`：

```bash
python main.py --batch-size 24 --grad-accum 8
python main.py --batch-size 28 --grad-accum 8
```

如果 OOM，优先降低 `--batch-size`，不要优先降低 `--grad-accum`，这样有效 batch 仍可保持在 128-256 附近。训练 sigma 由 `edm_loss()` 对每张图独立采样；不建议让一个 effective batch 内所有样本共用同一个 sigma，独立 sigma 通常梯度方差更低、覆盖噪声等级更充分。

## torch.compile

`EDMConfig.torch_compile` 接受 `TorchCompileConfig` 或等价 dict。默认配置如下：

```python
config = EDMConfig(
    torch_compile={
        "enabled": True,
        "backend": "inductor",
        "mode": "default",
        "fullgraph": False,
        "dynamic": None,
        "require_cuda": True,
        "disable_on_windows": True,
        "suppress_errors": False,
        "fallback_to_eager": True,
    }
)
```

训练时会编译 EDM denoiser 的 forward 路径，同时保留原始模型用于 optimizer、EMA 和 auxiliary loss。Windows 上 PyTorch Inductor/Triton 支持不稳定，所以默认跳过并 fallback 到 eager；Docker/Linux/CUDA 环境会默认尝试编译。如果确实想让 Dynamo 静默回退，可以显式加 `--compile-suppress-errors`。

## 训练速度诊断

如果训练看起来很慢，建议先跑一个短诊断，避免 step 0 采样和 checkpoint 保存干扰测速：

```bash
docker compose run --rm diffusion-toybox python main.py \
  --data-root generated_fractals/images \
  --output-dir runs/debug_speed \
  --batch-size 16 --grad-accum 8 --total-steps 5 \
  --no-sample-at-step-zero --sample-every 0 --save-every 0 --no-save-at-end \
  --profile-timing
```

观察启动日志和进度条：

- `Training setup` 应该显示 `device=cuda`，并打印 `CUDA device`；否则容器没有拿到 GPU。
- `Runtime flags` 会显示 `gradient_checkpointing=False`、`compile_suppress_errors=False` 等关键性能开关。
- `train_s` 是单个 micro-batch 的同步训练时间，`img_s` 是按当前 batch 估算的吞吐。
- 如果第一次很慢、后面变快，通常是 `torch.compile` 首次编译；如果一直慢，再对比 `--no-torch-compile`。
- 如果显存还有很多但训练慢，保持默认的 `--no-gradient-checkpointing`；如果 OOM，再启用 `--gradient-checkpointing`。

## Docker CUDA 环境

项目包含面向 NVIDIA GPU 的 Docker 封装，默认使用 CUDA + cuDNN devel 镜像、PyTorch CUDA wheel、`ninja`/编译工具，并设置 `TORCH_CUDA_ARCH_LIST=8.9` 以适配 RTX 4090 Laptop GPU。

构建并验证 CUDA/cuDNN/torch.compile：

```bash
docker compose build
docker compose run --rm diffusion-toybox
```

进入容器交互运行训练脚本：

```bash
docker compose run --rm diffusion-toybox bash
```

最简单的流程是把数据集放在项目目录下的 `generated_fractals/images`，因为 `docker-compose.yml` 已经把当前项目挂载到容器的 `/workspace/DiffusionToybox`。如果还没有生成数据，可以先在 Docker 里生成：

```bash
docker compose run --rm diffusion-toybox python fractal_generator.py --count 300000 --size 512 --out generated_fractals --workers 8
```

启动训练：

```bash
docker compose run --rm diffusion-toybox python main.py --data-root generated_fractals/images --output-dir runs/fractal_edm_128 --batch-size 16 --grad-accum 8 --total-steps 200000
```

训练输出会写到 `runs/fractal_edm_128`：

- `samples/`：step 0 和周期采样图。
- `checkpoints/latest.pt`：最近一次 checkpoint。
- `checkpoints/checkpoint_step_XXXXXXXX.pt`：按 step 保存的 checkpoint。
- `metrics.jsonl`：训练日志，JSON Lines 格式。
- `config.json`：本次训练配置。

恢复训练：

```bash
docker compose run --rm diffusion-toybox python main.py --data-root generated_fractals/images --output-dir runs/fractal_edm_128 --resume runs/fractal_edm_128/checkpoints/latest.pt
```

只加载已有模型权重、但优化器和 EMA 从头开始：

```bash
docker compose run --rm diffusion-toybox python main.py --data-root generated_fractals/images --output-dir runs/fractal_finetune --init-from runs/fractal_edm_128/checkpoints/latest.pt
```

如果数据集放在项目目录外，可以额外挂载目录。Windows PowerShell 示例：

```powershell
docker compose run --rm -v "D:\fractal_data:/data" diffusion-toybox python main.py --data-root /data/images --output-dir runs/fractal_edm_128
```

如果想切换 PyTorch CUDA wheel 或预发布包，可以覆盖 build args：

```bash
docker compose build \
  --build-arg PYTORCH_INDEX_URL=https://download.pytorch.org/whl/nightly/cu126 \
  --build-arg PYTORCH_PRE=true
```

如果 Docker 没有拿到 GPU，先检查宿主机是否支持 NVIDIA runtime：

```bash
docker info
docker run --rm --gpus all nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04 nvidia-smi
```
