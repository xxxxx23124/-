# DiffusionToybox

继承来自 experiment/DDPM 的实践，将更规范项目。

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
        "suppress_errors": True,
        "fallback_to_eager": True,
    }
)
```

训练时会编译 EDM denoiser 的 forward 路径，同时保留原始模型用于 optimizer、EMA 和 auxiliary loss。Windows 上 PyTorch Inductor/Triton 支持不稳定，所以默认跳过并 fallback 到 eager；Docker/Linux/CUDA 环境会默认尝试编译。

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
