# DiffusionToybox

继承来自 experiment/DDPM 的实践，将更规范项目。

## EDM 训练与采样

`edm.py` 提供了一套面向 `Model.py` 里的 `DiffusionTransUNet` 的 EDM 训练/采样工具。默认全精度单卡运行，不使用 AMP/autocast；默认启用 `get_auxiliary_loss()`，默认关闭比较吃显存的 router auxiliary loss。

训练数据建议提前归一化到 `[-1, 1]`。batch 可以是 image tensor、`(image, label)`，或包含 image tensor 的 dict。

```python
import torch
from torch.utils.data import DataLoader

from Model import DiffusionTransUNet
from edm import EDMConfig, EDMTrainer, save_checkpoint

device = "cuda" if torch.cuda.is_available() else "cpu"
model = DiffusionTransUNet()
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, betas=(0.9, 0.999), weight_decay=0.0)

config = EDMConfig(
    gradient_accumulation_steps=4,
    max_grad_norm=1.0,
    ema_decay=0.999,
    num_steps=32,
    use_auxiliary_loss=True,
    use_router_auxiliary_loss=False,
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
