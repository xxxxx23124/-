# DiffusionToybox

DiffusionToybox 是一个面向分形叶子图像的扩散模型训练玩具箱，继承自 <https://github.com/xxxxx23124/collect.git> 里的 `experiment/DDPM` 实践。项目里包含：

- `fractal_generator.py`：生成叶子/蕨类风格的分形图片，默认保存为可追加的 HDF5。
- `fractal_dataset.py`：读取 HDF5 或图片目录、缩放到训练分辨率，并归一化到 `[-1, 1]`。
- `model.py`：定义用于去噪的 `DiffusionTransUNet`。
- `edm.py`：实现 EDM 训练损失、采样器、EMA、`torch.compile` 封装和 checkpoint 保存/恢复。
- `main.py` / `train.py`：推荐使用的训练入口。
- `Dockerfile` / `docker-compose.yml`：推荐的 Linux + CUDA + PyTorch 运行环境。

如果你只是想先把项目跑起来，建议直接看下面的“最快开始”。

## 最快开始

推荐使用 Docker 跑训练，因为项目默认会在 Linux/CUDA 环境下尝试启用 `torch.compile`。在 NVIDIA GeForce RTX 4090 Laptop GPU 上，`--batch-size 10 --grad-accum 14` 的短测速里，开启 compile 大约 `7.8s`，关闭 compile 大约 `9.4s`。第一次运行会包含编译开销，后面才更接近稳定速度。

```bash
docker compose build
docker compose run --rm diffusion-toybox
docker compose run --rm diffusion-toybox python fractal_generator.py --count 300000 --size 128 --out generated_fractals --workers 8
docker compose run --rm diffusion-toybox python main.py \
  --data-root generated_fractals/fractals.h5 \
  --output-dir runs/fractal_edm_128 \
  --batch-size 10 \
  --grad-accum 14 \
  --total-steps 200000
```

这组训练参数偏向 16GB 显存安全运行：`--batch-size 10` 在 16GB 显存上大约占用 13-14GB，留有一点余量。`--grad-accum 14` 会把等效 batch size 做到 `10 * 14 = 140`，比单纯把 batch 开很小更稳定。

默认性能/显存开关：

- 默认开启 `torch.compile`：Docker/Linux/CUDA 下会尝试编译训练 denoiser，加速后续 step。
- 默认关闭 activation checkpointing：也就是默认不做反向重算，速度更快；如果 OOM 再加 `--gradient-checkpointing`。
- 默认保存训练 checkpoint：这里的 checkpoint 指训练存档，默认每 `4000` 个 optimizer step 保存一次，和上面的 activation checkpointing 不是一回事。
- 默认开启 `channels_last` 和 TF32：通常能提升 NVIDIA GPU 上的卷积/矩阵运算速度。
- 默认开启 orthogonal auxiliary loss，默认关闭更占显存的 router auxiliary loss。

## Docker 从零开始

Docker 可以理解成“把项目需要的软件环境打包在一个小系统里”。这样你不需要在 Windows 主机上手动装 CUDA 版 PyTorch、编译工具、Triton 等依赖，项目会在容器里运行。

### 1. 需要先准备什么

- 一张 NVIDIA GPU。
- 能正常工作的 NVIDIA 显卡驱动。
- Docker Desktop，建议启用 WSL2 后端。
- Docker 能访问 GPU。可以用下面命令检查：

```bash
docker run --rm --gpus all nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04 nvidia-smi
```

如果这条命令能打印显卡信息，说明 Docker 已经能拿到 GPU。

### 2. 构建项目镜像

在项目根目录运行：

```bash
docker compose build
```

这一步会下载 CUDA/cuDNN 基础镜像、创建 Python 3.12 虚拟环境，并安装 CUDA 版 PyTorch、torchvision、numba、pillow、tqdm、h5py 等依赖。第一次会比较慢，之后 Docker 会复用缓存。

### 3. 验证 CUDA 和 torch.compile

```bash
docker compose run --rm diffusion-toybox
```

默认命令会运行 `docker/verify_cuda.py`，你应该能看到类似信息：

- `cuda_available=True`：容器拿到了 GPU。
- `gpu_name=...`：容器识别到了显卡。
- `torch_compile_smoke=...`：`torch.compile` 的简单测试跑通。
- `hdf5_smoke=...`：HDF5 读写依赖跑通。
- `verify_cuda=ok`：基础环境正常。

### 4. 进入容器手动操作

如果想像正常 Linux 终端一样操作，可以进入容器：

```bash
docker compose run --rm diffusion-toybox bash
```

进入后工作目录已经是 `/workspace/DiffusionToybox`。`docker-compose.yml` 把当前项目目录挂载进了容器，所以你在容器里生成的 `generated_fractals/`、`runs/` 也会出现在 Windows 项目目录里。

### 5. 数据放在项目目录外怎么办

如果你的数据不在项目目录里，可以把宿主机目录额外挂载到容器。Windows PowerShell 示例：

```powershell
docker compose run --rm -v "D:\fractal_data:/data" diffusion-toybox python main.py `
  --data-root /data/fractals.h5 `
  --output-dir runs/fractal_edm_128 `
  --batch-size 10 `
  --grad-accum 14
```

这里的 `D:\fractal_data` 是 Windows 路径，`/data` 是容器里的路径。训练脚本只需要看容器里的路径。

## 生成训练数据

项目默认生成 `128x128` 的 HDF5 数据，和默认训练分辨率一致。推荐先生成一批数据：

```bash
docker compose run --rm diffusion-toybox python fractal_generator.py \
  --count 300000 \
  --size 128 \
  --out generated_fractals \
  --workers 8
```

常用参数解释：

- `--count`：生成多少张图片。越多越不容易过拟合，但生成和训练都更久。
- `--size`：生成图片边长。默认 `128`，会写入 `generated_fractals/fractals.h5` 并可直接训练；如果想先生成更高分辨率数据，也可以改成 `256` 或 `512`，训练时再由 dataset 缩到 `--image-size 128`。
- `--format`：输出格式，默认 `hdf5`。如果还想保留 PNG 图片，可以用 `--format both`；只想生成旧版图片目录可以用 `--format png`。
- `--hdf5-name`：HDF5 文件名，默认 `fractals.h5`。
- `--supersample`：内部渲染倍率，默认 `2`，也就是先在 `size * 2` 上渲染再下采样，边缘更干净但生成更慢。
- `--quality-retries`：随机视口质量重试次数，默认 `3`，会优先避开太空或裁切太重的样本。
- `--out`：输出目录。默认 HDF5 会写到 `generated_fractals/fractals.h5`；使用 `--format png` 或 `--format both` 时，PNG 会写到 `generated_fractals/images`。
- `--workers`：并行生成进程数。CPU 核心多可以开大一些；如果电脑卡顿就调小。

## 开始训练

推荐入口是 `main.py`。`train.py` 负责真实训练逻辑，`edm.py` 作为底层 EDM 训练/采样库保留。

### 推荐命令：16GB 显存友好

```bash
docker compose run --rm diffusion-toybox python main.py \
  --data-root generated_fractals/fractals.h5 \
  --output-dir runs/fractal_edm_128 \
  --batch-size 10 \
  --grad-accum 14 \
  --total-steps 200000
```

这条命令做了几件事：

- 从 `generated_fractals/fractals.h5` 读取训练图片。
- 把训练输出写到 `runs/fractal_edm_128`。
- 每次放 `10` 张图进 GPU，适合 16GB 显存。
- 累积 `14` 次小 batch 后再更新一次模型，等效 batch size 是 `140`。
- 训练 `200000` 个 optimizer step。

### 更快但更吃显存

如果显存明显有余量，可以提高 `--batch-size`，并适当降低或保持 `--grad-accum`：

```bash
docker compose run --rm diffusion-toybox python main.py \
  --data-root generated_fractals/fractals.h5 \
  --output-dir runs/fractal_edm_128_bs16 \
  --batch-size 16 \
  --grad-accum 8 \
  --total-steps 200000
```

### 显存不足时

如果遇到 CUDA out of memory，优先这样调：

```bash
docker compose run --rm diffusion-toybox python main.py \
  --data-root generated_fractals/fractals.h5 \
  --output-dir runs/fractal_edm_128_lowmem \
  --batch-size 8 \
  --grad-accum 16 \
  --total-steps 200000
```

如果还是 OOM，再开启 activation checkpointing：

```bash
docker compose run --rm diffusion-toybox python main.py \
  --data-root generated_fractals/fractals.h5 \
  --output-dir runs/fractal_edm_128_checkpointing \
  --batch-size 8 \
  --grad-accum 16 \
  --gradient-checkpointing \
  --total-steps 200000
```

`--gradient-checkpointing` 会少存一些中间激活，反向传播时重新计算它们，所以能省显存但训练会明显变慢。默认不建议开启，除非真的 OOM。

## 训练输出在哪里

假设 `--output-dir runs/fractal_edm_128`，训练输出会写到：

- `runs/fractal_edm_128/samples/`：step 0 和周期采样图，用来看模型生成效果有没有变好。
- `runs/fractal_edm_128/checkpoints/latest.pt`：最近一次训练存档。
- `runs/fractal_edm_128/checkpoints/checkpoint_step_XXXXXXXX.pt`：按 step 保存的训练存档。
- `runs/fractal_edm_128/metrics.jsonl`：训练日志，一行一个 JSON，可以后续画曲线。
- `runs/fractal_edm_128/config.json`：本次训练参数，方便复现实验。

默认行为：

- step 0 会先采样一次，方便观察随机初始化输出。
- 每 `--sample-every 1000` 个 optimizer step 保存一次采样图。
- 每 `--save-every 4000` 个 optimizer step 保存一次训练 checkpoint。
- 训练结束时默认再保存 `latest.pt` 和 `final_step_XXXXXXXX.pt`。

如果只是测速，不想保存采样和 checkpoint，可以临时关闭：

```bash
docker compose run --rm diffusion-toybox python main.py \
  --data-root generated_fractals/fractals.h5 \
  --output-dir runs/debug_speed \
  --batch-size 10 \
  --grad-accum 14 \
  --total-steps 5 \
  --no-sample-at-step-zero \
  --sample-every 0 \
  --save-every 0 \
  --no-save-at-end \
  --profile-timing
```

## 恢复训练和微调

完整恢复训练状态，包括模型、优化器、EMA、scheduler 和当前 step：

```bash
docker compose run --rm diffusion-toybox python main.py \
  --data-root generated_fractals/fractals.h5 \
  --output-dir runs/fractal_edm_128 \
  --resume runs/fractal_edm_128/checkpoints/latest.pt
```

只加载模型权重，优化器和 EMA 从头开始，适合换数据、换学习率或做微调：

```bash
docker compose run --rm diffusion-toybox python main.py \
  --data-root generated_fractals/fractals.h5 \
  --output-dir runs/fractal_finetune \
  --init-from runs/fractal_edm_128/checkpoints/latest.pt \
  --batch-size 10 \
  --grad-accum 14
```

## 重要参数怎么理解

下面按“它影响什么”来解释，尽量不假设读者已经熟悉深度学习。

### 数据和 batch

- `--image-size`：训练时使用的图片边长。默认 `128`。越大越清晰，但显存和训练时间会快速上涨。
- `--data-root`：训练数据路径。默认是 `generated_fractals/fractals.h5`；如果用 `fractal_generator.py --format png` 生成旧版图片目录，也可以填 `generated_fractals/images`。
- `--batch-size`：一次塞进 GPU 的图片数量。它最直接影响显存；OOM 时优先降低它。16GB 显存建议从 `10` 开始。
- `--grad-accum`：梯度累积次数。可以理解成“先看几批图，再统一更新一次模型”。它增大时显存变化不大，但一次有效更新看到的图片更多，训练通常更稳。
- `effective batch size`：等效 batch size，等于 `batch-size * grad-accum`。例如 `10 * 14 = 140`。
- `--num-workers`：读图和预处理的后台进程数。太小可能喂不饱 GPU；太大可能占 CPU/内存。
- `--random-geometric-augment` / `--no-random-geometric-augment`：是否随机旋转/翻转图片，让模型看到更多等价形态。

### 优化器和学习率

- `--lr`：学习率，可以理解成模型每次改参数的“步子大小”。太大容易不稳定，太小会学得慢。默认 `1e-4` 是比较稳的起点。
- `--warmup-steps`：前多少 step 慢慢把学习率升上去。默认 `2000`，可以减少训练初期突然发散的概率。
- `--min-lr-ratio`：余弦衰减后最低学习率占初始学习率的比例。默认 `0.1`，表示后期不会降到完全不动。
- `--weight-decay`：轻微限制权重变得过大，有助于泛化。默认 `1e-4`。
- `--max-grad-norm`：限制梯度最大长度，像给训练加“刹车”，默认 `1.0`。

### EDM 噪声和采样

- `--sigma-data`：数据本身的典型幅度。数据已经归一化到 `[-1, 1]` 时，默认 `0.5` 通常不用改。
- `--p-mean` / `--p-std`：训练时抽噪声强度的分布。可以理解成模型练习“不同模糊程度图片还原”的比例，一般不建议新手改。
- `--sigma-min` / `--sigma-max`：采样和训练允许的最小/最大噪声。范围越大，模型要处理的难度跨度越大；默认跟 EDM 常用设置一致。
- `--sample-num-steps`：生成图片时去噪多少步。步数越多通常更细，但更慢。默认 `32` 是质量和速度的折中。
- `--ema-decay`：EMA 会维护一份“慢慢平均”的模型权重，采样通常更稳定。默认 `0.999`。

### 性能和显存

- `--torch-compile` / `--no-torch-compile`：是否使用 PyTorch 2 的编译加速。Docker/Linux/CUDA 下默认开启；Windows 主机默认跳过。
- `--compile-mode`：compile 模式，默认 `default`。新手一般不用改。
- `--compile-suppress-errors`：让 Dynamo 编译失败时静默回退。默认关闭，这样能看到真实错误原因。
- `--channels-last` / `--no-channels-last`：使用对卷积更友好的内存布局。默认开启。
- `--allow-tf32` / `--no-allow-tf32`：允许 NVIDIA GPU 使用 TF32 加速矩阵/卷积。默认开启，通常速度更好。
- `--gradient-checkpointing`：省显存但变慢。默认关闭，OOM 时再用。

### 模型辅助 loss

- `--use-ortho-auxiliary-loss`：默认开启。它鼓励多专家卷积里的专家权重不要太像，类似让几个专家各学一点不同东西。
- `--use-router-auxiliary-loss`：默认关闭。它会收集路由器选择专家的统计，帮助专家使用更均衡，但更占显存。
- `--ortho-weight`：orthogonal auxiliary loss 的权重。默认 `1e-6`，通常不用动。
- `--router-balance-weight` / `--router-entropy-weight`：router auxiliary loss 的权重。只有开启 router auxiliary loss 时才明显相关。

## 训练速度诊断

如果训练看起来很慢，先跑短诊断，避免 step 0 采样和 checkpoint 保存干扰测速：

```bash
docker compose run --rm diffusion-toybox python main.py \
  --data-root generated_fractals/fractals.h5 \
  --output-dir runs/debug_speed \
  --batch-size 10 \
  --grad-accum 14 \
  --total-steps 5 \
  --no-sample-at-step-zero \
  --sample-every 0 \
  --save-every 0 \
  --no-save-at-end \
  --profile-timing
```

观察启动日志和进度条：

- `Training setup` 应该显示 `device=cuda`，并打印 `CUDA device`；否则容器没有拿到 GPU。
- `Runtime flags` 会显示 `torch_compile=True`、`gradient_checkpointing=False` 等关键开关。
- `torch.compile enabled for training denoiser` 表示 compile 已启用。
- `train_s` 是单个 micro-batch 的同步训练时间，`img_s` 是按当前 batch 估算的吞吐。
- 第一次很慢、后面变快通常是 `torch.compile` 首次编译；如果一直慢，可以对比 `--no-torch-compile`。
- 如果显存还有很多但训练慢，保持默认的 `--no-gradient-checkpointing`；如果 OOM，再启用 `--gradient-checkpointing`。

## model.py 有什么特点

`model.py` 里的核心模型是 `DiffusionTransUNet`。它的输入是一张带噪图片和一个噪声强度 `sigma`，输出是模型认为应该还原出来的干净方向。

可以把它理解成几部分：

- U-Net 主体：先逐层下采样提取大结构，再逐层上采样恢复细节，中间用 skip connection 把浅层纹理接回去。
- CNN 路径：卷积擅长看局部纹理，适合叶脉、边缘、细碎分形纹理。
- Transformer/Attention 路径：注意力擅长看较远位置之间的关系，适合整体叶形、左右结构和长距离重复图案。
- Sigma 条件：模型不是只看图片，还会看当前噪声强度。噪声很大时更关注大轮廓，噪声变小时更关注细节。
- `SigmaCondConv2d` 多专家卷积：同一层里有多个卷积“专家”，路由器会根据图片内容和 sigma 混合这些专家；直观上就是不同噪声阶段、不同纹理可以用不同处理方式。
- `ContentAwareModulator`：用当前特征的均值、方差和轻量局部纹理来调制网络，让模型对图像内容更敏感。
- `RoPE2D`：二维旋转位置编码，让 attention 知道 token 在图片里的位置，而不是只看到一堆无序 patch。
- `DualPathStage`：同时保留 residual 特征和 dense 增量特征，既稳定又能逐步增加细节表达。
- 可选 activation checkpointing：在 `DualPathStage` 和 bottleneck transformer 上支持重算省显存，默认关闭。

模型辅助 loss：

- `get_ortho_auxiliary_loss()` 默认参与训练，鼓励 CondConv 专家彼此差异更大。
- `get_router_auxiliary_loss()` 默认不参与训练，因为它需要保存路由统计，更占显存；确实想试可以加 `--use-router-auxiliary-loss`。

## edm.py 有什么特点

`edm.py` 是训练和采样的底层工具。它实现的是 EDM 风格的 denoising diffusion 流程。

关键点：

- `EDMPrecond`：把原始模型包起来，按 EDM 公式处理输入/输出缩放。这样不同 sigma 下的数值更稳定。
- `edm_loss()`：给干净图加不同强度的噪声，让模型学习从噪声图还原。每张图会独立抽一个 sigma，覆盖的噪声等级更充分。
- `sample_edm()`：使用 Karras sigma schedule 和 Heun 二阶采样。直观上是从纯噪声开始，一步步往干净图片方向修正。
- `EMAModel`：维护一份滑动平均权重，训练用当前模型，采样默认用 EMA 权重，通常图片更稳定。
- `EDMTrainer.train_batch()`：支持梯度累积、梯度裁剪、EMA 更新和辅助 loss 记录。
- `torch.compile` 封装：只编译 EDM denoiser 的 forward 路径，同时保留原始模型给 optimizer、EMA 和 auxiliary loss 使用。
- checkpoint 工具：`save_checkpoint()` / `load_checkpoint()` 能保存和恢复模型、优化器、trainer 状态以及额外信息。

底层库也可以单独使用：

```python
import torch
from torch.utils.data import DataLoader

from edm import EDMConfig, EDMTrainer, TorchCompileConfig, save_checkpoint
from model import DiffusionTransUNet

device = "cuda" if torch.cuda.is_available() else "cpu"
model = DiffusionTransUNet()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=1e-4)

config = EDMConfig(
    gradient_accumulation_steps=14,
    max_grad_norm=1.0,
    ema_decay=0.999,
    num_steps=32,
    use_ortho_auxiliary_loss=True,
    use_router_auxiliary_loss=False,
    torch_compile=TorchCompileConfig(enabled=True),
)
trainer = EDMTrainer(model, optimizer, config, device=device)

dataloader = DataLoader(dataset, batch_size=10, shuffle=True, num_workers=4, pin_memory=True)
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

## torch.compile 细节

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

## 常见问题

### Docker 没有拿到 GPU

先检查宿主机和 Docker GPU 支持：

```bash
docker info
docker run --rm --gpus all nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04 nvidia-smi
```

如果 `nvidia-smi` 在 Docker 里失败，训练容器也拿不到 GPU，需要先修 Docker/NVIDIA 环境。

### 训练一开始特别慢

通常是 `torch.compile` 第一次编译。等编译完成后，再看后续 step 的速度。测速时建议用 `--profile-timing` 并关闭采样/保存。

### 数据路径找不到

默认生成器会写 HDF5，确认文件实际在容器能看到的位置。项目目录内推荐放：

```text
generated_fractals/fractals.h5
```

然后训练用：

```bash
--data-root generated_fractals/fractals.h5
```

如果你用 `fractal_generator.py --format png` 生成旧版图片目录，也可以使用：

```bash
--data-root generated_fractals/images
```

如果数据在项目目录外，使用 `-v "宿主机路径:/data"` 挂载，再写 `--data-root /data/fractals.h5`；PNG 目录则写 `--data-root /data/images`。

### OOM 怎么办

优先降低 `--batch-size`，例如从 `10` 降到 `8` 或 `6`；然后提高 `--grad-accum` 保持等效 batch size。仍然 OOM 时再开启 `--gradient-checkpointing`。

### 想换 PyTorch CUDA wheel 或 nightly

可以覆盖 build args：

```bash
docker compose build \
  --build-arg PYTORCH_INDEX_URL=https://download.pytorch.org/whl/nightly/cu126 \
  --build-arg PYTORCH_PRE=true
```