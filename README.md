# DiffusionToybox

DiffusionToybox 是一个面向分形叶子图像的扩散模型训练玩具箱。项目现在把训练默认超参数集中放在 `configs/defaults/train.yaml`，并提供一个很轻量的本地 Web 控制台，用来编辑/保存配置、启动训练和查看进度。

## 项目结构

- `configs/defaults/train.yaml`：唯一的训练默认配置。
- `configs/saved/`：Web UI 保存的配置文件目录。
- `src/diffusion_toybox/web/`：FastAPI 后端和原生 HTML/JS/CSS 前端。
- `src/diffusion_toybox/training/train.py`：训练流程、优化器、scheduler、checkpoint 和采样输出。
- `src/diffusion_toybox/diffusion/edm.py`：EDM loss、采样器、EMA、`torch.compile` 和 checkpoint 工具。
- `src/diffusion_toybox/models/transunet.py`：`DiffusionTransUNet` 模型。
- `src/diffusion_toybox/data/fractal_dataset.py`：HDF5/图片目录数据集。
- `src/diffusion_toybox/generation/fractal_generator.py`：分形叶子数据生成器。
- `main.py`：薄入口；读取配置文件训练，或启动 Web UI。

## 最快开始

推荐使用 Docker，因为项目默认在 Linux/CUDA 环境下尝试启用 `torch.compile`。

```bash
docker compose build
docker compose run --rm diffusion-toybox python docker/verify_cuda.py
docker compose run --rm diffusion-toybox python -m src.diffusion_toybox.generation.fractal_generator --count 300000 --size 128 --out generated_fractals --workers 8
docker compose up
```

然后打开 <http://localhost:8000>：

- 在页面中查看每个超参数的说明。
- 修改 `batch_size`、`gradient_accumulation_steps`、`lr` 等配置。
- 保存当前配置到 `configs/saved/`。
- 启动训练并查看最新指标、日志尾部和 sample 图片。

## 不使用 Web UI

可以直接用配置文件启动训练：

```bash
python main.py configs/defaults/train.yaml
```

不传路径时也会读取默认配置：

```bash
python main.py
```

启动本地 Web UI：

```bash
python main.py --web
```

## 配置原则

- 训练默认值只维护在 `configs/defaults/train.yaml`。
- Web 前端/后端只负责编辑、保存、传递配置，不做训练参数验证。
- 训练流程、EDM、模型结构仍由各自模块负责验证，方便以后改模型时就近调整约束。
- 每次训练会把实际使用的配置快照保存到输出目录，方便复现实验。

配置按组组织：

- `paths`：数据路径、输出目录、resume/init_from。
- `data`：分辨率、batch、梯度累积、DataLoader、数据增强。
- `optimizer`：AdamW、学习率、warmup、weight decay、梯度裁剪。
- `edm`：EDM sigma 分布、采样参数、EMA、辅助 loss 开关。
- `model`：TransUNet、CondConv、attention、bottleneck、checkpointing。
- `runtime`：设备、随机种子、TF32、channels-last、`torch.compile`。
- `outputs`：日志、采样和 checkpoint 保存频率。

## 16GB 显存建议

在 Web UI 中可以从默认配置开始调整：

- `data.batch_size = 10`
- `data.gradient_accumulation_steps = 14`
- `data.total_steps = 200000`

这样等效 batch size 是 `10 * 14 = 140`。如果 OOM，优先降低 `batch_size`，再提高 `gradient_accumulation_steps` 保持接近的等效 batch size；仍然 OOM 时再开启 `model.gradient_checkpointing`。

## 训练输出

假设 `paths.output_dir = runs/fractal_edm_128`，训练输出包括：

- `runs/fractal_edm_128/config.json`：本次训练使用的配置快照。
- `runs/fractal_edm_128/metrics.jsonl`：训练指标，一行一个 JSON。
- `runs/fractal_edm_128/samples/`：step 0 和周期采样图。
- `runs/fractal_edm_128/checkpoints/latest.pt`：最近一次训练存档。
- `runs/fractal_edm_128/checkpoints/checkpoint_step_XXXXXXXX.pt`：按 step 保存的训练存档。
- `runs/fractal_edm_128/web/launch_config.yaml`：Web UI 启动该 run 时写出的配置。
- `runs/fractal_edm_128/web/train.log`：Web UI 捕获的训练 stdout/stderr。

## Docker 常用命令

构建镜像：

```bash
docker compose build
```

启动 Web UI：

```bash
docker compose up
```

验证 CUDA 和 `torch.compile`：

```bash
docker compose run --rm diffusion-toybox python docker/verify_cuda.py
```

进入容器手动操作：

```bash
docker compose run --rm diffusion-toybox bash
```

如果数据在项目目录外，可以额外挂载宿主机目录。Windows PowerShell 示例：

```powershell
docker compose run --rm -v "D:\fractal_data:/data" diffusion-toybox python main.py configs/defaults/train.yaml
```

这时需要在配置里把 `paths.data_root` 改成 `/data/fractals.h5`。

## 常见问题

### Docker 没有拿到 GPU

先检查宿主机和 Docker GPU 支持：

```bash
docker info
docker run --rm --gpus all nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04 nvidia-smi
```

如果 `nvidia-smi` 在 Docker 里失败，训练容器也拿不到 GPU，需要先修 Docker/NVIDIA 环境。

### 训练一开始特别慢

通常是 `torch.compile` 第一次编译。等编译完成后，再看后续 step 的速度。测速时可以在配置里关闭 step 0 采样、采样保存和 checkpoint 保存，并打开 `runtime.profile_timing`。

### 数据路径找不到

默认生成器会写到：

```text
generated_fractals/fractals.h5
```

默认训练配置也读取这个路径。如果你使用 PNG 目录，可以把 `paths.data_root` 改成 `generated_fractals/images`。

### 想换 PyTorch CUDA wheel 或 nightly

可以覆盖 build args：

```bash
docker compose build \
  --build-arg PYTORCH_INDEX_URL=https://download.pytorch.org/whl/nightly/cu126 \
  --build-arg PYTORCH_PRE=true
```
