# DiffusionToybox

DiffusionToybox 是一个面向分形叶子的多任务文字条件 EDM 扩散模型训练和本地实验面板。模型同时学习单条复合标签控制完整 128×128 图，以及四条标签分别控制 2×2 四宫格。

## 项目结构

- `configs/defaults/train.yaml`：默认训练配置。
- `src/diffusion_toybox/config/`：Pydantic 训练配置、YAML I/O 和 UI schema。
- `src/diffusion_toybox/diffusion/`：EDM 配置、preconditioning、loss、sampler、EMA、compile、checkpoint、trainer。
- `src/diffusion_toybox/models/transunet/`：无 bias TransUNet、文字编码、注意力与阶段组件。
- `src/diffusion_toybox/training/`：数据/模型/优化器工厂、训练 engine、结构化事件。
- `src/diffusion_toybox/web/`：FastAPI API、SQLite run store、静态前端托管。
- `frontend/`：React 实验面板源码。
- `runs/`：训练输出、SQLite run 历史、metrics、events、samples、checkpoints。

## 快速开始

推荐用 Docker：

```bash
docker compose build
docker compose run --rm diffusion-toybox python docker/verify_cuda.py
docker compose up
```

然后打开 <http://localhost:8000>。

生成默认 HDF5 数据：

```bash
docker compose run --rm diffusion-toybox python -m src.diffusion_toybox.generation.fractal_generator --count 300000 --size 128 --out generated_fractals --workers 8
```

## CLI

启动 Web 面板：

```bash
python main.py web
```

用配置训练：

```bash
python main.py train configs/defaults/train.yaml
```

从 checkpoint 独立生成一张完整图：

```bash
python main.py sample runs/example/checkpoints/latest.pt --output-dir runs/example/samples --mode full_image --prompt "style: classic fern; category: fern; palette: deep green"
```

校验并输出规范化配置：

```bash
python main.py validate-config configs/defaults/train.yaml
```

写出当前默认配置：

```bash
python main.py write-default-config configs/defaults/train.yaml
```

## 实验面板

面板提供：

- run 列表和状态恢复。
- 配置编辑、校验、保存和加载。
- 启动/停止训练子进程。
- metrics 曲线、日志尾部、最新 sample 预览。
- 训练中或已完成 run 的整图/四格文字条件采样和 CFG guidance。
- samples/checkpoints 产物入口。

后端把 run 索引写入 `runs/experiments.sqlite3`，大文件仍保存在每个 run 的输出目录。后端重启后会从 SQLite 和文件系统恢复历史；如果重启前有运行中的进程，会标记为 `unknown` 或 `interrupted`。

## 前端开发

本机开发前端：

```bash
cd frontend
pnpm install
pnpm run dev
```

FastAPI 默认在 `frontend/dist` 存在时托管生产构建：

```bash
cd frontend
pnpm run build
python ../main.py web
```

也可以通过 `DIFFUSION_TOYBOX_FRONTEND_DIST` 指定已构建前端目录。Docker 镜像使用该变量从 bind mount 之外的只读构建目录加载前端资源。

## 训练输出

默认 `configs/defaults/train.yaml` 构建的模型为 84,839,936 参数。20 个 DualPathBlock 的 7×7 空间卷积采用四专家 depthwise 核，每张图由 sigma-only 路由器以稀疏 Top-1 方式只执行一个专家；其余卷积全部共享。模型和文字 Transformer 的 Linear、Conv、Attention、MLP 与归一化均不包含可学习 bias。

默认训练使用 FP32、TF32、channels-last、gradient checkpointing、batch 32、梯度累积 4，有效 batch 为 128。全模型 `torch.compile` 默认关闭，以免动态稀疏分派反复捕获计算图。在 RTX 4090 Laptop 16GB 上完成一次完整 AdamW step 的实测结果为：峰值 allocated 11.37 GiB、reserved 13.53 GiB、step 后剩余显存 1.10 GiB、吞吐 8.85 images/s。可用 `python scripts/benchmark_default_model.py` 复验硬门槛。

开始完整 200k-step 训练前，应运行 `python scripts/check_capacity.py`。该脚本关闭数据增强与 condition dropout，物化固定的 256 条 full-image/mosaic 1:1 样本并训练 2,000 步；只有两项任务最后 100 步平均 loss 都低于最初 100 步的 50% 才返回成功。

默认数据模式为 `mixed`，每个 batch 按 1:1 混合原始 128×128 整图与 2×2 四格，要求 HDF5 同时包含等长的 `images` 和 `metadata_json`。训练短语由 `leaf_style`、`leaf_category` 和 `palette.name` 自动生成；旁路 `metadata.jsonl` 不会在训练启动时整文件扫描。

每个 run 的输出目录包括：

- `config.yaml`：实际使用的配置快照。
- `events.jsonl`：结构化训练事件。
- `metrics.jsonl`：周期指标。
- `samples/`：采样图片。
- 条件采样会在 PNG 旁写入同名 JSON，记录任务、标签、guidance、seed、step 和 checkpoint。
- `checkpoints/`：latest、step、final 或 interrupt checkpoint。
- `web/launch_config.yaml`：Web 启动该 run 的配置。
- `web/train.log`：训练 stdout/stderr。

## 行为约定

- 数据集默认采用 fail-fast 策略：坏图片、缺失 HDF5 或损坏样本会直接报错并指出来源。需要跳过坏样本时，设置 `data.bad_sample_policy: skip` 和 `data.max_bad_sample_retries`。
- 条件训练使用 `data.sample_mode: mixed` 或 `mosaic_2x2`；`mixed` 要求偶数 batch 以保持严格 1:1。无条件单图训练需关闭条件并使用 `sample_mode: single`。
- `runtime.torch_compile` 默认是 `false`。若实验性开启，`runtime.compile_fallback_to_eager` 默认仍为 `false`，compile 初始化失败会直接暴露；显式设为 `true` 才允许回退到 eager，并在 setup event 中记录跳过原因。
- Web run 状态使用固定枚举；后端重启后仍可能存在但已脱离当前管理器的 run 会显示为 `orphaned`。
- `paths.resume` 会恢复模型、优化器、EMA、学习率调度器和训练步数；数据加载与噪声随机流会从配置 seed 重新开始，因此不保证与中断前逐位连续。

## 测试

统一质量检查：

```bash
python scripts/check_quality.py
```

该脚本运行 ruff、mypy、Python unittest 和前端 build。也可以单独运行 Python 测试：

```bash
python -m unittest discover -s tests
```

前端类型和构建验证：

```bash
cd frontend
pnpm run build
```

逐块校验 HDF5 图像数据；路径和 batch size 均可省略：

```bash
python scripts/check_h5.py generated_fractals/fractals.h5 --batch-size 2000
```

## CUDA 检查

```bash
docker compose run --rm diffusion-toybox python docker/verify_cuda.py
docker compose run --rm diffusion-toybox python docker/verify_tiny_training.py
```

如果 Docker 内的 `nvidia-smi` 或 `verify_cuda.py` 失败，需要先修宿主机 Docker/NVIDIA GPU 支持。
