# DiffusionToybox

DiffusionToybox 是一个面向分形叶子图像的 EDM 扩散模型训练和本地实验面板。现在的结构分成三层：清晰拆分的训练/EDM 核心、FastAPI 后端、Vite React + TypeScript 前端。

## 项目结构

- `configs/defaults/train.yaml`：默认训练配置。
- `src/diffusion_toybox/config/`：Pydantic 训练配置、YAML I/O 和 UI schema。
- `src/diffusion_toybox/diffusion/`：EDM 配置、preconditioning、loss、sampler、EMA、compile、checkpoint、trainer。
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

旧入口仍可用：

```bash
python main.py configs/defaults/train.yaml
python main.py --web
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

## 训练输出

每个 run 的输出目录包括：

- `config.yaml`：实际使用的配置快照。
- `events.jsonl`：结构化训练事件。
- `metrics.jsonl`：周期指标。
- `samples/`：采样图片。
- `checkpoints/`：latest、step、final 或 interrupt checkpoint。
- `web/launch_config.yaml`：Web 启动该 run 的配置。
- `web/train.log`：训练 stdout/stderr。

## 测试

Python 测试：

```bash
python -m unittest discover -s tests
```

前端类型和构建验证：

```bash
cd frontend
pnpm run build
```

## CUDA 检查

```bash
docker compose run --rm diffusion-toybox python docker/verify_cuda.py
```

如果 Docker 内的 `nvidia-smi` 或 `verify_cuda.py` 失败，需要先修宿主机 Docker/NVIDIA GPU 支持。
