ARG CUDA_VERSION=12.6.3
ARG UBUNTU_VERSION=24.04

FROM node:22-bookworm AS frontend-build

WORKDIR /workspace/frontend
COPY frontend/package.json frontend/pnpm-lock.yaml frontend/pnpm-workspace.yaml ./
RUN corepack enable && pnpm install --frozen-lockfile
COPY frontend ./
RUN pnpm run build

FROM nvidia/cuda:${CUDA_VERSION}-cudnn-devel-ubuntu${UBUNTU_VERSION} AS runtime

ARG PYTHON_VERSION=3.12
ARG PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cu126
ARG PYTORCH_PRE=false

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TORCH_CUDA_ARCH_LIST=8.9 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        git \
        ninja-build \
        python${PYTHON_VERSION} \
        python${PYTHON_VERSION}-dev \
        python${PYTHON_VERSION}-venv \
        python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/DiffusionToybox

COPY requirements.txt ./requirements.txt

RUN python${PYTHON_VERSION} -m venv /opt/venv \
    && /opt/venv/bin/python -m pip install --upgrade pip setuptools wheel \
    && if [ "${PYTORCH_PRE}" = "true" ]; then PRE_FLAG="--pre"; else PRE_FLAG=""; fi \
    && /opt/venv/bin/python -m pip install ${PRE_FLAG} --index-url ${PYTORCH_INDEX_URL} torch torchvision torchaudio \
    && /opt/venv/bin/python -m pip install -r requirements.txt

ENV PATH=/opt/venv/bin:${PATH} \
    DIFFUSION_TOYBOX_FRONTEND_DIST=/opt/diffusion-toybox-frontend

COPY . .
COPY --from=frontend-build /workspace/frontend/dist /opt/diffusion-toybox-frontend

CMD ["python", "docker/verify_cuda.py"]
