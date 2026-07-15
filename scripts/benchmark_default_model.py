from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.diffusion_toybox.config import TrainConfig  # noqa: E402
from src.diffusion_toybox.diffusion.losses import (  # noqa: E402
    edm_loss,
    get_auxiliary_losses,
)
from src.diffusion_toybox.diffusion.preconditioning import EDMPrecond  # noqa: E402
from src.diffusion_toybox.diffusion.runtime import (  # noqa: E402
    set_tf32_enabled,
    to_channels_last_4d,
)
from src.diffusion_toybox.training.factory import (  # noqa: E402
    count_model_parameters,
    create_edm_config,
    create_model,
    create_optimizer,
)

GIB = 1024**3
MAX_ALLOCATED_GIB = 12.5
MAX_RESERVED_GIB = 14.5
MIN_FREE_GIB = 0.5
MIN_IMAGES_PER_SECOND = 8.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one default FP32 AdamW step and enforce the 16GB gate.")
    parser.add_argument("--config", type=Path, default=None, help="Training YAML; defaults to the canonical config.")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional benchmark-only batch override.")
    parser.add_argument("--no-enforce", action="store_true", help="Report results without a failing exit status.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the 16GB memory benchmark.")

    config = TrainConfig.from_file(args.config)
    if args.batch_size is not None:
        if args.batch_size < 1:
            raise SystemExit("--batch-size must be positive.")
        config.data.batch_size = args.batch_size
    config.runtime.torch_compile = False

    set_tf32_enabled(config.runtime.allow_tf32)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")

    model = create_model(config).to(device=device, dtype=torch.float32)
    if config.runtime.channels_last:
        to_channels_last_4d(model)
    optimizer = create_optimizer(model, config)
    edm_config = create_edm_config(config)
    denoiser = EDMPrecond(model, edm_config)

    image_size = config.image_size_square
    images = torch.randn(config.data.batch_size, 3, image_size, image_size, device=device)
    if config.runtime.channels_last:
        images = images.contiguous(memory_format=torch.channels_last)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    started = time.perf_counter()

    denoising_loss, _ = edm_loss(denoiser, images, edm_config)
    auxiliary_loss, _ = get_auxiliary_losses(model, edm_config, device, torch.float32)
    total_loss = denoising_loss + auxiliary_loss
    total_loss.backward()
    optimizer.step()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started

    peak_allocated = torch.cuda.max_memory_allocated(device) / GIB
    peak_reserved = torch.cuda.max_memory_reserved(device) / GIB
    images_per_second = config.data.batch_size / elapsed

    optimizer.zero_grad(set_to_none=True)
    del total_loss, auxiliary_loss, denoising_loss, images
    torch.cuda.synchronize(device)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    free_gib = free_bytes / GIB

    checks = {
        "allocated": peak_allocated <= MAX_ALLOCATED_GIB,
        "reserved": peak_reserved <= MAX_RESERVED_GIB,
        "free": free_gib >= MIN_FREE_GIB,
        "throughput": images_per_second >= MIN_IMAGES_PER_SECOND,
    }
    result = {
        "device": torch.cuda.get_device_name(device),
        "parameters": count_model_parameters(model)["total"],
        "batch_size": config.data.batch_size,
        "gradient_checkpointing": config.model.gradient_checkpointing,
        "elapsed_seconds": elapsed,
        "images_per_second": images_per_second,
        "peak_allocated_gib": peak_allocated,
        "peak_reserved_gib": peak_reserved,
        "free_after_step_gib": free_gib,
        "device_total_gib": total_bytes / GIB,
        "checks": checks,
        "passed": all(checks.values()),
    }
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] or args.no_enforce else 1


if __name__ == "__main__":
    raise SystemExit(main())
