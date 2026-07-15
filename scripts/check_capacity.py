from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.diffusion_toybox.config import TrainConfig  # noqa: E402
from src.diffusion_toybox.data.fractal_dataset import FractalDataset  # noqa: E402
from src.diffusion_toybox.diffusion.losses import (  # noqa: E402
    edm_loss,
    get_auxiliary_losses,
    sample_training_sigmas,
)
from src.diffusion_toybox.diffusion.preconditioning import EDMPrecond  # noqa: E402
from src.diffusion_toybox.diffusion.runtime import (  # noqa: E402
    set_tf32_enabled,
    to_channels_last_4d,
)
from src.diffusion_toybox.training.factory import (  # noqa: E402
    create_edm_config,
    create_model,
    create_optimizer,
    resolve_device,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the fixed balanced 256-sample capacity gate.")
    parser.add_argument("--config", type=Path, default=None, help="Training YAML; defaults to the canonical config.")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--sample-count", type=int, default=256)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON result path.")
    return parser.parse_args()


def _stack_samples(samples: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {key: torch.stack([sample[key] for sample in samples]) for key in samples[0]}


def _fixed_balanced_batches(config: TrainConfig, sample_count: int) -> list[dict[str, torch.Tensor]]:
    if sample_count < 2 or sample_count % 2 != 0:
        raise ValueError("sample_count must be a positive even number.")
    if config.data.batch_size < 2 or config.data.batch_size % 2 != 0:
        raise ValueError("capacity-check batch_size must be even.")

    dataset = FractalDataset(
        root=config.paths.data_root,
        image_size=config.image_size_square,
        sample_mode="mixed",
        max_prompt_bytes=config.conditioning.max_prompt_bytes,
        random_horizontal_flip=False,
        random_geometric_augment=False,
        bad_sample_policy=config.data.bad_sample_policy,
        max_bad_sample_retries=config.data.max_bad_sample_retries,
    )
    per_task = sample_count // 2
    if dataset.base_length < per_task:
        raise ValueError(f"capacity gate needs at least {per_task} base images, found {dataset.base_length}.")

    try:
        samples: list[dict[str, torch.Tensor]] = []
        for index in range(per_task):
            samples.append(dataset[index])
            samples.append(dataset[index + dataset.base_length])
    finally:
        dataset.close()

    return [
        _stack_samples(samples[offset:offset + config.data.batch_size])
        for offset in range(0, len(samples), config.data.batch_size)
    ]


def main() -> int:
    args = parse_args()
    if args.steps < 200:
        raise SystemExit("--steps must be at least 200 so both 100-step windows are defined.")

    config = TrainConfig.from_file(args.config)
    config.data.sample_mode = "mixed"
    config.data.random_horizontal_flip = False
    config.data.random_geometric_augment = False
    config.data.gradient_accumulation_steps = 1
    config.conditioning.condition_dropout = 0.0
    config.edm.ema_decay = None
    config.runtime.torch_compile = False

    seed_everything(config.runtime.seed)
    random.seed(config.runtime.seed)
    batches = _fixed_balanced_batches(config, args.sample_count)
    device = resolve_device(config.runtime.device)
    if device.type == "cuda":
        set_tf32_enabled(config.runtime.allow_tf32)
        torch.set_float32_matmul_precision("high")

    model = create_model(config).to(device=device, dtype=torch.float32)
    if config.runtime.channels_last and device.type == "cuda":
        to_channels_last_4d(model)
    model.train()
    optimizer = create_optimizer(model, config)
    edm_config = create_edm_config(config)
    denoiser = EDMPrecond(model, edm_config)

    fixed_generator = torch.Generator().manual_seed(config.runtime.seed + 1)
    fixed_noise = [torch.randn(batch["images"].shape, generator=fixed_generator) for batch in batches]
    fixed_sigmas = [
        sample_training_sigmas(len(batch["images"]), edm_config, torch.device("cpu"), torch.float32, fixed_generator)
        for batch in batches
    ]
    full_losses: list[float] = []
    mosaic_losses: list[float] = []

    for step in range(args.steps):
        batch_index = step % len(batches)
        batch = batches[batch_index]
        images = batch["images"].to(device=device, dtype=torch.float32)
        if config.runtime.channels_last and device.type == "cuda":
            images = images.contiguous(memory_format=torch.channels_last)
        token_ids = batch["token_ids"].to(device=device)
        token_mask = batch["token_mask"].to(device=device)
        task_ids = batch["task_ids"].to(device=device)
        noise = fixed_noise[batch_index].to(device=device)
        sigmas = fixed_sigmas[batch_index].to(device=device)

        optimizer.zero_grad(set_to_none=True)
        loss, logs = edm_loss(
            denoiser,
            images,
            edm_config,
            noise=noise,
            sigmas=sigmas,
            token_ids=token_ids,
            token_mask=token_mask,
            task_ids=task_ids,
        )
        auxiliary_loss, _ = get_auxiliary_losses(model, edm_config, device, torch.float32)
        (loss + auxiliary_loss).backward()
        if edm_config.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), edm_config.max_grad_norm)
        optimizer.step()

        full_losses.append(float(logs["denoising_loss_full_image"].cpu()))
        mosaic_losses.append(float(logs["denoising_loss_mosaic_2x2"].cpu()))
        if (step + 1) % 100 == 0:
            print(
                f"step={step + 1} full={full_losses[-1]:.6f} mosaic={mosaic_losses[-1]:.6f}",
                flush=True,
            )

    initial_full = sum(full_losses[:100]) / 100
    final_full = sum(full_losses[-100:]) / 100
    initial_mosaic = sum(mosaic_losses[:100]) / 100
    final_mosaic = sum(mosaic_losses[-100:]) / 100
    result = {
        "steps": args.steps,
        "sample_count": args.sample_count,
        "initial_100_full_image": initial_full,
        "final_100_full_image": final_full,
        "full_image_ratio": final_full / initial_full,
        "initial_100_mosaic": initial_mosaic,
        "final_100_mosaic": final_mosaic,
        "mosaic_ratio": final_mosaic / initial_mosaic,
    }
    result["passed"] = result["full_image_ratio"] < 0.5 and result["mosaic_ratio"] < 0.5
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
