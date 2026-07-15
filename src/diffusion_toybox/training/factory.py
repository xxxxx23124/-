from __future__ import annotations

import math
import random
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Sampler

from src.diffusion_toybox.config import TrainConfig
from src.diffusion_toybox.data.fractal_dataset import FractalDataset
from src.diffusion_toybox.diffusion.config import EDMConfig, TorchCompileConfig
from src.diffusion_toybox.diffusion.trainer import EDMTrainer
from src.diffusion_toybox.models.transunet import DiffusionTransUNet, TransUNetConfig


class BalancedMixedBatchSampler(Sampler[list[int]]):
    """Yield batches containing equal full-image and mosaic virtual indices."""

    def __init__(self, base_length: int, batch_size: int, generator: torch.Generator):
        if base_length < 1:
            raise ValueError("base_length must be positive.")
        if batch_size < 2 or batch_size % 2 != 0:
            raise ValueError("Balanced mixed batches require a positive even batch_size.")
        self.base_length = int(base_length)
        self.batch_size = int(batch_size)
        self.generator = generator
        self.per_task = self.batch_size // 2

    def __len__(self) -> int:
        return self.base_length // self.per_task

    def __iter__(self):
        full_indices = torch.randperm(self.base_length, generator=self.generator).tolist()
        mosaic_indices = torch.randperm(self.base_length, generator=self.generator).tolist()
        usable = len(self) * self.per_task
        for offset in range(0, usable, self.per_task):
            batch = full_indices[offset:offset + self.per_task]
            batch.extend(
                index + self.base_length
                for index in mosaic_indices[offset:offset + self.per_task]
            )
            order = torch.randperm(self.batch_size, generator=self.generator).tolist()
            yield [batch[index] for index in order]


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed % (2**32 - 1))


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_generator(seed: int, device: torch.device | None = None) -> torch.Generator:
    if device is not None and device.type == "cuda":
        generator = torch.Generator(device=device)
    else:
        generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def create_dataloader(config: TrainConfig, device: torch.device) -> DataLoader:
    dataset = FractalDataset(
        root=config.paths.data_root,
        image_size=config.image_size_square,
        sample_mode=config.data.sample_mode,
        max_prompt_bytes=config.conditioning.max_prompt_bytes,
        random_horizontal_flip=config.data.random_horizontal_flip,
        random_geometric_augment=config.data.random_geometric_augment,
        bad_sample_policy=config.data.bad_sample_policy,
        max_bad_sample_retries=config.data.max_bad_sample_retries,
    )
    if len(dataset) == 0:
        raise RuntimeError("No training images were found. Check paths.data_root or generate the dataset first.")
    if len(dataset) < config.data.batch_size:
        raise RuntimeError(
            f"Dataset has {len(dataset)} images but batch_size={config.data.batch_size}; "
            "lower data.batch_size or provide more images."
        )

    loader_generator = make_generator(config.runtime.seed)
    loader_kwargs: dict[str, Any] = {
        "num_workers": config.data.num_workers,
        "pin_memory": config.data.pin_memory and device.type == "cuda",
        "worker_init_fn": seed_worker,
        "generator": loader_generator,
    }
    if config.data.sample_mode == "mixed":
        loader_kwargs["batch_sampler"] = BalancedMixedBatchSampler(
            dataset.base_length,
            config.data.batch_size,
            loader_generator,
        )
    else:
        loader_kwargs.update(
            {
                "batch_size": config.data.batch_size,
                "shuffle": True,
                "drop_last": True,
            }
        )
    if config.data.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = config.data.prefetch_factor
    return DataLoader(dataset, **loader_kwargs)


def create_model(config: TrainConfig) -> DiffusionTransUNet:
    model_values = config.model.model_dump()
    model_values["image_size"] = config.data.image_size
    model_values["collect_router_auxiliary_loss"] = config.edm.use_router_auxiliary_loss
    model_values.update(
        {
            "conditioning_enabled": config.conditioning.enabled,
            "text_max_length": config.conditioning.max_prompt_bytes,
            "text_dim": config.conditioning.text_dim,
            "text_layers": config.conditioning.text_layers,
            "text_heads": config.conditioning.text_heads,
            "text_ffn_mult": config.conditioning.text_ffn_mult,
        }
    )
    valid_names = {field.name for field in fields(TransUNetConfig)}
    overrides = {key: value for key, value in model_values.items() if key in valid_names}
    return DiffusionTransUNet(config=TransUNetConfig(**overrides))


def count_model_parameters(model: torch.nn.Module) -> dict[str, int]:
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "non_trainable": total - trainable,
    }


def create_optimizer(model: torch.nn.Module, config: TrainConfig) -> torch.optim.Optimizer:
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lower_name = name.lower()
        if param.ndim <= 1 or lower_name.endswith(".bias") or "norm" in lower_name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": config.optimizer.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    optimizer_kwargs: dict[str, Any] = {
        "lr": config.optimizer.lr,
        "betas": (config.optimizer.adam_beta1, config.optimizer.adam_beta2),
        "eps": config.optimizer.adam_eps,
    }
    if config.optimizer.adamw_foreach is not None:
        optimizer_kwargs["foreach"] = config.optimizer.adamw_foreach
    return torch.optim.AdamW(param_groups, **optimizer_kwargs)


def create_edm_config(config: TrainConfig) -> EDMConfig:
    return EDMConfig(
        sigma_data=config.edm.sigma_data,
        p_mean=config.edm.p_mean,
        p_std=config.edm.p_std,
        sigma_min=config.edm.sigma_min,
        sigma_max=config.edm.sigma_max,
        rho=config.edm.rho,
        num_steps=config.edm.sample_num_steps,
        s_churn=config.edm.s_churn,
        s_min=config.edm.s_min,
        s_max=config.edm.s_max,
        s_noise=config.edm.s_noise,
        noise_conditioning=config.edm.noise_conditioning,
        clamp_training_sigmas=config.edm.clamp_training_sigmas,
        use_ortho_auxiliary_loss=config.edm.use_ortho_auxiliary_loss,
        use_router_auxiliary_loss=config.edm.use_router_auxiliary_loss,
        gradient_accumulation_steps=config.data.gradient_accumulation_steps,
        max_grad_norm=config.optimizer.max_grad_norm,
        ema_decay=config.edm.ema_decay,
        channels_last=config.runtime.channels_last,
        allow_tf32=config.runtime.allow_tf32,
        image_key=config.edm.image_key,
        non_blocking_to_device=config.edm.non_blocking_to_device,
        condition_dropout=config.conditioning.condition_dropout,
        guidance_scale=config.conditioning.guidance_scale,
        torch_compile=TorchCompileConfig(
            enabled=config.runtime.torch_compile,
            backend=config.runtime.compile_backend,
            mode=config.runtime.compile_mode,
            fullgraph=config.runtime.compile_fullgraph,
            dynamic=config.runtime.compile_dynamic,
            require_cuda=config.runtime.compile_require_cuda,
            disable_on_windows=config.runtime.compile_disable_on_windows,
            suppress_errors=config.runtime.compile_suppress_errors,
            fallback_to_eager=config.runtime.compile_fallback_to_eager,
            warn_on_skip=config.runtime.compile_warn_on_skip,
        ),
    )


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    config: TrainConfig,
    *,
    last_epoch: int = -1,
) -> LambdaLR:
    for group in optimizer.param_groups:
        group.setdefault("initial_lr", config.optimizer.lr)

    def lr_lambda(step: int) -> float:
        if config.optimizer.warmup_steps > 0 and step < config.optimizer.warmup_steps:
            return float(step + 1) / float(config.optimizer.warmup_steps)
        if config.data.total_steps <= config.optimizer.warmup_steps:
            return 1.0
        progress = (step - config.optimizer.warmup_steps) / max(
            config.data.total_steps - config.optimizer.warmup_steps,
            1,
        )
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return config.optimizer.min_lr_ratio + (1.0 - config.optimizer.min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=last_epoch)


def move_optimizer_state_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if torch.is_tensor(value):
                state[key] = value.to(device=device)


def sync_optimizer_lrs_from_scheduler(optimizer: torch.optim.Optimizer, scheduler: LambdaLR) -> None:
    for group, lr in zip(optimizer.param_groups, scheduler.get_last_lr(), strict=False):
        group["lr"] = lr


def load_model_weights(path: str | Path, model: torch.nn.Module, *, strict: bool = True) -> None:
    payload = torch.load(Path(path), map_location="cpu")
    if isinstance(payload, dict) and "model" in payload:
        state_dict = payload["model"]
    elif isinstance(payload, dict) and "state_dict" in payload:
        state_dict = payload["state_dict"]
    else:
        state_dict = payload
    missing, unexpected = model.load_state_dict(state_dict, strict=strict)
    if missing or unexpected:
        print(f"Loaded with missing keys={len(missing)}, unexpected keys={len(unexpected)}")


def create_trainer(model: torch.nn.Module, optimizer: torch.optim.Optimizer, config: TrainConfig, device: torch.device) -> EDMTrainer:
    return EDMTrainer(model, optimizer, create_edm_config(config), device=device)
