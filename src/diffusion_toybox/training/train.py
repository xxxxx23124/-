from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm.auto import tqdm

from src.diffusion_toybox.config.loader import flatten_train_config, load_train_config_dict
from src.diffusion_toybox.diffusion.edm import EDMConfig, EDMTrainer, TorchCompileConfig, load_checkpoint, save_checkpoint
from src.diffusion_toybox.data.fractal_dataset import FractalDataset
from src.diffusion_toybox.models.transunet import DiffusionTransUNet, TransUNetConfig

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy is listed in requirements.
    np = None


_TUPLE_CONFIG_FIELDS = {
    "image_size",
    "rope_max_size",
    "encoder_channels",
    "encoder_blocks",
    "decoder_blocks",
    "decoder_channels",
    "encoder_attn_levels",
    "decoder_attn_levels",
    "sigma_cond_conv_roles",
}


def _coerce_tuple_config_values(values: dict[str, Any]) -> dict[str, Any]:
    values = dict(values)
    for name in _TUPLE_CONFIG_FIELDS:
        value = values.get(name)
        if isinstance(value, list):
            values[name] = tuple(value)
    return values


def _square_image_size(image_size: int | tuple[int, int]) -> int:
    if isinstance(image_size, int):
        return image_size
    height, width = image_size
    if height != width:
        raise ValueError("The current training dataset pipeline expects a square image_size.")
    return int(height)


@dataclass
class TrainConfig:
    data_root: str | None
    output_dir: str
    resume: str | None
    init_from: str | None
    strict_init: bool

    image_size: int | tuple[int, int]
    total_steps: int
    batch_size: int
    gradient_accumulation_steps: int
    num_workers: int
    pin_memory: bool
    prefetch_factor: int
    random_horizontal_flip: bool
    random_geometric_augment: bool

    lr: float
    min_lr_ratio: float
    warmup_steps: int
    weight_decay: float
    adam_beta1: float
    adam_beta2: float
    adam_eps: float
    adamw_foreach: bool | None
    max_grad_norm: float | None

    sigma_data: float
    p_mean: float
    p_std: float
    sigma_min: float
    sigma_max: float
    rho: float
    sample_num_steps: int
    s_churn: float
    s_min: float
    s_max: float
    s_noise: float
    noise_conditioning: str
    clamp_training_sigmas: bool
    ema_decay: float | None
    use_ortho_auxiliary_loss: bool
    use_router_auxiliary_loss: bool
    image_key: str | None
    non_blocking_to_device: bool

    sigma_emb_dim: int
    sigma_hidden_dim: int
    sigma_layers: int
    sigma_fourier_scale: float
    num_experts: int
    attn_head_dim: int
    rope_base: float
    rope_max_size: int | tuple[int, int] | None
    groups: int
    dense_inc: int
    dual_path_expansion_ratio: int
    stem_channels: int
    encoder_channels: tuple[int, ...]
    encoder_blocks: tuple[int, ...]
    decoder_blocks: tuple[int, ...]
    decoder_channels: tuple[int, ...] | None
    bottleneck_channels: int
    bottleneck_inner_channels: int
    bottleneck_layers: int
    bottleneck_heads: int
    bottleneck_ffn_mult: float
    encoder_attn_levels: tuple[int, ...]
    decoder_attn_levels: tuple[int, ...]
    encoder_attn_heads: int
    decoder_attn_heads: int
    ortho_weight: float
    router_temperature: float
    router_balance_weight: float
    router_entropy_weight: float
    sigma_cond_conv_roles: tuple[str, ...]
    gradient_checkpointing: bool

    allow_tf32: bool
    channels_last: bool
    torch_compile: bool
    compile_backend: str | None
    compile_mode: str | None
    compile_fullgraph: bool
    compile_dynamic: bool | None
    compile_require_cuda: bool
    compile_disable_on_windows: bool
    compile_suppress_errors: bool
    compile_fallback_to_eager: bool
    compile_warn_on_skip: bool
    seed: int
    sample_seed: int
    device: str
    profile_timing: bool

    log_every: int
    sample_every: int
    save_every: int
    sample_at_step_zero: bool
    sample_batch_size: int
    sample_nrow: int
    sample_use_ema: bool
    save_at_end: bool

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> TrainConfig:
        values = flatten_train_config(config) if any(isinstance(v, Mapping) for v in config.values()) else dict(config)
        values = _coerce_tuple_config_values(values)
        valid_names = {field.name for field in fields(cls)}
        missing = sorted(valid_names - values.keys())
        if missing:
            raise ValueError(f"Train config is missing required fields: {', '.join(missing)}")
        return cls(**{key: values[key] for key in valid_names})

    @classmethod
    def from_file(cls, path: str | Path | None = None) -> TrainConfig:
        return cls.from_mapping(load_train_config_dict(path))

    @property
    def effective_batch_size(self) -> int:
        return self.batch_size * self.gradient_accumulation_steps

    def validate(self) -> None:
        if self.resume and self.init_from:
            raise ValueError("Use either resume or init_from, not both.")
        image_size = _square_image_size(self.image_size)
        if image_size <= 0:
            raise ValueError("image_size must be positive.")
        if self.total_steps < 1:
            raise ValueError("total_steps must be at least 1.")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        if self.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be at least 1.")
        if self.num_workers < 0:
            raise ValueError("num_workers must be non-negative.")
        if self.prefetch_factor < 1:
            raise ValueError("prefetch_factor must be at least 1.")
        if self.lr <= 0:
            raise ValueError("lr must be positive.")
        if not (0.0 <= self.min_lr_ratio <= 1.0):
            raise ValueError("min_lr_ratio must be in [0, 1].")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative.")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative.")
        if not (0.0 <= self.adam_beta1 < 1.0 and 0.0 <= self.adam_beta2 < 1.0):
            raise ValueError("Adam betas must be in [0, 1).")
        if self.adam_eps <= 0:
            raise ValueError("adam_eps must be positive.")
        if self.max_grad_norm is not None and self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive when set.")
        if self.ema_decay is not None and not (0.0 <= self.ema_decay < 1.0):
            raise ValueError("ema_decay must be in [0, 1) or None.")
        if self.log_every < 1:
            raise ValueError("log_every must be at least 1.")
        if self.sample_every < 0 or self.save_every < 0:
            raise ValueError("sample_every and save_every must be non-negative.")
        if self.sample_batch_size < 1:
            raise ValueError("sample_batch_size must be at least 1.")
        if self.sample_nrow < 1:
            raise ValueError("sample_nrow must be at least 1.")


class RunningAverages:
    def __init__(self) -> None:
        self.totals: dict[str, float] = {}
        self.counts: dict[str, int] = {}

    def update(self, logs: Mapping[str, Any]) -> None:
        skip = {"global_step", "micro_step", "accumulated_steps", "optimizer_stepped"}
        for key, value in logs.items():
            if key in skip or isinstance(value, bool):
                continue
            if isinstance(value, (int, float)):
                self.totals[key] = self.totals.get(key, 0.0) + float(value)
                self.counts[key] = self.counts.get(key, 0) + 1

    def as_dict(self) -> dict[str, float]:
        return {
            f"mean_{key}": total / max(self.counts.get(key, 1), 1)
            for key, total in self.totals.items()
        }

    def reset(self) -> None:
        self.totals.clear()
        self.counts.clear()


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if np is not None:
        np.random.seed(seed % (2**32 - 1))


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    if np is not None:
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
        root=config.data_root,
        image_size=_square_image_size(config.image_size),
        random_horizontal_flip=config.random_horizontal_flip,
        random_geometric_augment=config.random_geometric_augment,
    )
    if len(dataset) == 0:
        raise RuntimeError("No training images were found. Check paths.data_root or generate the dataset first.")
    if len(dataset) < config.batch_size:
        raise RuntimeError(
            f"Dataset has {len(dataset)} images but batch_size={config.batch_size}; "
            "lower data.batch_size or provide more images."
        )

    loader_kwargs: dict[str, Any] = {
        "batch_size": config.batch_size,
        "shuffle": True,
        "drop_last": True,
        "num_workers": config.num_workers,
        "pin_memory": config.pin_memory and device.type == "cuda",
        "worker_init_fn": seed_worker,
        "generator": make_generator(config.seed),
    }
    if config.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = config.prefetch_factor
    return DataLoader(dataset, **loader_kwargs)


def create_model(config: TrainConfig) -> DiffusionTransUNet:
    overrides = {
        field.name: getattr(config, field.name)
        for field in fields(TransUNetConfig)
        if hasattr(config, field.name)
    }
    overrides["collect_router_auxiliary_loss"] = config.use_router_auxiliary_loss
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
        {"params": decay_params, "weight_decay": config.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    optimizer_kwargs: dict[str, Any] = {
        "lr": config.lr,
        "betas": (config.adam_beta1, config.adam_beta2),
        "eps": config.adam_eps,
    }
    if config.adamw_foreach is not None:
        optimizer_kwargs["foreach"] = config.adamw_foreach
    return torch.optim.AdamW(param_groups, **optimizer_kwargs)


def create_edm_config(config: TrainConfig) -> EDMConfig:
    return EDMConfig(
        sigma_data=config.sigma_data,
        p_mean=config.p_mean,
        p_std=config.p_std,
        sigma_min=config.sigma_min,
        sigma_max=config.sigma_max,
        rho=config.rho,
        num_steps=config.sample_num_steps,
        s_churn=config.s_churn,
        s_min=config.s_min,
        s_max=config.s_max,
        s_noise=config.s_noise,
        noise_conditioning=config.noise_conditioning,
        clamp_training_sigmas=config.clamp_training_sigmas,
        use_ortho_auxiliary_loss=config.use_ortho_auxiliary_loss,
        use_router_auxiliary_loss=config.use_router_auxiliary_loss,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        max_grad_norm=config.max_grad_norm,
        ema_decay=config.ema_decay,
        channels_last=config.channels_last,
        allow_tf32=config.allow_tf32,
        image_key=config.image_key,
        non_blocking_to_device=config.non_blocking_to_device,
        torch_compile=TorchCompileConfig(
            enabled=config.torch_compile,
            backend=config.compile_backend,
            mode=config.compile_mode,
            fullgraph=config.compile_fullgraph,
            dynamic=config.compile_dynamic,
            require_cuda=config.compile_require_cuda,
            disable_on_windows=config.compile_disable_on_windows,
            suppress_errors=config.compile_suppress_errors,
            fallback_to_eager=config.compile_fallback_to_eager,
            warn_on_skip=config.compile_warn_on_skip,
        ),
    )


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    config: TrainConfig,
    *,
    last_epoch: int = -1,
) -> LambdaLR:
    for group in optimizer.param_groups:
        group.setdefault("initial_lr", config.lr)

    def lr_lambda(step: int) -> float:
        if config.warmup_steps > 0 and step < config.warmup_steps:
            return float(step + 1) / float(config.warmup_steps)
        if config.total_steps <= config.warmup_steps:
            return 1.0
        progress = (step - config.warmup_steps) / max(config.total_steps - config.warmup_steps, 1)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return config.min_lr_ratio + (1.0 - config.min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=last_epoch)


def move_optimizer_state_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if torch.is_tensor(value):
                state[key] = value.to(device=device)


def synchronize_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def sync_optimizer_lrs_from_scheduler(optimizer: torch.optim.Optimizer, scheduler: LambdaLR) -> None:
    for group, lr in zip(optimizer.param_groups, scheduler.get_last_lr()):
        group["lr"] = lr


def load_model_weights(path: str | Path, model: torch.nn.Module, *, strict: bool = True) -> None:
    payload = torch.load(Path(path), map_location="cpu")
    if isinstance(payload, Mapping) and "model" in payload:
        state_dict = payload["model"]
    elif isinstance(payload, Mapping) and "state_dict" in payload:
        state_dict = payload["state_dict"]
    else:
        state_dict = payload
    missing, unexpected = model.load_state_dict(state_dict, strict=strict)
    if missing or unexpected:
        print(f"Loaded with missing keys={len(missing)}, unexpected keys={len(unexpected)}")


def cycle_dataloader(dataloader: DataLoader):
    while True:
        for batch in dataloader:
            yield batch


def append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + "\n")


def save_config(config: TrainConfig, output_dir: Path) -> None:
    with (output_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(config), f, indent=2, ensure_ascii=True, sort_keys=True)


@torch.no_grad()
def sample_and_save(trainer: EDMTrainer, config: TrainConfig, step: int, samples_dir: Path) -> Path:
    samples_dir.mkdir(parents=True, exist_ok=True)
    generator = make_generator(config.sample_seed, trainer.device)
    image_size = _square_image_size(config.image_size)
    samples = trainer.sample(
        (config.sample_batch_size, 3, image_size, image_size),
        use_ema=config.sample_use_ema,
        generator=generator,
        clamp=True,
    )
    images = (samples.float().cpu() + 1.0) * 0.5
    images = images.clamp(0.0, 1.0)
    path = samples_dir / f"sample_step_{step:08d}.png"
    save_image(images, path, nrow=min(config.sample_nrow, config.sample_batch_size))
    return path


def save_training_checkpoint(
    path: Path,
    trainer: EDMTrainer,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    config: TrainConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    extra = {
        "step": trainer.global_step,
        "train_config": asdict(config),
        "scheduler": scheduler.state_dict(),
        "lr": scheduler.get_last_lr(),
    }
    save_checkpoint(tmp_path, trainer.model, optimizer=optimizer, trainer=trainer, extra=extra)
    tmp_path.replace(path)


def maybe_sample(trainer: EDMTrainer, config: TrainConfig, step: int, samples_dir: Path) -> None:
    if config.sample_every > 0 and step % config.sample_every == 0:
        path = sample_and_save(trainer, config, step, samples_dir)
        print(f"Saved sample: {path}")


def maybe_checkpoint(
    trainer: EDMTrainer,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    config: TrainConfig,
    step: int,
    checkpoints_dir: Path,
) -> None:
    if config.save_every <= 0 or step % config.save_every != 0:
        return
    latest_path = checkpoints_dir / "latest.pt"
    step_path = checkpoints_dir / f"checkpoint_step_{step:08d}.pt"
    save_training_checkpoint(latest_path, trainer, optimizer, scheduler, config)
    save_training_checkpoint(step_path, trainer, optimizer, scheduler, config)
    print(f"Saved checkpoint: {step_path}")


def train(config: TrainConfig) -> EDMTrainer:
    config.validate()
    seed_everything(config.seed)

    output_dir = Path(config.output_dir)
    samples_dir = output_dir / "samples"
    checkpoints_dir = output_dir / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, output_dir)

    device = resolve_device(config.device)
    dataloader = create_dataloader(config, device)
    model = create_model(config)

    if config.init_from is not None:
        load_model_weights(config.init_from, model, strict=config.strict_init)
        print(f"Initialized model weights from: {config.init_from}")

    parameter_counts = count_model_parameters(model)
    print(
        "Model parameters: "
        f"total={parameter_counts['total']:,}, "
        f"trainable={parameter_counts['trainable']:,}, "
        f"non_trainable={parameter_counts['non_trainable']:,}"
    )

    optimizer = create_optimizer(model, config)
    trainer = EDMTrainer(model, optimizer, create_edm_config(config), device=device)

    resume_payload: dict[str, Any] | None = None
    if config.resume is not None:
        resume_payload = load_checkpoint(
            config.resume,
            trainer.model,
            optimizer=optimizer,
            trainer=trainer,
            map_location="cpu",
        )
        move_optimizer_state_to_device(optimizer, device)
        print(f"Resumed training state from: {config.resume}")

    scheduler = create_scheduler(
        optimizer,
        config,
        last_epoch=max(trainer.global_step - 1, -1),
    )
    if resume_payload is not None:
        scheduler_state = resume_payload.get("extra", {}).get("scheduler")
        if scheduler_state is not None:
            scheduler.load_state_dict(scheduler_state)
            sync_optimizer_lrs_from_scheduler(optimizer, scheduler)

    print(
        "Training setup: "
        f"device={device}, images={len(dataloader.dataset)}, "
        f"batch={config.batch_size}, grad_accum={config.gradient_accumulation_steps}, "
        f"effective_batch={config.effective_batch_size}, total_steps={config.total_steps}"
    )
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        print(
            "CUDA device: "
            f"{props.name}, capability={props.major}.{props.minor}, "
            f"memory={props.total_memory / 1024 ** 3:.2f} GiB"
        )
    print(
        "Runtime flags: "
        f"torch_compile={config.torch_compile}, compile_mode={config.compile_mode}, "
        f"compile_suppress_errors={config.compile_suppress_errors}, "
        f"gradient_checkpointing={config.gradient_checkpointing}, "
        f"channels_last={config.channels_last}, allow_tf32={config.allow_tf32}, "
        f"profile_timing={config.profile_timing}"
    )
    if not trainer.torch_compile_enabled and trainer.torch_compile_skip_reason:
        print(f"torch.compile skipped: {trainer.torch_compile_skip_reason}")
    elif trainer.torch_compile_enabled:
        print("torch.compile enabled for training denoiser")

    if trainer.global_step == 0 and config.sample_at_step_zero:
        path = sample_and_save(trainer, config, 0, samples_dir)
        print(f"Saved initial sample: {path}")

    train_generator = make_generator(config.seed + 1, device)
    metrics = RunningAverages()
    log_path = output_dir / "metrics.jsonl"
    data_iter = cycle_dataloader(dataloader)

    progress = tqdm(
        total=config.total_steps,
        initial=trainer.global_step,
        desc="optimizer steps",
        dynamic_ncols=True,
    )
    try:
        while trainer.global_step < config.total_steps:
            if config.profile_timing:
                synchronize_if_cuda(device)
                data_start = time.perf_counter()
            batch = next(data_iter)
            if config.profile_timing:
                data_time_s = time.perf_counter() - data_start
                synchronize_if_cuda(device)
                train_start = time.perf_counter()
            logs = trainer.train_batch(batch, generator=train_generator)
            if config.profile_timing:
                synchronize_if_cuda(device)
                train_time_s = time.perf_counter() - train_start
                logs["data_time_s"] = data_time_s
                logs["train_time_s"] = train_time_s
                logs["images_per_s"] = config.batch_size / max(train_time_s, 1.0e-12)
            metrics.update(logs)

            if not logs.get("optimizer_stepped", False):
                continue

            scheduler.step()
            step = trainer.global_step
            current_lr = scheduler.get_last_lr()[0]
            progress.update(1)
            postfix = {
                "loss": f"{float(logs['loss']):.4f}",
                "lr": f"{current_lr:.2e}",
                "sigma": f"{float(logs['sigma_mean']):.2f}",
            }
            if config.profile_timing:
                postfix["train_s"] = f"{float(logs['train_time_s']):.3f}"
                postfix["img_s"] = f"{float(logs['images_per_s']):.1f}"
            progress.set_postfix(postfix)

            if step % config.log_every == 0:
                record: dict[str, Any] = {
                    "step": step,
                    "micro_step": logs.get("micro_step"),
                    "lr": current_lr,
                    "effective_batch_size": config.effective_batch_size,
                }
                record.update(metrics.as_dict())
                append_jsonl(log_path, record)
                metrics.reset()

            maybe_sample(trainer, config, step, samples_dir)
            maybe_checkpoint(trainer, optimizer, scheduler, config, step, checkpoints_dir)
    except KeyboardInterrupt:
        interrupt_path = checkpoints_dir / f"interrupt_step_{trainer.global_step:08d}.pt"
        save_training_checkpoint(interrupt_path, trainer, optimizer, scheduler, config)
        print(f"Interrupted. Saved checkpoint: {interrupt_path}")
        raise
    finally:
        progress.close()

    if config.save_at_end:
        latest_path = checkpoints_dir / "latest.pt"
        final_path = checkpoints_dir / f"final_step_{trainer.global_step:08d}.pt"
        save_training_checkpoint(latest_path, trainer, optimizer, scheduler, config)
        save_training_checkpoint(final_path, trainer, optimizer, scheduler, config)
        print(f"Saved final checkpoint: {final_path}")

    return trainer