from __future__ import annotations

import json
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm.auto import tqdm

from src.diffusion_toybox.config import TrainConfig, save_train_config
from src.diffusion_toybox.diffusion.checkpoint import load_checkpoint, save_checkpoint
from src.diffusion_toybox.diffusion.trainer import EDMTrainer
from src.diffusion_toybox.training.events import JsonlEventSink, RunningAverages, TrainingEventSink
from src.diffusion_toybox.training.factory import (
    count_model_parameters,
    create_dataloader,
    create_model,
    create_optimizer,
    create_scheduler,
    create_trainer,
    load_model_weights,
    make_generator,
    move_optimizer_state_to_device,
    resolve_device,
    seed_everything,
    sync_optimizer_lrs_from_scheduler,
)


@dataclass
class TrainingWorkspace:
    output_dir: Path
    samples_dir: Path
    checkpoints_dir: Path
    metrics_path: Path
    events_path: Path

    @classmethod
    def from_config(cls, config: TrainConfig) -> TrainingWorkspace:
        output_dir = Path(config.paths.output_dir)
        return cls(
            output_dir=output_dir,
            samples_dir=output_dir / "samples",
            checkpoints_dir=output_dir / "checkpoints",
            metrics_path=output_dir / "metrics.jsonl",
            events_path=output_dir / "events.jsonl",
        )

    def prepare(self, config: TrainConfig) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        save_train_config(self.output_dir / "config.yaml", config)


@dataclass
class TrainingComponents:
    dataloader: DataLoader
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    trainer: EDMTrainer
    scheduler: LambdaLR
    device: torch.device


def cycle_dataloader(dataloader: DataLoader) -> Iterable[Any]:
    while True:
        for batch in dataloader:
            yield batch


def append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + "\n")


def synchronize_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def sample_and_save(trainer: EDMTrainer, config: TrainConfig, step: int, samples_dir: Path) -> Path:
    samples_dir.mkdir(parents=True, exist_ok=True)
    generator = make_generator(config.runtime.sample_seed, trainer.device)
    image_size = config.image_size_square
    samples = trainer.sample(
        (config.outputs.sample_batch_size, 3, image_size, image_size),
        use_ema=config.outputs.sample_use_ema,
        generator=generator,
        clamp=True,
    )
    images = (samples.float().cpu() + 1.0) * 0.5
    images = images.clamp(0.0, 1.0)
    path = samples_dir / f"sample_step_{step:08d}.png"
    save_image(images, path, nrow=min(config.outputs.sample_nrow, config.outputs.sample_batch_size))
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
        "train_config": config.as_plain_dict(),
        "scheduler": scheduler.state_dict(),
        "lr": scheduler.get_last_lr(),
    }
    save_checkpoint(tmp_path, trainer.model, optimizer=optimizer, trainer=trainer, extra=extra)
    tmp_path.replace(path)


def create_training_components(config: TrainConfig) -> TrainingComponents:
    seed_everything(config.runtime.seed)
    device = resolve_device(config.runtime.device)
    dataloader = create_dataloader(config, device)
    model = create_model(config)

    if config.paths.init_from is not None:
        load_model_weights(config.paths.init_from, model, strict=config.paths.strict_init)
        print(f"Initialized model weights from: {config.paths.init_from}")

    optimizer = create_optimizer(model, config)
    trainer = create_trainer(model, optimizer, config, device)

    resume_payload: dict[str, Any] | None = None
    if config.paths.resume is not None:
        resume_payload = load_checkpoint(
            config.paths.resume,
            trainer.model,
            optimizer=optimizer,
            trainer=trainer,
            map_location="cpu",
        )
        move_optimizer_state_to_device(optimizer, device)
        print(f"Resumed training state from: {config.paths.resume}")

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

    return TrainingComponents(
        dataloader=dataloader,
        model=model,
        optimizer=optimizer,
        trainer=trainer,
        scheduler=scheduler,
        device=device,
    )


class TrainingEngine:
    def __init__(
        self,
        config: TrainConfig,
        workspace: TrainingWorkspace,
        components: TrainingComponents,
        events: TrainingEventSink,
    ):
        self.config = config
        self.workspace = workspace
        self.components = components
        self.events = events

    def _emit_setup(self) -> None:
        counts = count_model_parameters(self.components.model)
        payload: dict[str, Any] = {
            "device": str(self.components.device),
            "images": len(self.components.dataloader.dataset),
            "batch_size": self.config.data.batch_size,
            "gradient_accumulation_steps": self.config.data.gradient_accumulation_steps,
            "effective_batch_size": self.config.effective_batch_size,
            "total_steps": self.config.data.total_steps,
            "model_parameters": counts,
            "torch_compile_enabled": self.components.trainer.torch_compile_enabled,
            "torch_compile_skip_reason": self.components.trainer.torch_compile_skip_reason,
        }
        if self.components.device.type == "cuda":
            props = torch.cuda.get_device_properties(self.components.device)
            payload["cuda"] = {
                "name": props.name,
                "capability": f"{props.major}.{props.minor}",
                "memory_gib": props.total_memory / 1024**3,
            }
        self.events.emit("setup", payload, step=self.components.trainer.global_step)

    def _maybe_sample(self, step: int) -> None:
        if self.config.outputs.sample_every <= 0 or step % self.config.outputs.sample_every != 0:
            return
        path = sample_and_save(self.components.trainer, self.config, step, self.workspace.samples_dir)
        self.events.emit("sample", {"path": str(path)}, step=step)

    def _maybe_checkpoint(self, step: int) -> None:
        if self.config.outputs.save_every <= 0 or step % self.config.outputs.save_every != 0:
            return
        latest_path = self.workspace.checkpoints_dir / "latest.pt"
        step_path = self.workspace.checkpoints_dir / f"checkpoint_step_{step:08d}.pt"
        save_training_checkpoint(latest_path, self.components.trainer, self.components.optimizer, self.components.scheduler, self.config)
        save_training_checkpoint(step_path, self.components.trainer, self.components.optimizer, self.components.scheduler, self.config)
        self.events.emit("checkpoint", {"latest": str(latest_path), "path": str(step_path)}, step=step)

    def run(self) -> EDMTrainer:
        trainer = self.components.trainer
        device = self.components.device
        metrics = RunningAverages()
        train_generator = make_generator(self.config.runtime.seed + 1, device)
        data_iter = cycle_dataloader(self.components.dataloader)

        self._emit_setup()
        if trainer.global_step == 0 and self.config.outputs.sample_at_step_zero:
            path = sample_and_save(trainer, self.config, 0, self.workspace.samples_dir)
            self.events.emit("sample", {"path": str(path), "initial": True}, step=0)

        progress = tqdm(
            total=self.config.data.total_steps,
            initial=trainer.global_step,
            desc="optimizer steps",
            dynamic_ncols=True,
        )
        try:
            while trainer.global_step < self.config.data.total_steps:
                if self.config.runtime.profile_timing:
                    synchronize_if_cuda(device)
                    data_start = time.perf_counter()
                batch = next(data_iter)
                if self.config.runtime.profile_timing:
                    data_time_s = time.perf_counter() - data_start
                    synchronize_if_cuda(device)
                    train_start = time.perf_counter()
                logs = trainer.train_batch(batch, generator=train_generator)
                if self.config.runtime.profile_timing:
                    synchronize_if_cuda(device)
                    train_time_s = time.perf_counter() - train_start
                    logs["data_time_s"] = data_time_s
                    logs["train_time_s"] = train_time_s
                    logs["images_per_s"] = self.config.data.batch_size / max(train_time_s, 1.0e-12)
                metrics.update(logs)

                if not logs.get("optimizer_stepped", False):
                    continue

                step_lr = float(self.components.optimizer.param_groups[0]["lr"])
                self.components.scheduler.step()
                step = trainer.global_step
                next_lr = float(self.components.scheduler.get_last_lr()[0])
                progress.update(1)
                progress.set_postfix(
                    {
                        "loss": f"{float(logs['loss']):.4f}",
                        "lr": f"{step_lr:.2e}",
                        "sigma": f"{float(logs['sigma_mean']):.2f}",
                    }
                )

                if step % self.config.outputs.log_every == 0:
                    record: dict[str, Any] = {
                        "step": step,
                        "micro_step": logs.get("micro_step"),
                        "lr": step_lr,
                        "next_lr": next_lr,
                        "effective_batch_size": self.config.effective_batch_size,
                    }
                    record.update(metrics.as_dict())
                    append_jsonl(self.workspace.metrics_path, record)
                    self.events.emit("metrics", record, step=step)
                    metrics.reset()

                self._maybe_sample(step)
                self._maybe_checkpoint(step)
        except KeyboardInterrupt:
            interrupt_path = self.workspace.checkpoints_dir / f"interrupt_step_{trainer.global_step:08d}.pt"
            save_training_checkpoint(interrupt_path, trainer, self.components.optimizer, self.components.scheduler, self.config)
            self.events.emit("interrupted", {"checkpoint": str(interrupt_path)}, step=trainer.global_step)
            raise
        except Exception as exc:
            self.events.emit("error", {"message": str(exc), "class": exc.__class__.__name__}, step=trainer.global_step)
            raise
        finally:
            progress.close()

        if self.config.outputs.save_at_end:
            latest_path = self.workspace.checkpoints_dir / "latest.pt"
            final_path = self.workspace.checkpoints_dir / f"final_step_{trainer.global_step:08d}.pt"
            save_training_checkpoint(latest_path, trainer, self.components.optimizer, self.components.scheduler, self.config)
            save_training_checkpoint(final_path, trainer, self.components.optimizer, self.components.scheduler, self.config)
            self.events.emit("checkpoint", {"latest": str(latest_path), "path": str(final_path), "final": True}, step=trainer.global_step)

        self.events.emit("finished", {"step": trainer.global_step}, step=trainer.global_step)
        return trainer


def train(config: TrainConfig | Mapping[str, Any]) -> EDMTrainer:
    train_config = TrainConfig.from_mapping(dict(config) if not isinstance(config, TrainConfig) else config)
    workspace = TrainingWorkspace.from_config(train_config)
    workspace.prepare(train_config)
    event_sink = JsonlEventSink(workspace.events_path)
    components = create_training_components(train_config)
    engine = TrainingEngine(train_config, workspace, components, event_sink)
    return engine.run()
