from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Iterator, Mapping, Sized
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
from src.diffusion_toybox.models.transunet.conditioning import (
    FULL_IMAGE_TASK_ID,
    MOSAIC_2X2_TASK_ID,
    BytePromptTokenizer,
)
from src.diffusion_toybox.training.events import (
    JsonlEventSink,
    RunningAverages,
    TrainingEventSink,
)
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
from src.diffusion_toybox.web.contracts import ControlCommandType


@dataclass
class TrainingWorkspace:
    output_dir: Path
    samples_dir: Path
    checkpoints_dir: Path
    metrics_path: Path
    events_path: Path
    control_path: Path

    @classmethod
    def from_config(cls, config: TrainConfig) -> TrainingWorkspace:
        output_dir = Path(config.paths.output_dir)
        return cls(
            output_dir=output_dir,
            samples_dir=output_dir / "samples",
            checkpoints_dir=output_dir / "checkpoints",
            metrics_path=output_dir / "metrics.jsonl",
            events_path=output_dir / "events.jsonl",
            control_path=output_dir / "control.jsonl",
        )

    def prepare(self, config: TrainConfig, *, reset_control: bool = True) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        save_train_config(self.output_dir / "config.yaml", config)
        if reset_control:
            self.control_path.write_text("", encoding="utf-8")
        else:
            self.control_path.touch(exist_ok=True)


@dataclass
class TrainingComponents:
    dataloader: DataLoader
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    trainer: EDMTrainer
    scheduler: LambdaLR
    device: torch.device


@dataclass(frozen=True)
class TrainingControlCommand:
    command_id: str
    command_type: ControlCommandType
    raw: dict[str, Any]


class ControlCommandQueue:
    def __init__(self, path: Path, events: TrainingEventSink):
        self.path = path
        self.events = events
        self._offset = 0

    def read_new(self) -> list[TrainingControlCommand]:
        if not self.path.exists():
            return []
        if self.path.stat().st_size < self._offset:
            self._offset = 0
        with self.path.open("r", encoding="utf-8", errors="replace") as f:
            f.seek(self._offset)
            lines = f.readlines()
            self._offset = f.tell()

        commands: list[TrainingControlCommand] = []
        for line in lines:
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                self.events.emit(
                    "control_error",
                    {"class": exc.__class__.__name__, "message": str(exc), "line": line.strip()},
                )
                continue
            if not isinstance(value, dict):
                self.events.emit(
                    "control_error",
                    {"class": "TypeError", "message": "Control command must be an object.", "command": value},
                )
                continue
            try:
                command_type = ControlCommandType(value.get("type"))
            except ValueError as exc:
                self.events.emit(
                    "control_error",
                    {
                        "class": exc.__class__.__name__,
                        "message": f"Unsupported control command: {value.get('type')}",
                        "command": value,
                    },
                )
                continue
            commands.append(
                TrainingControlCommand(
                    command_id=safe_command_id(value.get("id")),
                    command_type=command_type,
                    raw=value,
                )
            )
        return commands


class TrainingCheckpointWriter:
    def __init__(self, workspace: TrainingWorkspace, components: TrainingComponents, config: TrainConfig):
        self.workspace = workspace
        self.components = components
        self.config = config

    def path_for(
        self,
        step: int,
        *,
        command_id: str | None = None,
        final: bool = False,
        interrupted: bool = False,
        failed: bool = False,
    ) -> Path:
        if final:
            return self.workspace.checkpoints_dir / f"final_step_{step:08d}.pt"
        if interrupted:
            return self.workspace.checkpoints_dir / f"interrupt_step_{step:08d}.pt"
        if failed:
            return self.workspace.checkpoints_dir / f"failed_step_{step:08d}.pt"
        suffix = f"_{safe_command_id(command_id)}" if command_id else ""
        return self.workspace.checkpoints_dir / f"checkpoint_step_{step:08d}{suffix}.pt"

    def save(
        self,
        step: int,
        *,
        command_id: str | None = None,
        final: bool = False,
        interrupted: bool = False,
        failed: bool = False,
    ) -> tuple[Path, Path]:
        latest_path = self.workspace.checkpoints_dir / "latest.pt"
        step_path = self.path_for(step, command_id=command_id, final=final, interrupted=interrupted, failed=failed)
        save_training_checkpoint(
            latest_path,
            self.components.trainer,
            self.components.optimizer,
            self.components.scheduler,
            self.config,
        )
        save_training_checkpoint(
            step_path,
            self.components.trainer,
            self.components.optimizer,
            self.components.scheduler,
            self.config,
        )
        return latest_path, step_path

    def prune_periodic_checkpoints(self) -> None:
        keep_last = self.config.outputs.checkpoint_keep_last
        if keep_last is None:
            return

        candidates: list[tuple[int, Path]] = []
        for path in self.workspace.checkpoints_dir.glob("checkpoint_step_*.pt"):
            marker = path.stem.removeprefix("checkpoint_step_")
            if len(marker) == 8 and marker.isdigit():
                candidates.append((int(marker), path))

        candidates.sort(reverse=True)
        for _, path in candidates[keep_last:]:
            path.unlink(missing_ok=True)


def cycle_dataloader(dataloader: DataLoader) -> Iterator[Any]:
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


def safe_command_id(value: Any) -> str:
    text = str(value or "manual")
    safe = "".join(ch for ch in text if ch.isalnum() or ch in {"-", "_"})
    return (safe or "manual")[:32]


def numeric_log_value(logs: Mapping[str, Any], key: str) -> float | None:
    value = logs.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def loss_spike_payload(logs: Mapping[str, Any], config: TrainConfig) -> dict[str, Any] | None:
    triggers: dict[str, dict[str, float]] = {}
    loss_value = numeric_log_value(logs, "loss")
    grad_norm_value = numeric_log_value(logs, "grad_norm")

    loss_threshold = config.outputs.loss_spike_threshold
    if loss_threshold is not None and loss_value is not None and loss_value >= loss_threshold:
        triggers["loss"] = {"value": loss_value, "threshold": float(loss_threshold)}

    grad_norm_threshold = config.outputs.grad_norm_spike_threshold
    if grad_norm_threshold is not None and grad_norm_value is not None and grad_norm_value >= grad_norm_threshold:
        triggers["grad_norm"] = {"value": grad_norm_value, "threshold": float(grad_norm_threshold)}

    if not triggers:
        return None

    payload: dict[str, Any] = {
        "batch_loss_is_outlier": True,
        "triggers": sorted(triggers),
        "trigger_values": triggers,
    }
    for key in (
        "loss",
        "denoising_loss",
        "grad_norm",
        "sigma_min",
        "sigma_mean",
        "sigma_max",
        "global_step",
        "micro_step",
        "batch_global_step",
        "batch_micro_step",
        "accumulated_steps",
        "optimizer_stepped",
    ):
        if key in logs:
            payload[key] = logs[key]
    return payload


@torch.no_grad()
def sample_and_save(
    trainer: EDMTrainer,
    config: TrainConfig,
    step: int,
    samples_dir: Path,
    *,
    command_id: str | None = None,
    mode: str = "mosaic_2x2",
    prompt: str | None = None,
    prompts: list[str] | tuple[str, str, str, str] | None = None,
    guidance_scale: float | None = None,
    checkpoint: str | None = None,
) -> Path:
    samples_dir.mkdir(parents=True, exist_ok=True)
    generator = make_generator(config.runtime.sample_seed, trainer.device)
    image_size = config.image_size_square
    normalized_prompt = None
    normalized_prompts = None
    if mode == "full_image":
        if prompt is None or not prompt.strip():
            raise ValueError("full_image sampling requires one non-empty prompt.")
        if prompts is not None:
            raise ValueError("full_image sampling does not accept four prompts.")
        tokenizer = BytePromptTokenizer(config.conditioning.max_prompt_bytes)
        prompt_ids, prompt_mask = tokenizer.encode_full_prompt(prompt)
        normalized_prompt = prompt.strip()
        task_id = FULL_IMAGE_TASK_ID
    elif mode == "mosaic_2x2":
        if prompts is None:
            raise ValueError("mosaic_2x2 sampling requires exactly four prompts.")
        if prompt is not None:
            raise ValueError("mosaic_2x2 sampling does not accept a single prompt.")
        tokenizer = BytePromptTokenizer(config.conditioning.max_prompt_bytes)
        prompt_ids, prompt_mask = tokenizer.encode_prompts(prompts)
        normalized_prompts = list(prompts)
        task_id = MOSAIC_2X2_TASK_ID
    else:
        raise ValueError(f"Unsupported sample mode: {mode!r}.")
    sample_batch_size = 1 if command_id is not None else config.outputs.sample_batch_size
    token_ids = prompt_ids.unsqueeze(0).expand(sample_batch_size, -1, -1).contiguous()
    token_mask = prompt_mask.unsqueeze(0).expand(sample_batch_size, -1, -1).contiguous()
    task_ids = torch.full((sample_batch_size,), task_id, dtype=torch.long)
    samples = trainer.sample(
        (sample_batch_size, 3, image_size, image_size),
        use_ema=config.outputs.sample_use_ema,
        generator=generator,
        clamp=True,
        token_ids=token_ids,
        token_mask=token_mask,
        task_ids=task_ids,
        guidance_scale=guidance_scale,
    )
    images = (samples.float().cpu() + 1.0) * 0.5
    images = images.clamp(0.0, 1.0)
    suffix = f"_{safe_command_id(command_id)}" if command_id else ""
    path = samples_dir / f"sample_step_{step:08d}{suffix}.png"
    save_image(images, path, nrow=min(config.outputs.sample_nrow, sample_batch_size))
    sidecar = {
        "mode": mode,
        "guidance_scale": config.conditioning.guidance_scale if guidance_scale is None else guidance_scale,
        "seed": config.runtime.sample_seed,
        "step": step,
        "checkpoint": checkpoint,
    }
    if normalized_prompt is not None:
        sidecar["prompt"] = normalized_prompt
    if normalized_prompts is not None:
        sidecar["prompts"] = normalized_prompts
        sidecar["slot_order"] = ["top_left", "top_right", "bottom_left", "bottom_right"]
    path.with_suffix(".json").write_text(
        json.dumps(sidecar, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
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
        self.control_queue = ControlCommandQueue(workspace.control_path, events)
        self.checkpoints = TrainingCheckpointWriter(workspace, components, config)

    def _emit_setup(self) -> None:
        counts = count_model_parameters(self.components.model)
        dataset = self.components.dataloader.dataset
        image_count = len(dataset) if isinstance(dataset, Sized) else None
        payload: dict[str, Any] = {
            "device": str(self.components.device),
            "images": image_count,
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

    def _checkpoint_path(
        self,
        step: int,
        *,
        command_id: str | None = None,
        final: bool = False,
        interrupted: bool = False,
        failed: bool = False,
    ) -> Path:
        return self.checkpoints.path_for(
            step,
            command_id=command_id,
            final=final,
            interrupted=interrupted,
            failed=failed,
        )

    def _save_checkpoint(
        self,
        step: int,
        *,
        command_id: str | None = None,
        final: bool = False,
        interrupted: bool = False,
        failed: bool = False,
    ) -> tuple[Path, Path]:
        return self.checkpoints.save(step, command_id=command_id, final=final, interrupted=interrupted, failed=failed)

    def _handle_periodic_checkpoint(self, step: int) -> None:
        checkpoint_every = self.config.outputs.checkpoint_every
        if checkpoint_every is None or step % checkpoint_every != 0:
            return

        latest_path, step_path = self._save_checkpoint(step)
        self.checkpoints.prune_periodic_checkpoints()
        self.events.emit(
            "checkpoint",
            {"latest": str(latest_path), "path": str(step_path), "periodic": True},
            step=step,
        )

    def _handle_control_commands(self, step: int) -> None:
        for command in self.control_queue.read_new():
            if command.command_type == ControlCommandType.SAMPLE:
                payload = command.raw.get("payload")
                payload = payload if isinstance(payload, dict) else {}
                mode = payload.get("mode", "mosaic_2x2")
                prompt = payload.get("prompt")
                prompts = payload.get("prompts")
                guidance_scale = payload.get("guidance_scale")
                sample_kwargs: dict[str, Any] = {
                    "command_id": command.command_id,
                    "mode": mode if isinstance(mode, str) else "mosaic_2x2",
                }
                if isinstance(prompt, str):
                    sample_kwargs["prompt"] = prompt
                if isinstance(prompts, list):
                    sample_kwargs["prompts"] = prompts
                if isinstance(guidance_scale, (int, float)) and not isinstance(guidance_scale, bool):
                    sample_kwargs["guidance_scale"] = float(guidance_scale)
                path = sample_and_save(
                    self.components.trainer,
                    self.config,
                    step,
                    self.workspace.samples_dir,
                    **sample_kwargs,
                )
                event_payload = {
                    "path": str(path),
                    "manual": True,
                    "command_id": command.command_id,
                    **payload,
                }
                self.events.emit("sample", event_payload, step=step)
            elif command.command_type == ControlCommandType.CHECKPOINT:
                latest_path, step_path = self._save_checkpoint(step, command_id=command.command_id)
                self.events.emit(
                    "checkpoint",
                    {"latest": str(latest_path), "path": str(step_path), "manual": True, "command_id": command.command_id},
                    step=step,
                )

    def run(self) -> EDMTrainer:
        trainer = self.components.trainer
        device = self.components.device
        metrics = RunningAverages()
        train_generator = make_generator(self.config.runtime.seed + 1, device)
        data_iter = cycle_dataloader(self.components.dataloader)

        self._emit_setup()

        progress = tqdm(
            total=self.config.data.total_steps,
            initial=trainer.global_step,
            desc="optimizer steps",
            dynamic_ncols=True,
            disable=not sys.stderr.isatty(),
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
                spike_payload = loss_spike_payload(logs, self.config)
                if spike_payload is not None:
                    logs["batch_loss_is_outlier"] = True
                    event_step = numeric_log_value(logs, "global_step")
                    self.events.emit(
                        "loss_spike",
                        spike_payload,
                        step=None if event_step is None else int(event_step),
                    )
                metrics.update(logs)

                if not logs.get("optimizer_stepped", False):
                    continue

                step_lr = float(self.components.optimizer.param_groups[0]["lr"])
                self.components.scheduler.step()
                step = trainer.global_step
                next_lr = float(self.components.scheduler.get_last_lr()[0])
                progress.update(1)
                loss_value = logs["loss"]
                sigma_mean = logs["sigma_mean"]
                if not isinstance(loss_value, (int, float)) or isinstance(loss_value, bool):
                    raise TypeError("Trainer log 'loss' must be numeric.")
                if not isinstance(sigma_mean, (int, float)) or isinstance(sigma_mean, bool):
                    raise TypeError("Trainer log 'sigma_mean' must be numeric.")
                progress.set_postfix(
                    {
                        "loss": f"{float(loss_value):.4f}",
                        "lr": f"{step_lr:.2e}",
                        "sigma": f"{float(sigma_mean):.2f}",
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

                self._handle_periodic_checkpoint(step)
                self._handle_control_commands(step)
        except KeyboardInterrupt:
            latest_path, interrupt_path = self._save_checkpoint(trainer.global_step, interrupted=True)
            self.events.emit(
                "interrupted",
                {"latest": str(latest_path), "checkpoint": str(interrupt_path)},
                step=trainer.global_step,
            )
            raise
        except Exception as exc:
            payload = {"message": str(exc), "class": exc.__class__.__name__}
            try:
                latest_path, failed_path = self._save_checkpoint(trainer.global_step, failed=True)
            except Exception as checkpoint_exc:
                payload["checkpoint_error"] = f"{checkpoint_exc.__class__.__name__}: {checkpoint_exc}"
            else:
                payload["latest"] = str(latest_path)
                payload["checkpoint"] = str(failed_path)
            self.events.emit("error", payload, step=trainer.global_step)
            raise
        finally:
            progress.close()

        latest_path, final_path = self._save_checkpoint(trainer.global_step, final=True)
        self.events.emit("checkpoint", {"latest": str(latest_path), "path": str(final_path), "final": True}, step=trainer.global_step)

        self.events.emit("finished", {"step": trainer.global_step}, step=trainer.global_step)
        return trainer


def train(config: TrainConfig | Mapping[str, Any]) -> EDMTrainer:
    train_config = TrainConfig.from_mapping(dict(config) if not isinstance(config, TrainConfig) else config)
    workspace = TrainingWorkspace.from_config(train_config)
    workspace.prepare(train_config, reset_control=os.environ.get("DIFFUSION_TOYBOX_WEB_CONTROL") != "1")
    event_sink = JsonlEventSink(workspace.events_path, echo=False)
    components = create_training_components(train_config)
    engine = TrainingEngine(train_config, workspace, components, event_sink)
    return engine.run()
