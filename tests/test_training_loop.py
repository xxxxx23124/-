import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.diffusion_toybox.config import TrainConfig, default_train_config
from src.diffusion_toybox.diffusion.config import EDMConfig, TorchCompileConfig
from src.diffusion_toybox.diffusion.trainer import EDMTrainer
from src.diffusion_toybox.training.events import JsonlEventSink, RunningAverages
from src.diffusion_toybox.training.factory import create_scheduler
from src.diffusion_toybox.training.loop import (
    TrainingComponents,
    TrainingEngine,
    TrainingWorkspace,
    append_jsonl,
    loss_spike_payload,
)


class TinyDenoiser(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(3, 8, kernel_size=3, padding=1),
            torch.nn.SiLU(),
            torch.nn.Conv2d(8, 3, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RecordingSGD(torch.optim.SGD):
    def __init__(self, params, **kwargs) -> None:
        super().__init__(params, **kwargs)
        self.stepped = False

    def step(self, closure=None):
        self.stepped = True
        return super().step(closure)


def tiny_config(output_dir: Path) -> TrainConfig:
    payload = default_train_config().as_plain_dict()
    payload["paths"]["output_dir"] = str(output_dir)
    payload["data"]["image_size"] = 8
    payload["data"]["total_steps"] = 2
    payload["data"]["batch_size"] = 2
    payload["data"]["gradient_accumulation_steps"] = 1
    payload["optimizer"]["warmup_steps"] = 0
    payload["runtime"]["device"] = "cpu"
    payload["runtime"]["torch_compile"] = False
    payload["runtime"]["channels_last"] = False
    payload["outputs"]["log_every"] = 1
    payload["outputs"]["sample_batch_size"] = 2
    payload["outputs"]["sample_nrow"] = 1
    payload["edm"]["ema_decay"] = None
    return TrainConfig.from_mapping(payload)


def tiny_components(config: TrainConfig) -> tuple[TrainingComponents, EDMTrainer]:
    num_batches = config.data.total_steps * config.data.gradient_accumulation_steps + 2
    images = torch.zeros(config.data.batch_size * num_batches, 3, config.image_size_square, config.image_size_square)
    dataloader = DataLoader(TensorDataset(images), batch_size=config.data.batch_size)
    model = TinyDenoiser()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.optimizer.lr)
    edm_config = EDMConfig(
        gradient_accumulation_steps=config.data.gradient_accumulation_steps,
        ema_decay=None,
        torch_compile=TorchCompileConfig(enabled=False),
        channels_last=False,
    )
    trainer = EDMTrainer(model, optimizer, edm_config, device=torch.device("cpu"))
    scheduler = create_scheduler(optimizer, config)
    components = TrainingComponents(
        dataloader=dataloader,
        model=model,
        optimizer=optimizer,
        trainer=trainer,
        scheduler=scheduler,
        device=torch.device("cpu"),
    )
    return components, trainer


class TrainingLoopTests(unittest.TestCase):
    def test_running_averages_emit_mean_min_and_max(self) -> None:
        metrics = RunningAverages()
        metrics.update({"loss": 3.0, "grad_norm": 7.0, "global_step": 10})
        metrics.update({"loss": 1.0, "grad_norm": 5.0, "global_step": 11})

        record = metrics.as_dict()

        self.assertEqual(record["mean_loss"], 2.0)
        self.assertEqual(record["min_loss"], 1.0)
        self.assertEqual(record["max_loss"], 3.0)
        self.assertEqual(record["mean_grad_norm"], 6.0)
        self.assertEqual(record["min_grad_norm"], 5.0)
        self.assertEqual(record["max_grad_norm"], 7.0)
        self.assertNotIn("mean_global_step", record)

    def test_engine_runs_tiny_training_steps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = tiny_config(Path(tmp) / "run")
            workspace = TrainingWorkspace.from_config(config)
            workspace.prepare(config)

            images = torch.zeros(6, 3, 8, 8)
            dataloader = DataLoader(TensorDataset(images), batch_size=2)
            model = TinyDenoiser()
            optimizer = torch.optim.AdamW(model.parameters(), lr=config.optimizer.lr)
            edm_config = EDMConfig(
                gradient_accumulation_steps=1,
                ema_decay=None,
                torch_compile=TorchCompileConfig(enabled=False),
                channels_last=False,
            )
            trainer = EDMTrainer(model, optimizer, edm_config, device=torch.device("cpu"))
            scheduler = create_scheduler(optimizer, config)
            components = TrainingComponents(
                dataloader=dataloader,
                model=model,
                optimizer=optimizer,
                trainer=trainer,
                scheduler=scheduler,
                device=torch.device("cpu"),
            )
            events = JsonlEventSink(workspace.events_path, echo=False)
            engine = TrainingEngine(config, workspace, components, events)
            engine.run()

            self.assertEqual(trainer.global_step, 2)
            self.assertTrue(workspace.metrics_path.exists())
            metric_records = [
                json.loads(line)
                for line in workspace.metrics_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(metric_records[0]["step"], 1)
            self.assertAlmostEqual(metric_records[0]["lr"], config.optimizer.lr)
            self.assertLess(metric_records[0]["next_lr"], metric_records[0]["lr"])
            event_text = workspace.events_path.read_text(encoding="utf-8")
            self.assertIn('"type": "metrics"', event_text)
            self.assertIn('"type": "finished"', event_text)
            self.assertFalse(any(workspace.samples_dir.glob("*.png")))
            self.assertFalse(any(workspace.checkpoints_dir.glob("checkpoint_step_*.pt")))
            self.assertTrue((workspace.checkpoints_dir / "latest.pt").exists())
            self.assertTrue(any(workspace.checkpoints_dir.glob("final_step_*.pt")))

    def test_engine_emits_loss_spike_and_window_extrema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = tiny_config(Path(tmp) / "run")
            payload = config.as_plain_dict()
            payload["data"]["total_steps"] = 2
            payload["outputs"]["log_every"] = 2
            payload["outputs"]["loss_spike_threshold"] = 1.0
            payload["outputs"]["grad_norm_spike_threshold"] = 1000.0
            config = TrainConfig.from_mapping(payload)
            workspace = TrainingWorkspace.from_config(config)
            workspace.prepare(config)
            components, trainer = tiny_components(config)
            events = JsonlEventSink(workspace.events_path, echo=False)

            fake_logs = [
                {
                    "loss": 5.0,
                    "denoising_loss": 5.0,
                    "batch_loss_is_outlier": False,
                    "batch_global_step": 0,
                    "batch_micro_step": 1,
                    "optimizer_stepped": True,
                    "global_step": 1,
                    "micro_step": 1,
                    "accumulated_steps": 0,
                    "grad_norm": 2000.0,
                    "torch_compile_enabled": False,
                    "sigma_mean": 0.5,
                    "sigma_min": 0.002,
                    "sigma_max": 1.0,
                },
                {
                    "loss": 0.25,
                    "denoising_loss": 0.25,
                    "batch_loss_is_outlier": False,
                    "batch_global_step": 1,
                    "batch_micro_step": 2,
                    "optimizer_stepped": True,
                    "global_step": 2,
                    "micro_step": 2,
                    "accumulated_steps": 0,
                    "grad_norm": 2.0,
                    "torch_compile_enabled": False,
                    "sigma_mean": 0.25,
                    "sigma_min": 0.01,
                    "sigma_max": 0.75,
                },
            ]

            def fake_train_batch(_batch, *, generator=None):
                logs = fake_logs.pop(0)
                trainer.global_step = int(logs["global_step"])
                trainer.micro_step = int(logs["micro_step"])
                components.optimizer.step()
                components.optimizer.zero_grad(set_to_none=True)
                return logs

            with patch.object(trainer, "train_batch", side_effect=fake_train_batch):
                TrainingEngine(config, workspace, components, events).run()

            metric_records = [
                json.loads(line)
                for line in workspace.metrics_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(metric_records[-1]["step"], 2)
            self.assertEqual(metric_records[-1]["min_loss"], 0.25)
            self.assertEqual(metric_records[-1]["max_loss"], 5.0)
            self.assertEqual(metric_records[-1]["max_grad_norm"], 2000.0)
            self.assertEqual(metric_records[-1]["min_sigma_min"], 0.002)
            self.assertEqual(metric_records[-1]["max_sigma_max"], 1.0)

            events_data = [
                json.loads(line)
                for line in workspace.events_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            spikes = [event for event in events_data if event["type"] == "loss_spike"]
            self.assertEqual(len(spikes), 1)
            self.assertEqual(spikes[0]["step"], 1)
            self.assertEqual(spikes[0]["payload"]["triggers"], ["grad_norm", "loss"])
            self.assertEqual(spikes[0]["payload"]["batch_micro_step"], 1)

    def test_disabled_spike_thresholds_do_not_emit_payload(self) -> None:
        config = TrainConfig.from_mapping(
            {
                "outputs": {
                    "loss_spike_threshold": None,
                    "grad_norm_spike_threshold": None,
                }
            }
        )
        logs = {
            "loss": 100.0,
            "grad_norm": 100000.0,
            "sigma_min": 0.002,
            "sigma_mean": 0.5,
            "sigma_max": 1.0,
        }

        self.assertIsNone(loss_spike_payload(logs, config))

    def test_gradient_accumulation_counts_micro_batches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = tiny_config(Path(tmp) / "run")
            payload = config.as_plain_dict()
            payload["data"]["gradient_accumulation_steps"] = 2
            config = TrainConfig.from_mapping(payload)
            workspace = TrainingWorkspace.from_config(config)
            workspace.prepare(config)

            images = torch.zeros(8, 3, 8, 8)
            dataloader = DataLoader(TensorDataset(images), batch_size=2)
            model = TinyDenoiser()
            optimizer = torch.optim.AdamW(model.parameters(), lr=config.optimizer.lr)
            edm_config = EDMConfig(
                gradient_accumulation_steps=2,
                ema_decay=None,
                torch_compile=TorchCompileConfig(enabled=False),
                channels_last=False,
            )
            trainer = EDMTrainer(model, optimizer, edm_config, device=torch.device("cpu"))
            scheduler = create_scheduler(optimizer, config)
            components = TrainingComponents(
                dataloader=dataloader,
                model=model,
                optimizer=optimizer,
                trainer=trainer,
                scheduler=scheduler,
                device=torch.device("cpu"),
            )
            events = JsonlEventSink(workspace.events_path, echo=False)
            TrainingEngine(config, workspace, components, events).run()

            self.assertEqual(trainer.global_step, 2)
            self.assertEqual(trainer.micro_step, 4)
            metric_records = [
                json.loads(line)
                for line in workspace.metrics_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(metric_records[-1]["effective_batch_size"], 4)

    def test_trainer_rejects_nonfinite_gradients_before_optimizer_step(self) -> None:
        model = TinyDenoiser()
        optimizer = RecordingSGD(model.parameters(), lr=1.0e-3)
        trainer = EDMTrainer(
            model,
            optimizer,
            EDMConfig(
                gradient_accumulation_steps=1,
                max_grad_norm=1.0,
                ema_decay=None,
                torch_compile=TorchCompileConfig(enabled=False),
                channels_last=False,
            ),
            device=torch.device("cpu"),
        )

        for param in model.parameters():
            param.grad = torch.zeros_like(param)
        first_param = next(model.parameters())
        assert first_param.grad is not None
        first_param.grad.flatten()[0] = float("nan")
        trainer._accumulated_steps = 1

        with self.assertRaisesRegex(FloatingPointError, "non-finite"):
            trainer._step_optimizer()

        self.assertFalse(optimizer.stepped)
        self.assertEqual(trainer.global_step, 0)

    def test_engine_saves_failed_checkpoint_on_unhandled_exception(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = tiny_config(Path(tmp) / "run")
            workspace = TrainingWorkspace.from_config(config)
            workspace.prepare(config)
            components, trainer = tiny_components(config)
            events = JsonlEventSink(workspace.events_path, echo=False)
            engine = TrainingEngine(config, workspace, components, events)

            with patch.object(trainer, "train_batch", side_effect=ValueError("boom")):
                with self.assertRaisesRegex(ValueError, "boom"):
                    engine.run()

            self.assertTrue((workspace.checkpoints_dir / "latest.pt").exists())
            self.assertTrue((workspace.checkpoints_dir / "failed_step_00000000.pt").exists())
            event_text = workspace.events_path.read_text(encoding="utf-8")
            self.assertIn('"type": "error"', event_text)
            self.assertIn('"class": "ValueError"', event_text)
            self.assertIn("failed_step_00000000.pt", event_text)

    def test_periodic_checkpoints_keep_latest_periodic_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = tiny_config(Path(tmp) / "run")
            payload = config.as_plain_dict()
            payload["data"]["total_steps"] = 4
            payload["outputs"]["checkpoint_every"] = 1
            payload["outputs"]["checkpoint_keep_last"] = 2
            config = TrainConfig.from_mapping(payload)
            workspace = TrainingWorkspace.from_config(config)
            workspace.prepare(config)
            components, trainer = tiny_components(config)
            events = JsonlEventSink(workspace.events_path, echo=False)

            TrainingEngine(config, workspace, components, events).run()

            self.assertEqual(trainer.global_step, 4)
            periodic = sorted(path.name for path in workspace.checkpoints_dir.glob("checkpoint_step_*.pt"))
            self.assertEqual(periodic, ["checkpoint_step_00000003.pt", "checkpoint_step_00000004.pt"])
            self.assertTrue((workspace.checkpoints_dir / "latest.pt").exists())
            self.assertTrue(any(workspace.checkpoints_dir.glob("final_step_*.pt")))
            event_text = workspace.events_path.read_text(encoding="utf-8")
            self.assertIn('"periodic": true', event_text)

    def test_control_commands_trigger_manual_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = tiny_config(Path(tmp) / "run")
            payload = config.as_plain_dict()
            payload["data"]["total_steps"] = 1
            config = TrainConfig.from_mapping(payload)
            workspace = TrainingWorkspace.from_config(config)
            workspace.prepare(config)
            append_jsonl(workspace.control_path, {"type": "checkpoint", "id": "cmd123"})
            append_jsonl(workspace.control_path, {"type": "sample", "id": "cmd123"})

            images = torch.zeros(4, 3, 8, 8)
            dataloader = DataLoader(TensorDataset(images), batch_size=2)
            model = TinyDenoiser()
            optimizer = torch.optim.AdamW(model.parameters(), lr=config.optimizer.lr)
            edm_config = EDMConfig(
                gradient_accumulation_steps=1,
                ema_decay=None,
                torch_compile=TorchCompileConfig(enabled=False),
                channels_last=False,
            )
            trainer = EDMTrainer(model, optimizer, edm_config, device=torch.device("cpu"))
            scheduler = create_scheduler(optimizer, config)
            components = TrainingComponents(
                dataloader=dataloader,
                model=model,
                optimizer=optimizer,
                trainer=trainer,
                scheduler=scheduler,
                device=torch.device("cpu"),
            )
            events = JsonlEventSink(workspace.events_path, echo=False)

            def fake_sample(_trainer, _config, step, samples_dir, *, command_id=None, **_kwargs):
                samples_dir.mkdir(parents=True, exist_ok=True)
                path = samples_dir / f"sample_step_{step:08d}_{command_id}.png"
                path.write_bytes(b"png")
                return path

            with patch("src.diffusion_toybox.training.loop.sample_and_save", side_effect=fake_sample):
                TrainingEngine(config, workspace, components, events).run()

            self.assertTrue((workspace.checkpoints_dir / "checkpoint_step_00000001_cmd123.pt").exists())
            self.assertTrue((workspace.samples_dir / "sample_step_00000001_cmd123.png").exists())
            event_text = workspace.events_path.read_text(encoding="utf-8")
            self.assertIn('"manual": true', event_text)

    def test_bad_control_commands_emit_errors_without_stopping_training(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = tiny_config(Path(tmp) / "run")
            payload = config.as_plain_dict()
            payload["data"]["total_steps"] = 1
            config = TrainConfig.from_mapping(payload)
            workspace = TrainingWorkspace.from_config(config)
            workspace.prepare(config)
            workspace.control_path.write_text('{bad json\n[]\n{"type": "bogus", "id": "bad"}\n', encoding="utf-8")

            images = torch.zeros(4, 3, 8, 8)
            dataloader = DataLoader(TensorDataset(images), batch_size=2)
            model = TinyDenoiser()
            optimizer = torch.optim.AdamW(model.parameters(), lr=config.optimizer.lr)
            edm_config = EDMConfig(
                gradient_accumulation_steps=1,
                ema_decay=None,
                torch_compile=TorchCompileConfig(enabled=False),
                channels_last=False,
            )
            trainer = EDMTrainer(model, optimizer, edm_config, device=torch.device("cpu"))
            scheduler = create_scheduler(optimizer, config)
            components = TrainingComponents(
                dataloader=dataloader,
                model=model,
                optimizer=optimizer,
                trainer=trainer,
                scheduler=scheduler,
                device=torch.device("cpu"),
            )
            events = JsonlEventSink(workspace.events_path, echo=False)

            TrainingEngine(config, workspace, components, events).run()

            event_text = workspace.events_path.read_text(encoding="utf-8")
            self.assertIn('"type": "control_error"', event_text)
            self.assertIn("JSONDecodeError", event_text)
            self.assertIn("Unsupported control command", event_text)
            self.assertIn('"type": "finished"', event_text)


if __name__ == "__main__":
    unittest.main()
