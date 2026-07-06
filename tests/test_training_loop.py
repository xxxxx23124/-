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
from src.diffusion_toybox.training.events import JsonlEventSink
from src.diffusion_toybox.training.factory import create_scheduler
from src.diffusion_toybox.training.loop import (
    TrainingComponents,
    TrainingEngine,
    TrainingWorkspace,
    append_jsonl,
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


class TrainingLoopTests(unittest.TestCase):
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

            def fake_sample(_trainer, _config, step, samples_dir, *, command_id=None):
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
