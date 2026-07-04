from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from src.diffusion_toybox.diffusion.checkpoint import load_checkpoint, save_checkpoint
from src.diffusion_toybox.diffusion.config import EDMConfig, TorchCompileConfig
from src.diffusion_toybox.diffusion.ema import EMAModel
from src.diffusion_toybox.diffusion.losses import edm_loss
from src.diffusion_toybox.diffusion.preconditioning import EDMPrecond
from src.diffusion_toybox.diffusion.sampler import edm_sigma_schedule


class TinyDenoiser(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = torch.nn.Conv2d(3, 3, kernel_size=1)

    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EDMTests(unittest.TestCase):
    def test_sigma_schedule_includes_terminal_zero(self) -> None:
        config = EDMConfig(num_steps=4)
        sigmas = edm_sigma_schedule(config, torch.device("cpu"))
        self.assertEqual(tuple(sigmas.shape), (5,))
        self.assertAlmostEqual(float(sigmas[-1]), 0.0)
        self.assertGreater(float(sigmas[0]), float(sigmas[-2]))

    def test_loss_returns_scalar_and_logs(self) -> None:
        config = EDMConfig(torch_compile=TorchCompileConfig(enabled=False))
        model = EDMPrecond(TinyDenoiser(), config)
        images = torch.zeros(2, 3, 8, 8)
        loss, logs = edm_loss(model, images, config, sigmas=torch.ones(2), noise=torch.zeros_like(images))
        self.assertEqual(tuple(loss.shape), ())
        self.assertIn("sigma_mean", logs)

    def test_ema_copy_restore(self) -> None:
        model = TinyDenoiser()
        ema = EMAModel(model, decay=0.5)
        original = [param.detach().clone() for param in model.parameters()]
        for param in model.parameters():
            param.data.add_(1.0)
        ema.update(model)
        with ema.average_parameters(model):
            self.assertFalse(all(torch.equal(a, b) for a, b in zip(original, model.parameters())))
        for expected, actual in zip([param + 1.0 for param in original], model.parameters()):
            self.assertTrue(torch.allclose(expected, actual))

    def test_checkpoint_roundtrip(self) -> None:
        model = TinyDenoiser()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            save_checkpoint(path, model, optimizer=optimizer, extra={"step": 3})
            reloaded = TinyDenoiser()
            reloaded_optimizer = torch.optim.AdamW(reloaded.parameters(), lr=1.0e-3)
            payload = load_checkpoint(path, reloaded, optimizer=reloaded_optimizer)
        self.assertEqual(payload["extra"]["step"], 3)
        for left, right in zip(model.parameters(), reloaded.parameters()):
            self.assertTrue(torch.allclose(left, right))


if __name__ == "__main__":
    unittest.main()
