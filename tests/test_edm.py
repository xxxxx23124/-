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
from src.diffusion_toybox.diffusion.sampler import edm_sigma_schedule, sample_edm


class TinyDenoiser(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = torch.nn.Conv2d(3, 3, kernel_size=1)

    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DirectZeroDenoiser(torch.nn.Module):
    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)


class RecordingDenoiser(torch.nn.Module):
    def __init__(self, value: float = 2.0) -> None:
        super().__init__()
        self.value = value
        self.inputs: torch.Tensor | None = None
        self.sigmas: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        self.inputs = x.detach().clone()
        self.sigmas = sigma.detach().clone()
        return torch.full_like(x, self.value)


class IdentityDenoiser(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))

    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return x * self.weight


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

    def test_loss_uses_edm_weighting_for_fixed_sigma(self) -> None:
        config = EDMConfig(sigma_data=0.5, torch_compile=TorchCompileConfig(enabled=False))
        images = torch.stack([torch.ones(3, 2, 2), torch.full((3, 2, 2), 2.0)])
        sigmas = torch.tensor([1.0, 2.0])
        loss, logs = edm_loss(DirectZeroDenoiser(), images, config, sigmas=sigmas, noise=torch.zeros_like(images))

        weights = (sigmas.square() + config.sigma_data**2) / (sigmas * config.sigma_data).square()
        per_sample = images.square().flatten(1).mean(dim=1)
        expected = (weights * per_sample).mean()
        self.assertTrue(torch.allclose(loss, expected))
        self.assertAlmostEqual(float(logs["sigma_mean"]), 1.5)

    def test_preconditioning_coefficients_and_noise_labels(self) -> None:
        config = EDMConfig(sigma_data=0.5, torch_compile=TorchCompileConfig(enabled=False))
        raw = RecordingDenoiser(value=2.0)
        model = EDMPrecond(raw, config)
        x = torch.ones(2, 3, 2, 2)
        sigmas = torch.tensor([1.0, 2.0])
        out = model(x, sigmas)

        sigma_img = sigmas.view(2, 1, 1, 1)
        sigma_data = torch.tensor(config.sigma_data)
        c_skip = sigma_data.square() / (sigma_img.square() + sigma_data.square())
        c_out = sigma_img * sigma_data / torch.sqrt(sigma_img.square() + sigma_data.square())
        c_in = torch.rsqrt(sigma_img.square() + sigma_data.square())
        expected = c_skip * x + c_out * 2.0

        self.assertTrue(torch.allclose(out, expected))
        self.assertIsNotNone(raw.inputs)
        self.assertIsNotNone(raw.sigmas)
        self.assertTrue(torch.allclose(raw.inputs, c_in * x))
        self.assertTrue(torch.allclose(raw.sigmas, sigmas.log() / 4.0))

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

    def test_sampler_churn_changes_zero_latents_inside_sigma_range(self) -> None:
        base = EDMConfig(
            sigma_min=0.5,
            sigma_max=2.0,
            num_steps=1,
            s_churn=0.0,
            torch_compile=TorchCompileConfig(enabled=False),
        )
        churn = EDMConfig(
            sigma_min=0.5,
            sigma_max=2.0,
            num_steps=1,
            s_churn=10.0,
            s_min=0.5,
            s_max=2.0,
            s_noise=1.0,
            torch_compile=TorchCompileConfig(enabled=False),
        )
        latents = torch.zeros(1, 3, 2, 2)
        shape = tuple(latents.shape)
        without_churn = sample_edm(IdentityDenoiser(), shape, base, device="cpu", latents=latents, num_steps=1)
        with_churn = sample_edm(
            IdentityDenoiser(),
            shape,
            churn,
            device="cpu",
            latents=latents,
            generator=torch.Generator().manual_seed(3),
            num_steps=1,
        )

        self.assertTrue(torch.allclose(without_churn, torch.zeros_like(without_churn)))
        self.assertGreater(float(with_churn.abs().sum()), 0.0)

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
