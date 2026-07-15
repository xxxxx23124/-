from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import cast

import torch

from src.diffusion_toybox.diffusion.checkpoint import load_checkpoint, save_checkpoint
from src.diffusion_toybox.diffusion.config import EDMConfig, TorchCompileConfig
from src.diffusion_toybox.diffusion.ema import EMAModel
from src.diffusion_toybox.diffusion.losses import edm_loss
from src.diffusion_toybox.diffusion.preconditioning import EDMPrecond
from src.diffusion_toybox.diffusion.sampler import edm_sigma_schedule, sample_edm
from src.diffusion_toybox.diffusion.tensors import (
    ensure_finite_tensor,
    ensure_positive_sigma,
)
from src.diffusion_toybox.models.transunet.conditioning import FULL_IMAGE_TASK_ID


class TinyDenoiser(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = torch.nn.Conv2d(3, 3, kernel_size=1)

    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DirectZeroDenoiser(torch.nn.Module):
    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)


class WrongShapeDenoiser(torch.nn.Module):
    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return x[:, :, :, :1]


class HugeDenoiser(torch.nn.Module):
    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return torch.full_like(x, 1.0e20)


class NonfiniteDenoiser(torch.nn.Module):
    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        out.flatten()[0] = float("nan")
        return out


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


class ConditionalRecordingDenoiser(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.seen_masks: list[torch.Tensor] = []
        self.seen_tasks: list[torch.Tensor] = []

    def forward(
        self,
        x: torch.Tensor,
        sigma: torch.Tensor,
        token_ids: torch.Tensor,
        token_mask: torch.Tensor,
        task_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.seen_masks.append(token_mask.detach().clone())
        if task_ids is not None:
            self.seen_tasks.append(task_ids.detach().clone())
        conditioned = token_mask.any(dim=(1, 2)).to(dtype=x.dtype).view(-1, 1, 1, 1)
        return torch.ones_like(x) * conditioned * self.weight


class EDMTests(unittest.TestCase):
    def test_config_rejects_invalid_churn_settings_on_construction(self) -> None:
        with self.assertRaisesRegex(ValueError, "s_churn"):
            EDMConfig(s_churn=-1.0)
        with self.assertRaisesRegex(ValueError, "s_min"):
            EDMConfig(s_min=2.0, s_max=1.0)
        with self.assertRaisesRegex(ValueError, "s_noise"):
            EDMConfig(s_noise=-1.0)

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
        raw_inputs = raw.inputs
        raw_sigmas = raw.sigmas
        if raw_inputs is None or raw_sigmas is None:
            self.fail("RecordingDenoiser did not record its inputs.")
        self.assertTrue(torch.allclose(raw_inputs, c_in * x))
        self.assertTrue(torch.allclose(raw_sigmas, sigmas.log() / 4.0))

    def test_loss_rejects_invalid_sigma_values(self) -> None:
        config = EDMConfig(torch_compile=TorchCompileConfig(enabled=False))
        images = torch.zeros(2, 3, 2, 2)
        noise = torch.zeros_like(images)

        with self.assertRaisesRegex(ValueError, "sigma"):
            edm_loss(DirectZeroDenoiser(), images, config, sigmas=torch.tensor([0.0, 1.0]), noise=noise)

    def test_tensor_validation_still_rejects_bad_values_in_eager(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite"):
            ensure_finite_tensor("bad tensor", torch.tensor([1.0, float("nan")]))
        with self.assertRaisesRegex(ValueError, "positive"):
            ensure_positive_sigma("bad sigma", torch.tensor([1.0, 0.0]))

    def test_preconditioner_validation_does_not_graph_break_dynamo(self) -> None:
        torch_dynamo = __import__("torch._dynamo", fromlist=["explain", "reset"])
        explain = getattr(torch_dynamo, "explain", None)
        if not callable(explain):
            self.skipTest("torch._dynamo.explain is not available.")

        reset = getattr(torch_dynamo, "reset", None)
        if callable(reset):
            reset()

        config = EDMConfig(torch_compile=TorchCompileConfig(enabled=False))
        model = EDMPrecond(DirectZeroDenoiser(), config)
        x = torch.zeros(2, 3, 2, 2)
        sigmas = torch.ones(2)

        def forward(x_in: torch.Tensor, sigma_in: torch.Tensor) -> torch.Tensor:
            return model(x_in, sigma_in)

        try:
            report = explain(forward)(x, sigmas)
        finally:
            if callable(reset):
                reset()

        self.assertEqual(getattr(report, "graph_break_count", None), 0)
        self.assertEqual(getattr(report, "graph_count", None), 1)

    def test_loss_rejects_sigma_batch_length_mismatch(self) -> None:
        config = EDMConfig(torch_compile=TorchCompileConfig(enabled=False))
        images = torch.zeros(2, 3, 2, 2)

        with self.assertRaisesRegex(ValueError, "2 values"):
            edm_loss(DirectZeroDenoiser(), images, config, sigmas=torch.ones(3), noise=torch.zeros_like(images))

    def test_loss_rejects_noise_shape_mismatch(self) -> None:
        config = EDMConfig(torch_compile=TorchCompileConfig(enabled=False))
        images = torch.zeros(2, 3, 2, 2)

        with self.assertRaisesRegex(ValueError, "noise shape"):
            edm_loss(DirectZeroDenoiser(), images, config, sigmas=torch.ones(2), noise=torch.zeros(2, 3, 4, 4))

    def test_loss_rejects_wrong_shape_denoiser_output(self) -> None:
        config = EDMConfig(torch_compile=TorchCompileConfig(enabled=False))
        images = torch.zeros(2, 3, 2, 2)

        with self.assertRaisesRegex(ValueError, "denoiser output shape"):
            edm_loss(WrongShapeDenoiser(), images, config, sigmas=torch.ones(2), noise=torch.zeros_like(images))

    def test_loss_reports_context_for_nonfinite_denoiser_output(self) -> None:
        config = EDMConfig(torch_compile=TorchCompileConfig(enabled=False))
        images = torch.zeros(2, 3, 2, 2)

        with self.assertRaisesRegex(ValueError, "batch_shape=.*sigma_min=.*noisy_abs_max"):
            edm_loss(NonfiniteDenoiser(), images, config, sigmas=torch.ones(2), noise=torch.zeros_like(images))

    def test_loss_rejects_nonfinite_scalar_loss(self) -> None:
        config = EDMConfig(torch_compile=TorchCompileConfig(enabled=False))
        images = torch.zeros(2, 3, 2, 2)

        with self.assertRaisesRegex(ValueError, "denoising_loss"):
            edm_loss(HugeDenoiser(), images, config, sigmas=torch.ones(2), noise=torch.zeros_like(images))

    def test_ema_copy_restore(self) -> None:
        model = TinyDenoiser()
        ema = EMAModel(model, decay=0.5)
        original = [param.detach().clone() for param in model.parameters()]
        for param in model.parameters():
            param.data.add_(1.0)
        ema.update(model)
        with ema.average_parameters(model):
            self.assertFalse(all(torch.equal(a, b) for a, b in zip(original, model.parameters(), strict=False)))
        for expected, actual in zip([param + 1.0 for param in original], model.parameters(), strict=False):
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
        shape: tuple[int, int, int, int] = (1, 3, 2, 2)
        latents = torch.zeros(shape)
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

    def test_sampler_rejects_invalid_sample_shape(self) -> None:
        config = EDMConfig(torch_compile=TorchCompileConfig(enabled=False))
        bad_shape = cast(tuple[int, int, int, int], (1, 3, 2))

        with self.assertRaisesRegex(ValueError, "4D NCHW"):
            sample_edm(IdentityDenoiser(), bad_shape, config, device="cpu")

    def test_sampler_rejects_latents_shape_mismatch(self) -> None:
        config = EDMConfig(torch_compile=TorchCompileConfig(enabled=False))
        shape: tuple[int, int, int, int] = (1, 3, 2, 2)

        with self.assertRaisesRegex(ValueError, "latents shape"):
            sample_edm(
                IdentityDenoiser(),
                shape,
                config,
                device="cpu",
                latents=torch.zeros(1, 3, 2, 3),
            )

    def test_sampler_rejects_wrong_shape_denoiser_output(self) -> None:
        config = EDMConfig(num_steps=1, torch_compile=TorchCompileConfig(enabled=False))
        shape: tuple[int, int, int, int] = (1, 3, 2, 2)

        with self.assertRaisesRegex(ValueError, "denoiser output shape"):
            sample_edm(WrongShapeDenoiser(), shape, config, device="cpu")

    def test_cfg_uses_sequential_conditioned_and_unconditioned_calls(self) -> None:
        config = EDMConfig(num_steps=1, torch_compile=TorchCompileConfig(enabled=False))
        shape: tuple[int, int, int, int] = (1, 3, 2, 2)
        token_ids = torch.ones(1, 4, 8, dtype=torch.long)
        token_mask = torch.ones_like(token_ids, dtype=torch.bool)

        scale_one_model = ConditionalRecordingDenoiser()
        sample_edm(
            scale_one_model,
            shape,
            config,
            device="cpu",
            latents=torch.zeros(shape),
            token_ids=token_ids,
            token_mask=token_mask,
            guidance_scale=1.0,
        )
        self.assertEqual(len(scale_one_model.seen_masks), 1)
        self.assertTrue(scale_one_model.seen_masks[0].all())

        guided_model = ConditionalRecordingDenoiser()
        sample_edm(
            guided_model,
            shape,
            config,
            device="cpu",
            latents=torch.zeros(shape),
            token_ids=token_ids,
            token_mask=token_mask,
            guidance_scale=3.0,
        )
        self.assertEqual(len(guided_model.seen_masks), 2)
        self.assertTrue(guided_model.seen_masks[0].all())
        self.assertFalse(guided_model.seen_masks[1].any())

        task_model = ConditionalRecordingDenoiser()
        task_ids = torch.tensor([FULL_IMAGE_TASK_ID])
        sample_edm(
            task_model,
            shape,
            config,
            device="cpu",
            latents=torch.zeros(shape),
            token_ids=token_ids,
            token_mask=token_mask,
            task_ids=task_ids,
            guidance_scale=3.0,
        )
        self.assertEqual(len(task_model.seen_tasks), 2)
        self.assertTrue(torch.equal(task_model.seen_tasks[0], task_ids))
        self.assertTrue(torch.equal(task_model.seen_tasks[1], task_ids))
        self.assertTrue(task_model.seen_masks[0].all())
        self.assertFalse(task_model.seen_masks[1].any())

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
        for left, right in zip(model.parameters(), reloaded.parameters(), strict=False):
            self.assertTrue(torch.allclose(left, right))

    def test_checkpoint_rejects_schema_mismatch(self) -> None:
        model = TinyDenoiser()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old_checkpoint.pt"
            torch.save({"schema_version": 1, "model": model.state_dict()}, path)

            with self.assertRaisesRegex(ValueError, "schema_version"):
                load_checkpoint(path, TinyDenoiser())


if __name__ == "__main__":
    unittest.main()
