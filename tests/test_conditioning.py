from __future__ import annotations

import unittest

import torch

from src.diffusion_toybox.diffusion.config import EDMConfig, TorchCompileConfig
from src.diffusion_toybox.diffusion.losses import edm_loss
from src.diffusion_toybox.diffusion.preconditioning import EDMPrecond
from src.diffusion_toybox.diffusion.trainer import EDMTrainer
from src.diffusion_toybox.models.transunet import (
    FULL_IMAGE_TASK_ID,
    MOSAIC_2X2_TASK_ID,
    BytePromptTokenizer,
    DiffusionTransUNet,
    TextConditionEncoder,
    TextCrossAttention,
    TransUNetConfig,
)


def conditioned_tiny_config() -> TransUNetConfig:
    return TransUNetConfig(
        image_size=8,
        sigma_emb_dim=16,
        sigma_hidden_dim=32,
        sigma_layers=2,
        num_experts=2,
        attn_head_dim=4,
        rope_max_size=8,
        groups=1,
        dense_inc=4,
        dual_path_expansion_ratio=2,
        stem_channels=8,
        encoder_channels=(8,),
        encoder_blocks=(1,),
        decoder_blocks=(1,),
        decoder_channels=(8,),
        bottleneck_channels=16,
        bottleneck_inner_channels=16,
        bottleneck_layers=1,
        bottleneck_heads=4,
        bottleneck_ffn_mult=2.0,
        stage_transformer_blocks=1,
        stage_transformer_ffn_mult=2.0,
        encoder_attn_levels=(0,),
        decoder_attn_levels=(0,),
        encoder_attn_heads=3,
        decoder_attn_heads=3,
        sigma_cond_conv_roles=("final",),
        conditioning_enabled=True,
        text_max_length=32,
        text_dim=16,
        text_layers=1,
        text_heads=4,
        text_ffn_mult=2.0,
    )


class ConditioningTests(unittest.TestCase):
    def test_byte_tokenizer_is_deterministic_and_normalizes_labels(self) -> None:
        tokenizer = BytePromptTokenizer(64)
        left_ids, left_mask = tokenizer.encode_prompt("  Asymmetric_Sprig  ")
        right_ids, right_mask = tokenizer.encode_prompt("asymmetric sprig")

        self.assertTrue(torch.equal(left_ids, right_ids))
        self.assertTrue(torch.equal(left_mask, right_mask))
        with self.assertRaisesRegex(ValueError, "maximum"):
            tokenizer.encode_prompt("x" * 63)

        full_ids, full_mask = tokenizer.encode_full_prompt("classic fern")
        self.assertEqual(tuple(full_ids.shape), (4, 64))
        self.assertTrue(full_mask[0].any())
        self.assertFalse(full_mask[1:].any())

    def test_null_context_is_finite(self) -> None:
        encoder = TextConditionEncoder(max_length=16, dim=16, num_layers=1, num_heads=4, ffn_mult=2.0)
        token_ids = torch.zeros(2, 4, 16, dtype=torch.long)
        token_mask = torch.zeros_like(token_ids, dtype=torch.bool)

        task_ids = torch.tensor([FULL_IMAGE_TASK_ID, MOSAIC_2X2_TASK_ID])
        context, context_mask = encoder(token_ids, token_mask, task_ids)

        self.assertEqual(tuple(context.shape), (2, 5, 16))
        self.assertTrue(torch.isfinite(context).all())
        self.assertEqual(context_mask.sum(dim=1).tolist(), [1, 1])

    def test_quadrant_mask_allows_global_and_matching_slot_only(self) -> None:
        mask = TextCrossAttention._slot_attention_mask(4, 4, torch.device("cpu"))

        self.assertEqual(mask.sum(dim=1).tolist(), [2] * 16)
        self.assertTrue(mask[0, 0] and mask[0, 1])
        self.assertTrue(mask[3, 0] and mask[3, 2])
        self.assertTrue(mask[12, 0] and mask[12, 3])
        self.assertTrue(mask[15, 0] and mask[15, 4])

        task_mask = TextCrossAttention._task_attention_mask(
            4,
            4,
            torch.tensor([FULL_IMAGE_TASK_ID, MOSAIC_2X2_TASK_ID]),
            torch.device("cpu"),
        )
        self.assertTrue(task_mask[0, :, :2].all())
        self.assertFalse(task_mask[0, :, 2:].any())
        self.assertTrue(torch.equal(task_mask[1], mask))

    def test_conditioned_model_backpropagates_to_text_embedding(self) -> None:
        model = DiffusionTransUNet(config=conditioned_tiny_config())
        tokenizer = BytePromptTokenizer(32)
        token_ids, token_mask = tokenizer.encode_prompts(("fern", "leaf", "grass", "fan"))
        full_ids, full_mask = tokenizer.encode_full_prompt("fern")
        batch_ids = torch.stack((full_ids, token_ids), dim=0)
        batch_mask = torch.stack((full_mask, token_mask), dim=0)
        task_ids = torch.tensor([FULL_IMAGE_TASK_ID, MOSAIC_2X2_TASK_ID])

        output = model(
            torch.randn(2, 3, 8, 8),
            torch.ones(2),
            batch_ids,
            batch_mask,
            task_ids,
        )
        output.square().mean().backward()

        self.assertTrue(torch.isfinite(output).all())
        assert model.text_conditioner is not None
        gradient = model.text_conditioner.token_embedding.weight.grad
        self.assertIsNotNone(gradient)
        assert gradient is not None
        self.assertGreater(float(gradient.abs().sum()), 0.0)
        task_gradient = model.text_conditioner.task_embedding.weight.grad
        self.assertIsNotNone(task_gradient)
        assert task_gradient is not None
        self.assertGreater(float(task_gradient.abs().sum()), 0.0)
        self.assertFalse([name for name, _ in model.named_parameters() if name.endswith("bias")])

    def test_mixed_trainer_reports_both_tasks_with_full_condition_dropout(self) -> None:
        model = DiffusionTransUNet(config=conditioned_tiny_config())
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3)
        trainer = EDMTrainer(
            model,
            optimizer,
            EDMConfig(
                gradient_accumulation_steps=1,
                condition_dropout=1.0,
                ema_decay=None,
                channels_last=False,
                torch_compile=TorchCompileConfig(enabled=False),
            ),
            device="cpu",
        )
        tokenizer = BytePromptTokenizer(32)
        full_ids, full_mask = tokenizer.encode_full_prompt("fern")
        mosaic_ids, mosaic_mask = tokenizer.encode_prompts(("fern", "leaf", "grass", "fan"))
        batch = {
            "images": torch.randn(2, 3, 8, 8),
            "token_ids": torch.stack((full_ids, mosaic_ids)),
            "token_mask": torch.stack((full_mask, mosaic_mask)),
            "task_ids": torch.tensor([FULL_IMAGE_TASK_ID, MOSAIC_2X2_TASK_ID]),
        }

        logs = trainer.train_batch(batch, generator=torch.Generator().manual_seed(7))

        self.assertEqual(logs["sample_count_full_image"], 1.0)
        self.assertEqual(logs["sample_count_mosaic_2x2"], 1.0)
        self.assertTrue(torch.isfinite(torch.tensor(logs["denoising_loss_full_image"])))
        self.assertTrue(torch.isfinite(torch.tensor(logs["denoising_loss_mosaic_2x2"])))
        self.assertEqual(trainer.global_step, 1)

    def test_fixed_mixed_batch_can_reduce_both_task_losses(self) -> None:
        torch.manual_seed(3)
        model = DiffusionTransUNet(config=conditioned_tiny_config())
        edm_config = EDMConfig(
            ema_decay=None,
            channels_last=False,
            torch_compile=TorchCompileConfig(enabled=False),
        )
        denoiser = EDMPrecond(model, edm_config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2.0e-3)
        tokenizer = BytePromptTokenizer(32)
        full_ids, full_mask = tokenizer.encode_full_prompt("fern")
        mosaic_ids, mosaic_mask = tokenizer.encode_prompts(("fern", "leaf", "grass", "fan"))
        token_ids = torch.stack((full_ids, mosaic_ids))
        token_mask = torch.stack((full_mask, mosaic_mask))
        task_ids = torch.tensor([FULL_IMAGE_TASK_ID, MOSAIC_2X2_TASK_ID])
        images = torch.stack((torch.full((3, 8, 8), -0.5), torch.full((3, 8, 8), 0.5)))
        sigmas = torch.ones(2)
        noise = torch.zeros_like(images)

        with torch.no_grad():
            _, initial = edm_loss(
                denoiser,
                images,
                edm_config,
                sigmas=sigmas,
                noise=noise,
                token_ids=token_ids,
                token_mask=token_mask,
                task_ids=task_ids,
            )
        for _ in range(20):
            optimizer.zero_grad(set_to_none=True)
            loss, _ = edm_loss(
                denoiser,
                images,
                edm_config,
                sigmas=sigmas,
                noise=noise,
                token_ids=token_ids,
                token_mask=token_mask,
                task_ids=task_ids,
            )
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            _, final = edm_loss(
                denoiser,
                images,
                edm_config,
                sigmas=sigmas,
                noise=noise,
                token_ids=token_ids,
                token_mask=token_mask,
                task_ids=task_ids,
            )

        self.assertLess(
            float(final["denoising_loss_full_image"]),
            float(initial["denoising_loss_full_image"]),
        )
        self.assertLess(
            float(final["denoising_loss_mosaic_2x2"]),
            float(initial["denoising_loss_mosaic_2x2"]),
        )


if __name__ == "__main__":
    unittest.main()
