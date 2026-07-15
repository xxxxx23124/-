from __future__ import annotations

import unittest

import torch

from src.diffusion_toybox.models.transunet import (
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

    def test_null_context_is_finite(self) -> None:
        encoder = TextConditionEncoder(max_length=16, dim=16, num_layers=1, num_heads=4, ffn_mult=2.0)
        token_ids = torch.zeros(2, 4, 16, dtype=torch.long)
        token_mask = torch.zeros_like(token_ids, dtype=torch.bool)

        context = encoder(token_ids, token_mask)

        self.assertEqual(tuple(context.shape), (2, 5, 16))
        self.assertTrue(torch.isfinite(context).all())

    def test_quadrant_mask_allows_global_and_matching_slot_only(self) -> None:
        mask = TextCrossAttention._slot_attention_mask(4, 4, torch.device("cpu"))

        self.assertEqual(mask.sum(dim=1).tolist(), [2] * 16)
        self.assertTrue(mask[0, 0] and mask[0, 1])
        self.assertTrue(mask[3, 0] and mask[3, 2])
        self.assertTrue(mask[12, 0] and mask[12, 3])
        self.assertTrue(mask[15, 0] and mask[15, 4])

    def test_conditioned_model_backpropagates_to_text_embedding(self) -> None:
        model = DiffusionTransUNet(config=conditioned_tiny_config())
        tokenizer = BytePromptTokenizer(32)
        token_ids, token_mask = tokenizer.encode_prompts(("fern", "leaf", "grass", "fan"))

        output = model(
            torch.randn(2, 3, 8, 8),
            torch.ones(2),
            token_ids.unsqueeze(0).expand(2, -1, -1),
            token_mask.unsqueeze(0).expand(2, -1, -1),
        )
        output.square().mean().backward()

        self.assertTrue(torch.isfinite(output).all())
        assert model.text_conditioner is not None
        gradient = model.text_conditioner.token_embedding.weight.grad
        self.assertIsNotNone(gradient)
        assert gradient is not None
        self.assertGreater(float(gradient.abs().sum()), 0.0)
        self.assertFalse([name for name, _ in model.named_parameters() if name.endswith("bias")])


if __name__ == "__main__":
    unittest.main()
