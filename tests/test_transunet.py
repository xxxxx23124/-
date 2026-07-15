from __future__ import annotations

import unittest

import torch

from src.diffusion_toybox.models.transunet import (
    DiffusionTransUNet,
    Factory,
    RoPE2D,
    SigmaCondConv2d,
    TransUNetConfig,
)


def tiny_transunet_config(*, collect_router_auxiliary_loss: bool = False) -> TransUNetConfig:
    return TransUNetConfig(
        image_size=8,
        sigma_emb_dim=16,
        sigma_hidden_dim=32,
        sigma_layers=2,
        sigma_fourier_scale=16.0,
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
        use_qk_norm=True,
        mp_residual=True,
        encoder_attn_levels=(0,),
        decoder_attn_levels=(0,),
        encoder_attn_heads=3,
        decoder_attn_heads=3,
        collect_router_auxiliary_loss=collect_router_auxiliary_loss,
        sigma_cond_conv_roles=("dual_path_spatial", "bottleneck_proj", "final"),
        conditioning_enabled=False,
    )


class TransUNetTests(unittest.TestCase):
    def test_factory_default_activation_is_silu(self) -> None:
        factory = Factory(sigma_emb_dim=16)

        self.assertIsInstance(factory.get_act(), torch.nn.SiLU)

    def test_tiny_model_forward_shape_and_biases_disabled(self) -> None:
        model = DiffusionTransUNet(config=tiny_transunet_config())
        model.eval()

        x = torch.randn(2, 3, 8, 8)
        sigma = torch.ones(2)
        with torch.no_grad():
            out = model(x, sigma)

        self.assertEqual(tuple(out.shape), tuple(x.shape))
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                self.assertIsNone(module.bias)
            if isinstance(module, torch.nn.Conv2d):
                self.assertIsNone(module.bias)
            if isinstance(module, SigmaCondConv2d):
                self.assertIsNone(module.bias)
        self.assertFalse([name for name, _ in model.named_parameters() if name.endswith("bias")])
        self.assertFalse(any(isinstance(module, torch.nn.LayerNorm) for module in model.modules()))

    def test_zero_input_has_no_default_image_output(self) -> None:
        model = DiffusionTransUNet(config=tiny_transunet_config())
        model.eval()

        x = torch.zeros(2, 3, 8, 8)
        sigma = torch.ones(2)
        with torch.no_grad():
            out = model(x, sigma)

        self.assertTrue(torch.allclose(out, torch.zeros_like(out), atol=1e-6))

    def test_auxiliary_losses_return_scalars(self) -> None:
        model = DiffusionTransUNet(config=tiny_transunet_config(collect_router_auxiliary_loss=True))
        model.train()

        x = torch.randn(2, 3, 8, 8)
        sigma = torch.ones(2)
        out = model(x, sigma)
        self.assertEqual(tuple(out.shape), tuple(x.shape))

        ortho_loss = model.get_ortho_auxiliary_loss()
        router_loss = model.get_router_auxiliary_loss(balance_weight=1.0e-6, entropy_weight=1.0e-6)

        self.assertEqual(tuple(ortho_loss.shape), ())
        self.assertEqual(tuple(router_loss.shape), ())
        self.assertTrue(torch.isfinite(ortho_loss))
        self.assertTrue(torch.isfinite(router_loss))

    def test_router_auxiliary_loss_survives_compile_backend_eager(self) -> None:
        if not hasattr(torch, "compile"):
            self.skipTest("torch.compile is not available.")

        config = tiny_transunet_config(collect_router_auxiliary_loss=True)
        config.gradient_checkpointing = False
        model = DiffusionTransUNet(config=config)
        model.train()

        torch_dynamo = __import__("torch._dynamo", fromlist=["reset"])
        reset = getattr(torch_dynamo, "reset", None)
        if callable(reset):
            reset()

        try:
            compiled = torch.compile(model, backend="eager", fullgraph=False)
            x = torch.randn(2, 3, 8, 8)
            sigma = torch.ones(2)
            out = compiled(x, sigma)
            router_loss = model.get_router_auxiliary_loss(balance_weight=1.0e-6, entropy_weight=1.0e-6)
        finally:
            if callable(reset):
                reset()

        self.assertEqual(tuple(out.shape), tuple(x.shape))
        self.assertEqual(tuple(router_loss.shape), ())
        self.assertTrue(torch.isfinite(router_loss))

    def test_structural_invariants_raise_explicit_errors(self) -> None:
        with self.assertRaisesRegex(ValueError, "dim must be 4"):
            RoPE2D(dim=6)
        with self.assertRaisesRegex(ValueError, "in_channels must be divisible"):
            SigmaCondConv2d(
                in_channels=3,
                out_channels=4,
                sigma_emb_dim=8,
                kernel_size=3,
                groups=2,
            )
        with self.assertRaisesRegex(ValueError, "in_channels should be 3"):
            DiffusionTransUNet(in_channels=1, config=tiny_transunet_config())


if __name__ == "__main__":
    unittest.main()
