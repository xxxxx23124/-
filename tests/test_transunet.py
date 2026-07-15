from __future__ import annotations

import copy
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.diffusion_toybox.models.transunet import (
    DiffusionTransUNet,
    Factory,
    RoPE2D,
    SparseDepthwiseExpertConv2d,
    TransUNetConfig,
)


def tiny_transunet_config(*, gradient_checkpointing: bool = False) -> TransUNetConfig:
    return TransUNetConfig(
        image_size=8,
        sigma_emb_dim=16,
        sigma_hidden_dim=32,
        sigma_layers=2,
        sigma_fourier_scale=16.0,
        spatial_num_experts=4,
        expert_router_hidden_dim=8,
        attn_head_dim=4,
        rope_max_size=8,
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
        bottleneck_ffn_hidden_channels=32,
        stage_transformer_blocks=1,
        stage_transformer_ffn_mult=2.0,
        use_qk_norm=True,
        mp_residual=True,
        encoder_attn_levels=(0,),
        decoder_attn_levels=(0,),
        encoder_attn_heads=3,
        decoder_attn_heads=3,
        expert_ortho_weight=1.0e-5,
        router_balance_weight=0.01,
        gradient_checkpointing=gradient_checkpointing,
        conditioning_enabled=False,
    )


def make_expert_layer() -> SparseDepthwiseExpertConv2d:
    return SparseDepthwiseExpertConv2d(
        channels=4,
        sigma_emb_dim=8,
        kernel_size=7,
        padding=3,
        num_experts=4,
        router_hidden_dim=6,
    )


class TransUNetTests(unittest.TestCase):
    def test_factory_default_activation_is_silu(self) -> None:
        factory = Factory(sigma_emb_dim=16)
        self.assertIsInstance(factory.get_act(), torch.nn.SiLU)

    def test_tiny_model_forward_shape_expert_structure_and_no_biases(self) -> None:
        model = DiffusionTransUNet(config=tiny_transunet_config())
        model.eval()

        x = torch.randn(2, 3, 8, 8)
        sigma = torch.ones(2)
        with torch.no_grad():
            out = model(x, sigma)

        self.assertEqual(tuple(out.shape), tuple(x.shape))
        self.assertEqual(len(model.expert_conv_layers), 2)
        for expert_layer in model.expert_conv_layers:
            self.assertEqual(tuple(expert_layer.weight.shape), (4, expert_layer.channels, 1, 7, 7))
            hard_usage, soft_entropy = expert_layer.get_routing_metrics()
            assert hard_usage is not None and soft_entropy is not None
            self.assertAlmostEqual(float(hard_usage.sum()), 1.0, places=6)
            self.assertTrue(torch.isfinite(soft_entropy))
        for submodule in model.modules():
            if isinstance(submodule, (torch.nn.Linear, torch.nn.Conv2d)):
                self.assertIsNone(submodule.bias)
        self.assertFalse([name for name, _ in model.named_parameters() if name.endswith("bias")])
        self.assertFalse(any(isinstance(module, torch.nn.LayerNorm) for module in model.modules()))

    def test_zero_input_has_no_default_image_output(self) -> None:
        model = DiffusionTransUNet(config=tiny_transunet_config())
        model.eval()
        with torch.no_grad():
            out = model(torch.zeros(2, 3, 8, 8), torch.ones(2))
        self.assertTrue(torch.allclose(out, torch.zeros_like(out), atol=1e-6))

    def test_sparse_top1_straight_through_routes_and_gradients(self) -> None:
        layer = make_expert_layer()
        layer.train()
        x = torch.randn(8, 4, 6, 6, requires_grad=True)
        sigma_emb = torch.randn(8, 8)

        def balanced_st_gumbel(logits, **_kwargs):
            soft = logits.softmax(dim=1)
            indices = torch.arange(logits.shape[0], device=logits.device) % logits.shape[1]
            hard = F.one_hot(indices, num_classes=logits.shape[1]).to(logits.dtype)
            return hard - soft.detach() + soft

        with patch("src.diffusion_toybox.models.transunet.layers.F.gumbel_softmax", balanced_st_gumbel):
            layer(x, sigma_emb).square().mean().backward()

        hard_usage, _ = layer.get_routing_metrics()
        assert hard_usage is not None
        self.assertTrue(torch.equal(hard_usage, torch.full_like(hard_usage, 0.25)))
        assert layer.weight.grad is not None
        self.assertTrue(all(layer.weight.grad[expert].abs().sum() > 0 for expert in range(4)))
        router_grad = sum(
            float(parameter.grad.abs().sum())
            for parameter in layer.router.parameters()
            if parameter.grad is not None
        )
        self.assertGreater(router_grad, 0.0)

    def test_eval_routing_is_deterministic(self) -> None:
        layer = make_expert_layer()
        layer.eval()
        x = torch.randn(5, 4, 6, 6)
        sigma_emb = torch.randn(5, 8)
        with torch.no_grad():
            first = layer(x, sigma_emb)
            first_usage = layer.get_routing_metrics()[0]
            assert first_usage is not None
            first_usage = first_usage.clone()
            second = layer(x, sigma_emb)
            second_usage = layer.get_routing_metrics()[0]
            assert second_usage is not None
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(first_usage, second_usage))

    def test_checkpoint_preserves_gumbel_route_and_gradients(self) -> None:
        baseline = make_expert_layer()
        baseline.train()
        checkpointed = copy.deepcopy(baseline)
        checkpointed.train()
        x_baseline = torch.randn(12, 4, 6, 6, requires_grad=True)
        x_checkpointed = x_baseline.detach().clone().requires_grad_(True)
        sigma_emb = torch.randn(12, 8)

        torch.manual_seed(123)
        baseline(x_baseline, sigma_emb).square().mean().backward()
        torch.manual_seed(123)
        checkpoint(
            checkpointed,
            x_checkpointed,
            sigma_emb,
            use_reentrant=False,
            preserve_rng_state=True,
        ).square().mean().backward()

        assert x_baseline.grad is not None and x_checkpointed.grad is not None
        self.assertTrue(torch.allclose(x_baseline.grad, x_checkpointed.grad, atol=1e-6, rtol=1e-5))
        for left, right in zip(baseline.parameters(), checkpointed.parameters(), strict=True):
            if left.grad is None or right.grad is None:
                self.assertIs(left.grad, right.grad)
            else:
                self.assertTrue(torch.allclose(left.grad, right.grad, atol=1e-6, rtol=1e-5))

    def test_balance_loss_is_zero_for_uniform_and_positive_for_collapse(self) -> None:
        layer = make_expert_layer()
        layer._last_soft_probabilities = torch.full((8, 4), 0.25)
        self.assertEqual(float(layer.get_router_balance_loss()), 0.0)
        layer._last_soft_probabilities = F.one_hot(torch.zeros(8, dtype=torch.long), 4).float()
        self.assertGreater(float(layer.get_router_balance_loss()), 0.0)

    def test_ortho_loss_distinguishes_identical_and_orthogonal_kernels(self) -> None:
        layer = make_expert_layer()
        with torch.no_grad():
            layer.weight.zero_()
            layer.weight[:, :, 0, 0, 0] = 1.0
        identical_loss = layer.get_ortho_loss()

        with torch.no_grad():
            layer.weight.zero_()
            for expert in range(4):
                layer.weight[expert, :, 0, 0, expert] = 1.0
        orthogonal_loss = layer.get_ortho_loss()
        orthogonal_loss.backward()

        self.assertGreater(float(identical_loss.detach()), float(orthogonal_loss.detach()))
        assert layer.weight.grad is not None
        self.assertTrue(torch.isfinite(layer.weight.grad).all())

    def test_auxiliary_losses_and_metrics_are_finite_scalars(self) -> None:
        model = DiffusionTransUNet(config=tiny_transunet_config()).train()
        model(torch.randn(8, 3, 8, 8), torch.ones(8))
        self.assertTrue(torch.isfinite(model.get_ortho_auxiliary_loss()))
        self.assertTrue(torch.isfinite(model.get_router_auxiliary_loss()))
        metrics = model.get_expert_metrics()
        self.assertEqual(set(metrics), {
            "expert_hard_usage_0",
            "expert_hard_usage_1",
            "expert_hard_usage_2",
            "expert_hard_usage_3",
            "expert_soft_entropy",
        })
        self.assertTrue(all(value.ndim == 0 and torch.isfinite(value) for value in metrics.values()))

    def test_structural_invariants_raise_explicit_errors(self) -> None:
        with self.assertRaisesRegex(ValueError, "dim must be 4"):
            RoPE2D(dim=6)
        with self.assertRaisesRegex(ValueError, "channels must be positive"):
            SparseDepthwiseExpertConv2d(channels=0, sigma_emb_dim=8, kernel_size=7)
        with self.assertRaisesRegex(ValueError, "in_channels should be 3"):
            DiffusionTransUNet(in_channels=1, config=tiny_transunet_config())


if __name__ == "__main__":
    unittest.main()
