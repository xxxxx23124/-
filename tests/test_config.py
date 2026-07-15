from __future__ import annotations

import unittest

from pydantic import ValidationError

from src.diffusion_toybox.config import TrainConfig, default_train_config
from src.diffusion_toybox.config.schema import get_config_schema
from src.diffusion_toybox.diffusion.config import TorchCompileConfig
from src.diffusion_toybox.training.factory import (
    count_model_parameters,
    create_edm_config,
    create_model,
)


class ConfigTests(unittest.TestCase):
    def test_default_config_round_trips_to_plain_dict(self) -> None:
        config = default_train_config()
        payload = config.as_plain_dict()
        restored = TrainConfig.from_mapping(payload)
        self.assertEqual(restored.effective_batch_size, config.effective_batch_size)
        self.assertEqual(restored.effective_batch_size, 128)
        self.assertEqual(payload["data"]["batch_size"], 32)
        self.assertEqual(payload["data"]["gradient_accumulation_steps"], 4)
        self.assertEqual(payload["data"]["sample_mode"], "mixed")
        self.assertEqual(payload["data"]["image_size"], 128)
        self.assertEqual(payload["data"]["bad_sample_policy"], "raise")
        self.assertEqual(payload["data"]["max_bad_sample_retries"], 8)
        self.assertEqual(payload["model"]["spatial_num_experts"], 4)
        self.assertEqual(payload["model"]["bottleneck_ffn_hidden_channels"], 1408)
        self.assertNotIn("use_router_auxiliary_loss", payload["edm"])
        self.assertIs(payload["conditioning"]["enabled"], True)
        self.assertEqual(payload["conditioning"]["guidance_scale"], 3.0)
        self.assertIs(payload["runtime"]["compile_fallback_to_eager"], False)
        self.assertIs(payload["runtime"]["torch_compile"], False)
        self.assertEqual(payload["outputs"]["checkpoint_every"], 1000)
        self.assertEqual(payload["outputs"]["checkpoint_keep_last"], 3)
        self.assertEqual(payload["outputs"]["loss_spike_threshold"], 2.0)
        self.assertEqual(payload["outputs"]["grad_norm_spike_threshold"], 1000.0)
        self.assertNotIn("sample_every", payload["outputs"])
        self.assertNotIn("save_every", payload["outputs"])

    def test_partial_config_inherits_yaml_defaults(self) -> None:
        config = TrainConfig.from_mapping({"data": {"batch_size": 4}})
        self.assertEqual(config.data.batch_size, 4)
        self.assertEqual(config.model.spatial_num_experts, 4)

    def test_zero_auxiliary_weights_are_valid(self) -> None:
        config = TrainConfig.from_mapping(
            {"model": {"expert_ortho_weight": 0.0, "router_balance_weight": 0.0}}
        )
        self.assertEqual(config.model.expert_ortho_weight, 0.0)
        self.assertEqual(config.model.router_balance_weight, 0.0)

    def test_spike_thresholds_can_be_disabled(self) -> None:
        config = TrainConfig.from_mapping(
            {
                "outputs": {
                    "loss_spike_threshold": None,
                    "grad_norm_spike_threshold": None,
                }
            }
        )

        self.assertIsNone(config.outputs.loss_spike_threshold)
        self.assertIsNone(config.outputs.grad_norm_spike_threshold)

    def test_rejects_resume_and_init_from_together(self) -> None:
        payload = default_train_config().as_plain_dict()
        payload["paths"]["resume"] = "runs/a/checkpoints/latest.pt"
        payload["paths"]["init_from"] = "runs/b/checkpoints/latest.pt"
        with self.assertRaises(ValidationError):
            TrainConfig.from_mapping(payload)

    def test_rejects_invalid_literals(self) -> None:
        payload = default_train_config().as_plain_dict()
        payload["data"]["bad_sample_policy"] = "hide"
        with self.assertRaises(ValidationError):
            TrainConfig.from_mapping(payload)

        payload = default_train_config().as_plain_dict()
        payload["edm"]["noise_conditioning"] = "mystery"
        with self.assertRaises(ValidationError):
            TrainConfig.from_mapping(payload)

    def test_mixed_mode_requires_even_batch_and_positive_dense_increment(self) -> None:
        payload = default_train_config().as_plain_dict()
        payload["data"]["batch_size"] = 3
        with self.assertRaises(ValidationError):
            TrainConfig.from_mapping(payload)

        payload = default_train_config().as_plain_dict()
        payload["model"]["dense_inc"] = 0
        with self.assertRaises(ValidationError):
            TrainConfig.from_mapping(payload)

    def test_create_edm_config_maps_train_config_contract(self) -> None:
        config = default_train_config()
        edm_config = create_edm_config(config)
        self.assertIsInstance(edm_config.torch_compile, TorchCompileConfig)
        assert isinstance(edm_config.torch_compile, TorchCompileConfig)
        self.assertEqual(edm_config.noise_conditioning, config.edm.noise_conditioning)
        self.assertEqual(edm_config.gradient_accumulation_steps, config.data.gradient_accumulation_steps)
        self.assertEqual(edm_config.condition_dropout, config.conditioning.condition_dropout)
        self.assertEqual(edm_config.guidance_scale, config.conditioning.guidance_scale)
        self.assertEqual(edm_config.torch_compile.fallback_to_eager, config.runtime.compile_fallback_to_eager)

    def test_core_compile_fallback_matches_training_default(self) -> None:
        self.assertFalse(TorchCompileConfig().fallback_to_eager)

    def test_schema_is_grouped_from_pydantic_models(self) -> None:
        schema = get_config_schema()
        group_keys = [group["key"] for group in schema["groups"]]
        self.assertIn("paths", group_keys)
        self.assertIn("edm", group_keys)
        self.assertIn("conditioning", group_keys)
        data_group = next(group for group in schema["groups"] if group["key"] == "data")
        field_keys = [field["key"] for field in data_group["fields"]]
        self.assertIn("batch_size", field_keys)
        outputs_group = next(group for group in schema["groups"] if group["key"] == "outputs")
        output_keys = [field["key"] for field in outputs_group["fields"]]
        self.assertIn("checkpoint_every", output_keys)
        self.assertIn("checkpoint_keep_last", output_keys)
        self.assertIn("loss_spike_threshold", output_keys)
        self.assertIn("grad_norm_spike_threshold", output_keys)
        self.assertNotIn("sample_every", output_keys)
        self.assertNotIn("save_every", output_keys)
        model_group = next(group for group in schema["groups"] if group["key"] == "model")
        model_keys = [field["key"] for field in model_group["fields"]]
        self.assertIn("spatial_num_experts", model_keys)
        self.assertIn("bottleneck_ffn_hidden_channels", model_keys)
        self.assertNotIn("groups", model_keys)
        self.assertNotIn("router_entropy_weight", model_keys)

    def test_default_model_has_exact_target_parameter_count(self) -> None:
        model = create_model(default_train_config())
        total = count_model_parameters(model)["total"]
        self.assertEqual(total, 84_839_936)


if __name__ == "__main__":
    unittest.main()
