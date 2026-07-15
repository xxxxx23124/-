from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from src.diffusion_toybox.config import TrainConfig, default_train_config
from src.diffusion_toybox.diffusion.checkpoint import save_checkpoint
from src.diffusion_toybox.inference import sample_checkpoint
from src.diffusion_toybox.training.factory import (
    create_model,
    create_optimizer,
    create_trainer,
)


def tiny_inference_config() -> TrainConfig:
    payload = default_train_config().as_plain_dict()
    payload["data"].update(
        {
            "image_size": 128,
            "batch_size": 2,
            "gradient_accumulation_steps": 1,
            "num_workers": 0,
            "sample_mode": "mixed",
        }
    )
    payload["model"].update(
        {
            "sigma_emb_dim": 8,
            "sigma_hidden_dim": 16,
            "sigma_layers": 1,
            "num_experts": 1,
            "attn_head_dim": 4,
            "groups": 1,
            "dense_inc": 2,
            "dual_path_expansion_ratio": 2,
            "stem_channels": 4,
            "encoder_channels": [4, 4, 4],
            "encoder_blocks": [1, 1, 1],
            "decoder_blocks": [1, 1, 1],
            "decoder_channels": [4, 4, 4],
            "bottleneck_channels": 8,
            "bottleneck_inner_channels": 8,
            "bottleneck_layers": 1,
            "bottleneck_heads": 2,
            "bottleneck_ffn_mult": 2.0,
            "stage_transformer_blocks": 0,
            "encoder_attn_levels": [],
            "decoder_attn_levels": [],
            "encoder_attn_heads": 1,
            "decoder_attn_heads": 1,
            "ortho_weight": 0.0,
            "router_balance_weight": 0.0,
            "sigma_cond_conv_roles": ["final"],
            "gradient_checkpointing": False,
        }
    )
    payload["conditioning"].update(
        {
            "max_prompt_bytes": 64,
            "text_dim": 8,
            "text_layers": 1,
            "text_heads": 2,
            "text_ffn_mult": 2.0,
        }
    )
    payload["edm"].update(
        {
            "sample_num_steps": 1,
            "use_ortho_auxiliary_loss": False,
            "use_router_auxiliary_loss": False,
        }
    )
    payload["runtime"].update(
        {
            "device": "cpu",
            "torch_compile": False,
            "channels_last": False,
        }
    )
    payload["outputs"].update({"sample_batch_size": 1, "sample_nrow": 1})
    return TrainConfig.from_mapping(payload)


class InferenceTests(unittest.TestCase):
    def test_checkpoint_inference_writes_one_128_image_and_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "checkpoint.pt"
            config = tiny_inference_config()
            model = create_model(config)
            optimizer = create_optimizer(model, config)
            trainer = create_trainer(model, optimizer, config, device=torch.device("cpu"))
            save_checkpoint(
                checkpoint,
                trainer.model,
                trainer=trainer,
                extra={"step": 3, "train_config": config.as_plain_dict()},
            )

            path = sample_checkpoint(
                checkpoint,
                root / "samples",
                mode="full_image",
                prompt="style: fern; category: fern; palette: green",
                guidance_scale=1.0,
                command_id="test",
            )

            with Image.open(path) as image:
                self.assertEqual(image.size, (128, 128))
            sidecar = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(sidecar["mode"], "full_image")
            self.assertEqual(sidecar["step"], 3)
            self.assertEqual(sidecar["prompt"], "style: fern; category: fern; palette: green")
            self.assertEqual(Path(sidecar["checkpoint"]), checkpoint.resolve())


if __name__ == "__main__":
    unittest.main()
