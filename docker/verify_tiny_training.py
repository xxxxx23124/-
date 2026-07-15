from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.diffusion_toybox.config import (  # noqa: E402
    TrainConfig,
    default_train_config,
    save_train_config,
)


def _tiny_training_payload(data_path: Path, output_dir: Path) -> dict:
    payload = default_train_config().as_plain_dict()
    payload["paths"].update(
        {
            "data_root": str(data_path),
            "output_dir": str(output_dir),
            "resume": None,
            "init_from": None,
        }
    )
    payload["data"].update(
        {
            "image_size": 8,
            "total_steps": 1,
            "batch_size": 2,
            "gradient_accumulation_steps": 1,
            "num_workers": 0,
            "pin_memory": False,
            "prefetch_factor": 2,
            "random_horizontal_flip": False,
            "random_geometric_augment": False,
        }
    )
    payload["optimizer"].update({"warmup_steps": 0})
    payload["edm"].update(
        {
            "sample_num_steps": 2,
            "ema_decay": None,
            "use_ortho_auxiliary_loss": True,
            "use_router_auxiliary_loss": True,
        }
    )
    payload["model"].update(
        {
            "sigma_emb_dim": 16,
            "sigma_hidden_dim": 32,
            "sigma_layers": 2,
            "sigma_fourier_scale": 16.0,
            "num_experts": 2,
            "attn_head_dim": 4,
            "rope_max_size": 8,
            "groups": 1,
            "dense_inc": 4,
            "dual_path_expansion_ratio": 2,
            "stem_channels": 8,
            "encoder_channels": [8],
            "encoder_blocks": [1],
            "decoder_blocks": [1],
            "decoder_channels": [8],
            "bottleneck_channels": 16,
            "bottleneck_inner_channels": 16,
            "bottleneck_layers": 1,
            "bottleneck_heads": 4,
            "bottleneck_ffn_mult": 2.0,
            "stage_transformer_blocks": 1,
            "stage_transformer_ffn_mult": 2.0,
            "encoder_attn_levels": [0],
            "decoder_attn_levels": [0],
            "encoder_attn_heads": 3,
            "decoder_attn_heads": 3,
            "gradient_checkpointing": False,
        }
    )
    payload["runtime"].update(
        {
            "channels_last": False,
            "torch_compile": True,
            "compile_backend": "inductor",
            "compile_mode": "default",
            "compile_fullgraph": False,
            "compile_require_cuda": True,
            "compile_fallback_to_eager": False,
            "device": "cuda",
            "profile_timing": False,
        }
    )
    payload["outputs"].update({"log_every": 1, "sample_batch_size": 1, "sample_nrow": 1})
    return payload


def _read_jsonl(path: Path) -> list[dict]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="diffusion_toybox_tiny_") as tmp_name:
        tmp = Path(tmp_name)
        data_path = tmp / "tiny_fractals.h5"
        output_dir = tmp / "run"
        config_path = tmp / "tiny_train.yaml"

        images = np.zeros((4, 8, 8, 3), dtype=np.uint8)
        images[:, 2:6, 2:6, :] = 192
        metadata = [
            json.dumps(
                {
                    "leaf_style": f"style_{index}",
                    "leaf_category": "fern",
                    "palette": {"name": "deep_green"},
                }
            )
            for index in range(4)
        ]
        with h5py.File(data_path, "w") as hdf5_file:
            hdf5_file.create_dataset("images", data=images)
            hdf5_file.create_dataset(
                "metadata_json",
                data=metadata,
                dtype=h5py.string_dtype(encoding="utf-8"),
            )

        config = TrainConfig.from_mapping(_tiny_training_payload(data_path, output_dir))
        save_train_config(config_path, config)

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        completed = subprocess.run(
            [sys.executable, "main.py", "train", str(config_path)],
            cwd=PROJECT_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        combined_output = completed.stdout + completed.stderr
        print(combined_output, end="")
        if completed.returncode != 0:
            raise SystemExit(completed.returncode)

        if "Graph break from `Tensor.item()`" in combined_output or "Tensor.item()" in combined_output:
            raise SystemExit("Dynamo Tensor.item() graph break was reported during tiny CUDA training.")

        metrics_path = output_dir / "metrics.jsonl"
        events_path = output_dir / "events.jsonl"
        latest_path = output_dir / "checkpoints" / "latest.pt"
        if not metrics_path.exists():
            raise SystemExit("Tiny training did not write metrics.jsonl.")
        if not latest_path.exists():
            raise SystemExit("Tiny training did not write checkpoints/latest.pt.")
        if not list((output_dir / "checkpoints").glob("final_step_*.pt")):
            raise SystemExit("Tiny training did not write a final checkpoint.")

        events = _read_jsonl(events_path)
        setup_events = [event for event in events if event.get("type") == "setup"]
        if not setup_events:
            raise SystemExit("Tiny training did not emit a setup event.")
        if setup_events[-1].get("payload", {}).get("torch_compile_enabled") is not True:
            raise SystemExit("Tiny training did not enable torch.compile.")

        metrics = _read_jsonl(metrics_path)
        latest_metrics = metrics[-1] if metrics else {}
        for key in (
            "mean_denoising_loss_full_image",
            "mean_denoising_loss_mosaic_2x2",
            "mean_sample_count_full_image",
            "mean_sample_count_mosaic_2x2",
        ):
            if key not in latest_metrics:
                raise SystemExit(f"Tiny mixed training did not emit {key}.")

        print("verify_tiny_training=ok")


if __name__ == "__main__":
    main()
