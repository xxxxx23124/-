from __future__ import annotations

import argparse
import json

from src.diffusion_toybox.config import (
    TrainConfig,
    default_train_config,
    save_train_config,
)
from src.diffusion_toybox.training.train import train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DiffusionToybox training and experiment panel.")
    subparsers = parser.add_subparsers(dest="command")

    train_parser = subparsers.add_parser("train", help="Run training from a YAML config.")
    train_parser.add_argument("config", nargs="?", default=None, help="Path to a training config YAML.")

    validate_parser = subparsers.add_parser("validate-config", help="Validate a YAML config and print normalized JSON.")
    validate_parser.add_argument("config", nargs="?", default=None, help="Path to a training config YAML.")

    default_parser = subparsers.add_parser("write-default-config", help="Write the current default training config.")
    default_parser.add_argument("path", help="Destination YAML path.")

    web_parser = subparsers.add_parser("web", help="Launch the local experiment panel.")
    web_parser.add_argument("--host", default="0.0.0.0")
    web_parser.add_argument("--port", type=int, default=8000)

    sample_parser = subparsers.add_parser("sample", help="Sample one image from a checkpoint.")
    sample_parser.add_argument("checkpoint", help="Training checkpoint path.")
    sample_parser.add_argument("--output-dir", required=True, help="Directory for the PNG and JSON sidecar.")
    sample_parser.add_argument("--mode", choices=("full_image", "mosaic_2x2"), required=True)
    sample_parser.add_argument("--prompt", default=None, help="Single full-image composite prompt.")
    sample_parser.add_argument("--prompts", nargs=4, default=None, help="Four mosaic prompts in slot order.")
    sample_parser.add_argument("--guidance-scale", type=float, default=None)
    sample_parser.add_argument("--command-id", default="offline")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        train(TrainConfig.from_file())
        return

    if args.command == "train":
        config = TrainConfig.from_file(args.config)
        train(config)
        return

    if args.command == "validate-config":
        config = TrainConfig.from_file(args.config)
        print(json.dumps(config.as_plain_dict(), indent=2, ensure_ascii=False, sort_keys=True))
        return

    if args.command == "write-default-config":
        save_train_config(args.path, default_train_config())
        print(args.path)
        return

    if args.command == "web":
        from src.diffusion_toybox.web.app import run_dev_server

        run_dev_server(host=args.host, port=args.port)
        return

    if args.command == "sample":
        from src.diffusion_toybox.inference import sample_checkpoint

        path = sample_checkpoint(
            args.checkpoint,
            args.output_dir,
            mode=args.mode,
            prompt=args.prompt,
            prompts=args.prompts,
            guidance_scale=args.guidance_scale,
            command_id=args.command_id,
        )
        print(path)
        return

    parser.error(f"unknown command: {args.command}")


if __name__ == "__main__":
    main()
