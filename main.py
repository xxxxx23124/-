from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.diffusion_toybox.config import TrainConfig, default_train_config, save_train_config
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
    return parser


def main() -> None:
    raw_args = sys.argv[1:]
    commands = {"train", "validate-config", "write-default-config", "web"}
    if raw_args and raw_args[0] == "--web":
        from src.diffusion_toybox.web.app import run_dev_server

        run_dev_server()
        return
    if raw_args and raw_args[0] not in commands and not raw_args[0].startswith("-"):
        if len(raw_args) > 1:
            raise SystemExit("Usage: python main.py [path/to/train.yaml]")
        train(TrainConfig.from_file(Path(raw_args[0])))
        return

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

    parser.error(f"unknown command: {args.command}")


if __name__ == "__main__":
    main()
