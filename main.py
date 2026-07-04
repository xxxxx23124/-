from __future__ import annotations

import sys
from pathlib import Path

from src.diffusion_toybox.training.train import TrainConfig, train


def usage() -> str:
    return (
        "Usage:\n"
        "  python main.py                    # train with configs/defaults/train.yaml\n"
        "  python main.py path/to/train.yaml # train with a saved config\n"
        "  python main.py --web              # launch the local web UI\n"
    )


def main() -> None:
    args = sys.argv[1:]
    if args and args[0] in {"-h", "--help"}:
        print(usage())
        return
    if args and args[0] == "--web":
        from src.diffusion_toybox.web.app import run_dev_server

        run_dev_server()
        return

    if len(args) > 1:
        raise SystemExit(usage())
    config_path = Path(args[0]) if args else None
    config = TrainConfig.from_file(config_path)
    train(config)


if __name__ == "__main__":
    main()