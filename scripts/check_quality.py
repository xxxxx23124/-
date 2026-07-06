from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKS = (
    (
        "ruff",
        [sys.executable, "-m", "ruff", "check", "src", "tests", "main.py"],
    ),
    (
        "mypy",
        [
            sys.executable,
            "-m",
            "mypy",
            "src/diffusion_toybox/diffusion",
            "src/diffusion_toybox/models/transunet.py",
            "tests/test_edm.py",
            "tests/test_transunet.py",
        ],
    ),
    (
        "unittest",
        [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
    ),
)


def main() -> int:
    for name, command in CHECKS:
        print(f"==> {name}", flush=True)
        completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
        if completed.returncode != 0:
            return completed.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
