from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from shutil import which

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PNPM = which("pnpm.cmd") or which("pnpm") or "pnpm"

CHECKS = (
    (
        "ruff",
        [sys.executable, "-m", "ruff", "check", "src", "tests", "scripts", "main.py"],
        PROJECT_ROOT,
    ),
    (
        "mypy",
        [
            sys.executable,
            "-m",
            "mypy",
            "src",
            "tests",
            "main.py",
        ],
        PROJECT_ROOT,
    ),
    (
        "unittest",
        [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
        PROJECT_ROOT,
    ),
    (
        "frontend-build",
        [PNPM, "run", "build"],
        PROJECT_ROOT / "frontend",
    ),
)


def main() -> int:
    for name, command, cwd in CHECKS:
        print(f"==> {name}", flush=True)
        completed = subprocess.run(command, cwd=cwd, check=False)
        if completed.returncode != 0:
            return completed.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
