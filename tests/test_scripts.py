from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECK_H5 = PROJECT_ROOT / "scripts" / "check_h5.py"


class ScriptTests(unittest.TestCase):
    def run_check_h5(self, path: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(CHECK_H5), str(path), "--batch-size", "1"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_check_h5_returns_success_for_valid_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "valid.h5"
            with h5py.File(path, "w") as hdf5_file:
                hdf5_file.create_dataset("images", data=np.zeros((2, 8, 8, 3), dtype=np.uint8))

            completed = self.run_check_h5(path)

            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("校验通过", completed.stdout)

    def test_check_h5_returns_failure_for_missing_or_malformed_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            malformed = root / "malformed.h5"
            with h5py.File(malformed, "w") as hdf5_file:
                hdf5_file.create_dataset("images", data=np.zeros((2, 8, 8), dtype=np.uint8))

            for path in (root / "missing.h5", malformed):
                with self.subTest(path=path.name):
                    completed = self.run_check_h5(path)
                    self.assertEqual(completed.returncode, 1)
                    self.assertIn("校验失败", completed.stderr)


if __name__ == "__main__":
    unittest.main()
