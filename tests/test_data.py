from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.diffusion_toybox.data.fractal_dataset import FractalDataset


class FractalDatasetTests(unittest.TestCase):
    def test_missing_image_directory_fails_fast(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing"
            with self.assertRaises(FileNotFoundError):
                FractalDataset(root=missing)

    def test_bad_sample_policy_raise_reports_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_path = root / "bad.png"
            bad_path.write_bytes(b"not a png")
            dataset = FractalDataset(root=root, image_size=8, bad_sample_policy="raise")

            with self.assertRaisesRegex(RuntimeError, "bad.png"):
                _ = dataset[0]

    def test_bad_sample_policy_skip_uses_bounded_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bad.png").write_bytes(b"not a png")
            Image.new("RGB", (8, 8), color=(128, 96, 32)).save(root / "good.png")
            dataset = FractalDataset(
                root=root,
                image_size=8,
                bad_sample_policy="skip",
                max_bad_sample_retries=1,
                random_horizontal_flip=False,
                random_geometric_augment=False,
            )

            sample = dataset[0]

            self.assertEqual(tuple(sample.shape), (3, 8, 8))

    def test_bad_sample_policy_skip_fails_after_retries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bad.png").write_bytes(b"not a png")
            dataset = FractalDataset(root=root, image_size=8, bad_sample_policy="skip", max_bad_sample_retries=0)

            with self.assertRaisesRegex(RuntimeError, "after 1 attempts"):
                _ = dataset[0]


if __name__ == "__main__":
    unittest.main()
