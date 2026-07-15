from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch
from PIL import Image

from src.diffusion_toybox.data.fractal_dataset import FractalDataset
from src.diffusion_toybox.models.transunet.conditioning import (
    FULL_IMAGE_TASK_ID,
    MOSAIC_2X2_TASK_ID,
    BytePromptTokenizer,
    metadata_to_prompt,
)
from src.diffusion_toybox.training.factory import BalancedMixedBatchSampler


class FractalDatasetTests(unittest.TestCase):
    @staticmethod
    def _write_hdf5(path: Path, *, include_metadata: bool = True) -> list[dict]:
        colors = [0, 64, 128, 255]
        metadata = [
            {
                "leaf_style": f"style_{index}",
                "leaf_category": f"category_{index}",
                "palette": {"name": f"palette_{index}"},
            }
            for index in range(4)
        ]
        images = np.stack(
            [np.full((8, 8, 3), color, dtype=np.uint8) for color in colors],
            axis=0,
        )
        with h5py.File(path, "w") as hdf5_file:
            hdf5_file.create_dataset("images", data=images)
            if include_metadata:
                string_dtype = h5py.string_dtype(encoding="utf-8")
                hdf5_file.create_dataset(
                    "metadata_json",
                    data=[json.dumps(item) for item in metadata],
                    dtype=string_dtype,
                )
        return metadata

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

    def test_conditioned_retry_does_not_count_excluded_indices(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fractals.h5"
            self._write_hdf5(path)
            dataset = FractalDataset(
                root=path,
                image_size=8,
                sample_mode="mosaic_2x2",
                bad_sample_policy="skip",
                max_bad_sample_retries=1,
                random_horizontal_flip=False,
                random_geometric_augment=False,
            )
            attempted: list[int] = []

            def load(index: int, _transform) -> tuple[torch.Tensor, str]:
                attempted.append(index)
                if index == 2:
                    raise RuntimeError("bad sample")
                return torch.zeros(3, 4, 4), "style: fern; category: fern; palette: green"

            with patch.object(dataset, "_transform_conditioned_sample", side_effect=load):
                actual_index, _, _ = dataset._conditioned_sample_with_policy(
                    0,
                    {0, 1},
                    dataset.tile_transform,
                )
            dataset.close()

            self.assertEqual(attempted, [2, 3])
            self.assertEqual(actual_index, 3)

    def test_mosaic_preserves_slot_image_prompt_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fractals.h5"
            metadata = self._write_hdf5(path)
            dataset = FractalDataset(
                root=path,
                image_size=8,
                sample_mode="mosaic_2x2",
                max_prompt_bytes=64,
                random_horizontal_flip=False,
                random_geometric_augment=False,
            )

            with patch.object(dataset, "_mosaic_indices", return_value=[0, 1, 2, 3]):
                sample = dataset[0]
            dataset.close()

            self.assertEqual(tuple(sample["images"].shape), (3, 8, 8))
            quadrant_values = [
                sample["images"][:, 1, 1].mean(),
                sample["images"][:, 1, 5].mean(),
                sample["images"][:, 5, 1].mean(),
                sample["images"][:, 5, 5].mean(),
            ]
            expected_values = [color / 127.5 - 1.0 for color in (0, 64, 128, 255)]
            self.assertTrue(
                torch.allclose(torch.stack(quadrant_values), torch.tensor(expected_values), atol=1.0e-6)
            )

            tokenizer = BytePromptTokenizer(64)
            expected_ids, expected_mask = tokenizer.encode_prompts([metadata_to_prompt(item) for item in metadata])
            self.assertTrue(torch.equal(sample["token_ids"], expected_ids))
            self.assertTrue(torch.equal(sample["token_mask"], expected_mask))
            self.assertEqual(int(sample["task_ids"]), MOSAIC_2X2_TASK_ID)

    def test_mixed_mode_returns_original_full_image_and_balanced_virtual_indices(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fractals.h5"
            metadata = self._write_hdf5(path)
            dataset = FractalDataset(
                root=path,
                image_size=8,
                sample_mode="mixed",
                max_prompt_bytes=64,
                random_horizontal_flip=False,
                random_geometric_augment=False,
            )

            full_sample = dataset[0]
            with patch.object(dataset, "_mosaic_indices", return_value=[0, 1, 2, 3]):
                mosaic_sample = dataset[dataset.base_length]
            dataset.close()

            self.assertEqual(len(dataset), 8)
            self.assertEqual(tuple(full_sample["images"].shape), (3, 8, 8))
            self.assertEqual(int(full_sample["task_ids"]), FULL_IMAGE_TASK_ID)
            self.assertTrue(full_sample["token_mask"][0].any())
            self.assertFalse(full_sample["token_mask"][1:].any())
            expected_ids, expected_mask = BytePromptTokenizer(64).encode_full_prompt(
                metadata_to_prompt(metadata[0])
            )
            self.assertTrue(torch.equal(full_sample["token_ids"], expected_ids))
            self.assertTrue(torch.equal(full_sample["token_mask"], expected_mask))
            self.assertEqual(int(mosaic_sample["task_ids"]), MOSAIC_2X2_TASK_ID)

            sampler = BalancedMixedBatchSampler(4, 4, torch.Generator().manual_seed(7))
            batches = list(sampler)
            self.assertEqual(len(batches), 2)
            for batch in batches:
                self.assertEqual(sum(index < 4 for index in batch), 2)
                self.assertEqual(sum(index >= 4 for index in batch), 2)

    def test_mosaic_requires_matching_embedded_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fractals.h5"
            self._write_hdf5(path, include_metadata=False)

            with self.assertRaisesRegex(KeyError, "metadata_json"):
                FractalDataset(root=path, image_size=8, sample_mode="mosaic_2x2")


if __name__ == "__main__":
    unittest.main()
