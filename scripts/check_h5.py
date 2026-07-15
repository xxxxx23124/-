from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

DEFAULT_FILE_PATH = Path("generated_fractals/fractals.h5")
DEFAULT_BATCH_SIZE = 2_000


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate every compressed image block in a fractal HDF5 dataset.")
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_FILE_PATH)
    parser.add_argument("--batch-size", type=positive_int, default=DEFAULT_BATCH_SIZE)
    return parser.parse_args()


def strict_check(path: Path, batch_size: int) -> None:
    print(f"开始数据完整性校验。打开文件: {path}")
    with h5py.File(path, "r") as hdf5_file:
        if "images" not in hdf5_file:
            raise KeyError("HDF5 dataset 'images' not found.")
        images = hdf5_file["images"]
        if images.ndim != 4 or images.shape[-1] != 3:
            raise ValueError(f"Expected images shaped (N, H, W, 3), got {images.shape}.")

        total_images = int(images.shape[0])
        print(f"总计待校验图片数量: {total_images}")
        print("正在逐块读取并解压数据...")

        with tqdm(total=total_images, desc="校验进度", unit="img") as progress:
            for start in range(0, total_images, batch_size):
                end = min(start + batch_size, total_images)
                try:
                    batch_data = images[start:end][...]
                    np.max(batch_data)
                except Exception as exc:
                    raise RuntimeError(f"检测到数据损坏，位于索引 {start} 至 {end - 1} 之间。") from exc
                progress.update(end - start)

    print(f"校验通过。共计 {total_images} 张图片均可正常读取与解压。")


def main() -> int:
    args = parse_args()
    try:
        strict_check(args.path, args.batch_size)
    except Exception as exc:
        print(f"校验失败: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
