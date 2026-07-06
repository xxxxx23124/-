import sys

import h5py
import numpy as np
from tqdm import tqdm

FILE_PATH = "generated_fractals/fractals.h5"
BATCH_SIZE = 2000 

def strict_check():
    print(f"开始数据完整性校验。打开文件: {FILE_PATH}")
    try:
        with h5py.File(FILE_PATH, "r") as f:
            images = f["images"]
            total_images = images.shape[0]
            print(f"总计待校验图片数量: {total_images}")
            print("正在逐块读取并解压数据...")

            with tqdm(total=total_images, desc="校验进度", unit="img") as pbar:
                for i in range(0, total_images, BATCH_SIZE):
                    end = min(i + BATCH_SIZE, total_images)
                    try:
                        # 切片操作将强制 HDF5 底层进行 I/O 读取与 Gzip 解压
                        batch_data = images[i:end][...]
                        
                        # 执行基础计算，确保内存载入无误
                        _ = np.max(batch_data)
                        
                    except Exception as e:
                        print(f"\n[错误] 检测到数据损坏，位于索引 {i} 至 {end-1} 之间。")
                        print(f"错误详情: {e}")
                        print("原因分析: 该区间内可能存在不完整的压缩块。")
                        sys.exit(1)
                        
                    pbar.update(end - i)

        print("\n校验通过。")
        print(f"共计 {total_images} 张图片均可正常读取与解压。")
        print("文件数据完整，未检测到损坏块。")

    except Exception as e:
        print(f"读取文件时发生异常: {e}")

if __name__ == "__main__":
    strict_check()