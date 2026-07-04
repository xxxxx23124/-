import h5py

FILE_PATH = "generated_fractals/fractals.h5" 

def fix_hdf5():
    try:
        with h5py.File(FILE_PATH, "a") as f:
            len_img = f["images"].shape[0]
            len_meta = f["metadata_json"].shape[0]
            len_idx = f["indices"].shape[0]
            len_seed = f["seeds"].shape[0]
            len_func = f["function_ids"].shape[0]
            
            lengths = [len_img, len_meta, len_idx, len_seed, len_func]
            print(f"当前长度: Images: {len_img}, Meta: {len_meta}, Index: {len_idx}, Seed: {len_seed}, Func: {len_func}")
            
            if len(set(lengths)) > 1:
                min_len = min(lengths)
                print(f"检测到断电导致不同步，自动对齐到 {min_len}...")
                f["images"].resize((min_len, *f["images"].shape[1:]))
                f["metadata_json"].resize((min_len,))
                f["indices"].resize((min_len,))
                f["seeds"].resize((min_len,))
                f["function_ids"].resize((min_len,))
                print("修复成功！")
            else:
                print("文件结构完好，没有损坏！")
    except Exception as e:
        print(f"HDF5 文件可能已严重损坏: {e}")

if __name__ == "__main__":
    fix_hdf5()