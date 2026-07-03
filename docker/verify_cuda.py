import platform
import tempfile

import h5py
import numpy as np

import torch


def main() -> None:
    print(f"python_platform={platform.platform()}")
    print(f"torch_version={torch.__version__}")
    print(f"cuda_available={torch.cuda.is_available()}")
    print(f"torch_cuda={torch.version.cuda}")
    print(f"cudnn_version={torch.backends.cudnn.version()}")

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available inside the container. Check Docker --gpus support.")

    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    print(f"gpu_name={props.name}")
    print(f"gpu_capability={props.major}.{props.minor}")
    print(f"gpu_memory_gb={props.total_memory / 1024 ** 3:.2f}")

    class TinyNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = torch.nn.Sequential(
                torch.nn.Conv2d(3, 16, kernel_size=3, padding=1),
                torch.nn.SiLU(),
                torch.nn.Conv2d(16, 3, kernel_size=3, padding=1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    model = TinyNet().to(device)
    x = torch.randn(2, 3, 64, 64, device=device)
    y_eager = model(x)
    compiled = torch.compile(model, backend="inductor", mode="default")
    y_compiled = compiled(x)
    torch.cuda.synchronize()

    max_diff = (y_eager - y_compiled).abs().max().item()
    print(f"torch_compile_smoke=max_diff:{max_diff:.6g}")

    with tempfile.NamedTemporaryFile(suffix=".h5") as tmp:
        with h5py.File(tmp.name, "w") as hdf5_file:
            hdf5_file.create_dataset("images", data=np.zeros((1, 8, 8, 3), dtype=np.uint8))
        with h5py.File(tmp.name, "r") as hdf5_file:
            hdf5_shape = tuple(hdf5_file["images"].shape)
    print(f"hdf5_smoke=shape:{hdf5_shape}")
    print("verify_cuda=ok")


if __name__ == "__main__":
    main()