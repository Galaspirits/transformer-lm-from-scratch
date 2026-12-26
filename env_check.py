"""Day 1: 检查 Python / PyTorch / CUDA 是否可用。

运行：
    .venv\\Scripts\\python.exe env_check.py
"""

import platform
import sys

import torch


def main() -> None:
    print("Python:", sys.version.split()[0])
    print("Platform:", platform.platform())
    print("PyTorch:", torch.__version__)
    print("PyTorch CUDA build:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())

    if not torch.cuda.is_available():
        print("\n[!] CUDA 不可用。先确认安装的是 CUDA 版 torch，并更新 NVIDIA 驱动。")
        print("    CPU 也能做 Day 1 的 tokenizer 练习，但训练会很慢。")
        return

    name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    print("GPU:", name)
    print(f"VRAM: {vram_gb:.1f} GB")
    print("Compute capability:", f"{props.major}.{props.minor}")
    print("cuDNN:", torch.backends.cudnn.version())

    # 最小 GPU 冒烟测试：两个矩阵相乘，再检查结果
    torch.manual_seed(0)
    a = torch.randn(1024, 1024, device="cuda")
    b = torch.randn(1024, 1024, device="cuda")
    c = a @ b
    torch.cuda.synchronize()
    assert c.shape == (1024, 1024)
    print("matmul OK:", tuple(c.shape), "sum:", float(c.sum().item()))

    print("\n[OK] 环境可用。接下来运行 data\\download_tinyshakespeare.py 和 tokenizer.py。")


if __name__ == "__main__":
    main()
