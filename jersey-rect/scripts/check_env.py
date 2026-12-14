"""Print the runtime environment: Python, PyTorch, CUDA/cuDNN and per-GPU memory.

Run from the repo root::

    python scripts/check_env.py
"""

from __future__ import annotations

import platform
import sys

import torch

GIB = 1024**3


def main() -> int:
    print(f"Python:  {sys.version.split()[0]} ({platform.system()} {platform.release()})")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA (PyTorch build): {torch.version.cuda}")
    print(f"cuDNN:   {torch.backends.cudnn.version()}")

    if not torch.cuda.is_available():
        print("CUDA available: False (no GPU found)")
        return 1

    n_gpu = torch.cuda.device_count()
    print(f"CUDA available: True, GPU count: {n_gpu}")
    for i in range(n_gpu):
        props = torch.cuda.get_device_properties(i)
        # mem_get_info asks the driver, so it includes memory used by other processes.
        free, total = torch.cuda.mem_get_info(i)
        print(
            f"  [{i}] {props.name} | compute capability {props.major}.{props.minor} | "
            f"total {total / GIB:.2f} GiB | free {free / GIB:.2f} GiB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
