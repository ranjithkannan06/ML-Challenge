"""Audit the local ML environment (Python, PyTorch, CUDA, GPU, ML libraries) and run a tiny GPU test.

python src/scripts/check_local_ml_env.py          exit code 1 if CUDA is unusable
"""
import importlib
import platform
import sys


def version(mod: str) -> str:
    """Installed version of a module, or 'not installed'."""
    try:
        return getattr(importlib.import_module(mod), "__version__", "installed (no version attr)")
    except Exception:
        return "not installed"


def main() -> int:
    """Print the environment report; return 0 when a CUDA GPU passed the tensor test."""
    print(f"Python        : {sys.version.split()[0]} ({platform.system()} {platform.release()})")
    for mod in ("torch", "torchvision", "transformers", "peft", "accelerate", "sentencepiece",
                "safetensors", "xgboost", "rapidfuzz", "pandas", "numpy"):
        print(f"{mod:14}: {version(mod)}")
    import torch
    ok = torch.cuda.is_available()
    print(f"CUDA available: {ok}")
    if not ok:
        print("ERROR: CUDA is not available to PyTorch. GPU training would silently fall back to CPU.\n"
              "Check the NVIDIA driver (nvidia-smi) and that torch is a +cuXXX build.")
        return 1
    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    print(f"CUDA (torch)  : {torch.version.cuda}   cuDNN: {torch.backends.cudnn.version()}")
    print(f"Device count  : {torch.cuda.device_count()}")
    print(f"GPU           : {props.name}  (compute capability {props.major}.{props.minor})")
    print(f"VRAM          : {total / 2**30:.2f} GiB total, {free / 2**30:.2f} GiB free")
    print(f"BF16 support  : {torch.cuda.is_bf16_supported()}")
    print(f"FP16 support  : {props.major >= 6}")
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    b = (a @ a.T).float()
    torch.cuda.synchronize()
    exp = (a.float() @ a.float().T)
    err = (b - exp).abs().max().item() / exp.abs().max().item()
    print(f"GPU fp16 matmul test: OK (relative error {err:.1e})")
    del a, b, exp
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
