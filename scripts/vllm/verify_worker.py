"""Inspect an installed vLLM environment without loading a model."""
import sys


def main():
    import torch
    import triton
    import vllm
    from vllm.platforms import current_platform

    print(f"Python {sys.version.split()[0]} at {sys.executable}")
    print(f"vLLM {vllm.__version__} | PyTorch {torch.__version__} | Triton {triton.__version__}")
    print(f"PyTorch HIP: {torch.version.hip} | vLLM platform: {type(current_platform).__name__}")
    if not torch.version.hip or not current_platform.is_rocm():
        sys.exit("Expected both a HIP build of PyTorch and the vLLM ROCm platform.")
    if not torch.cuda.is_available() or not torch.cuda.device_count():
        sys.exit("No HIP GPU visible to this interpreter.")
    for index in range(torch.cuda.device_count()):
        print(f"GPU {index}: {torch.cuda.get_device_name(index)}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(f"vLLM environment check failed: {type(exc).__name__}: {exc}")
