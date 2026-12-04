# MVP-4 — PyTorch on ROCm

Status: Implemented in 0.4.0 | Depends on MVP-2

## Objective

Diagnose PyTorch in the Python environment that runs the GPU workload. Provide reusable checks for ComfyUI and fine-tuning. Default checks cover the installation and visible devices. An opt-in probe verifies GPU tensor computation and gradient calculation.

CLI:

```sh
rocm-doctor --target pytorch --python /opt/ml/.venv/bin/python
rocm-doctor --target pytorch --python /opt/ml/.venv/bin/python --deep --json
```

Without `--python`, inspect the CLI's interpreter. An invalid explicit interpreter path fails without falling back. Pass subprocess arguments directly and preserve the virtual environment when invoking its interpreter.

## Acceptance criteria

| ID | Feature | Acceptance criteria |
|---|---|---|
| F-022 | Python environment | Report the selected interpreter, environment prefix, and PyTorch version if available. Distinguish an absent package from an import failure. |
| F-023 | ROCm build and visibility | Identify the HIP build and enumerate devices through PyTorch. Distinguish CPU-only and CUDA builds, an unavailable HIP runtime, and zero visible devices. Report device selection and scope. |
| F-024 | Functional probe | With `--deep`, run a bounded forward and backward pass with known results on one reported AMD GPU. Check output and gradients against expected values within documented tolerances. Detect CPU fallback, synchronization failure, and timeouts. |
| F-025 | Shared reporting | Reuse the Python and PyTorch probes in downstream targets. Preserve core finding IDs and exit semantics. Report configuration and functional coverage explicitly. |

## Verification and definition of done

Cover explicit interpreter selection, a wrong environment, absent PyTorch, import failure, CPU-only and CUDA builds, working HIP, no visible devices, incorrect gradients, and a timed-out worker. Include CLI integration coverage for target listing, default checks, `--deep`, and JSON output. Record a default and deep pass on an AMD Linux host with the Python, PyTorch, ROCm, and GPU versions. Probes run offline without downloading packages or models. The verdict applies to the selected environment and exercised operations.

## Functional check

The first visible PyTorch HIP device is selected by its PyTorch index. The probe creates an FP32 tensor `x = [1, 2, -3]` and computes `sum(x² + 2x)`. It expects a result of `14` and gradients `[4, 6, -4]`. Input, output and gradient tensors must reside on the selected device and the GPU must synchronize before the results are read. Each value is checked using `math.isclose` with relative tolerance `1e-5` and absolute tolerance `1e-6`.

The environment probe has a 20-second timeout and the separate functional probe has a 60-second timeout. Each worker has a 256 KiB output cap. JSON reports the interpreter prefix, build metadata, device inventory, selected device and any completed functional result under `pytorch`.

## Live validation

Run [`scripts/pytorch/install.sh`](scripts/pytorch/install.sh) from the repo root to install the exact build used below. It pins `torch==2.14.1+rocm7.2` from the [PyTorch ROCm 7.2 wheel index](https://download.pytorch.org/whl/rocm7.2/torch/) and prints the virtual environment's interpreter and PyTorch HIP version. Use `.venv-pytorch/bin/python` with `rocm-doctor --target pytorch --python` to reproduce the checks.

On 2026-12-04 as root on Ubuntu 24.04.5 LTS with kernel `6.8.0-151-generic`, host ROCm `10.0.0` and an AMD Instinct MI300X VF (`gfx942`, PCI `0000:83:00.0`), Python `3.12.3` in an isolated environment loaded PyTorch `2.14.1+rocm7.2`, which reported HIP `7.2.53211`.

| Check | Observed result | Exit |
|---|---|---|
| Default PyTorch target | Imported the ROCm build and enumerated the MI300X VF as `cuda:0` | 0 |
| PyTorch target with `--deep --json` | Input, output and gradient on `cuda:0`, synchronized output `14.0`, gradients `[4.0, 6.0, -4.0]` | 0 |
| System Python without PyTorch | Reported absent `torch` while core HIP enumeration passed | 1 |
| PyTorch with GPU hidden through `HIP_VISIBLE_DEVICES=-1` | Reported zero visible HIP devices and skipped the forward and backward pass | 1 |
