# MVP-4 — PyTorch on ROCm

Status: Planned | Depends on MVP-2

## Objective

Diagnose PyTorch in the Python environment that runs the GPU workload. Provide reusable checks for ComfyUI and fine-tuning. Default checks cover the installation and visible devices. An opt-in probe verifies GPU tensor computation and gradient calculation.

Proposed CLI:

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
