# MVP-5 — ComfyUI on ROCm

Status: Deferred | Depends on MVP-4. No other milestone depends on MVP-5, so deferring it blocks nothing. The number and feature IDs F-026 to F-028 are unchanged.

## Objective

Trace image-generation readiness from the ComfyUI installation through its Python environment to the ROCm GPU. Reuse the PyTorch checks to show whether a failure belongs to ROCm, the Python environment, or ComfyUI.

Proposed CLI:

```sh
rocm-doctor --target comfyui --target-path /opt/ComfyUI --python /opt/ComfyUI/.venv/bin/python
```

For this target, `--target-path` identifies the ComfyUI installation directory. Require an explicit installation and interpreter in the first release so the result is tied to a known setup.

## Acceptance criteria

| ID | Feature | Acceptance criteria |
|---|---|---|
| F-026 | Installation and environment | Validate the supplied installation and interpreter paths. Report the ComfyUI version or revision when available, and inspect the environment used to launch it. |
| F-027 | ROCm and dependencies | Run core checks and reuse the PyTorch HIP checks with the selected interpreter. Report missing or incompatible base dependencies where the installation provides usable dependency metadata. Label unresolved dependency coverage. |
| F-028 | Scope and reporting | Separate installation, dependency, and GPU visibility findings. Preserve JSON and exit behavior. Keep default probes offline and bounded, with no server startup, model loading, or custom-node execution. |

## Verification and definition of done

Cover invalid installation paths, missing dependencies, a CPU-only PyTorch environment, and a healthy HIP environment. Include CLI integration coverage for path selection and JSON. Record a live pass against a real ComfyUI installation on AMD Linux, including its revision and interpreter. The verdict covers environment and GPU visibility. An opt-in image-generation workflow remains a follow-up.
