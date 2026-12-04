# MVP-7 — Hugging Face Diffusers on ROCm

Planned target. Depends on the Python environment and HIP device checks in [MVP-4](MVP-4.md).

## Objective

Check whether a selected Python environment can run a diffusion model on an AMD GPU. The default invocation inspects the environment. An optional functional probe exercises one documented Stable Diffusion text-to-image pipeline with a caller-provided local model.

## Proposed CLI

```sh
rocm-doctor --target diffusers --python /opt/images/.venv/bin/python
rocm-doctor --target diffusers --python /opt/images/.venv/bin/python --deep --model /models/local-diffusers-pipeline --json
```

Use the MVP-4 interpreter selection rules. Require a local pipeline directory for the deep probe. Document the supported pipeline class, model layout, and tested package versions with the release.

## Acceptance criteria

| ID | Feature | Acceptance criteria |
|---|---|---|
| F-036 | Environment | Reuse the PyTorch HIP checks. Report the selected interpreter, Diffusers version, and import results for the supported pipeline class. Distinguish an absent package from a broken dependency. Default checks run without model weights. |
| F-037 | Local pipeline | In deep mode, validate the local model layout and load the supported pipeline offline. Identify missing components and unsupported pipeline classes. Load local safetensors weights and use installed pipeline code without executing model-supplied Python. |
| F-038 | Denoising on HIP | Run a bounded single denoising step with fixed inputs. Confirm that the denoiser executes on the selected AMD GPU and that its output has the expected shape and finite values. Report CPU fallback, insufficient memory, timeouts, and indeterminate device evidence distinctly. |
| F-039 | Reporting | Expose environment, model loading, and denoising as separate findings in terminal and JSON output. Record device, precision, and pipeline class. Limit the functional verdict to the step actually exercised. |

## Verification and definition of done

Include unit fixtures and CLI end-to-end coverage for a working environment, missing dependencies, CPU-only PyTorch, an incomplete local model, CPU fallback, non-finite output, and a timeout. Record a live AMD Linux run with the GPU, ROCm and library versions, local model identity, and device evidence from the denoising step. Full image generation and image LoRA training are possible follow-ups.
