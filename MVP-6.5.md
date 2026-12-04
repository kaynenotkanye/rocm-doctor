# MVP-6.5 — Language-model QLoRA fine-tuning on ROCm

Status: Planned | Depends on MVP-4 and [MVP-6](MVP-6.md). Does not depend on MVP-5 (ComfyUI, deferred).

## Objective

Verify whether a specific Python environment can perform a minimal single-GPU QLoRA step, which is adapter training on a 4-bit quantized base model. This extends the `peft` target from MVP-6. It is a separate milestone because the quantization backend (for example `bitsandbytes`) is the most fragile part on ROCm and needs its own evidence for backend support and GPU execution. Keep the validated backend matrix narrow until more combinations have been exercised.

Proposed CLI:

```sh
rocm-doctor --target peft --python /opt/ml/.venv/bin/python --mode qlora
rocm-doctor --target peft --python /opt/ml/.venv/bin/python --deep --mode qlora --model /models/local-test-model
```

`--mode qlora` adds quantization backend checks to the MVP-6 environment checks. A deep QLoRA run requires an explicit mode and a local model.

## Acceptance criteria

| ID | Feature | Acceptance criteria |
|---|---|---|
| F-031 | QLoRA smoke test | Validate one documented 4-bit backend and test it against a caller-provided local model. Verify 4-bit base weights, GPU execution of the exercised operations, and an adapter update. Report missing model, unsupported backend, CPU fallback, and indeterminate execution distinctly. |

Also in scope for `--mode qlora`: report the selected quantization backend and its version under the F-029 environment checks, and apply the F-032 bounds and reporting rules (offline, time-limited, no persistent checkpoints, and no functional pass for an incomplete probe).

## Verification and definition of done

Use fixtures and CLI integration tests for unsupported backends, missing models, CPU fallback, non-finite loss, timeouts, and successful reporting. Record one passing QLoRA run on AMD Linux, with package versions, GPU, precision, backend, and local test model identity.
