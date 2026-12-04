# MVP-6 — Language-model adapter fine-tuning on ROCm

Status: Planned | Depends on MVP-4. Can follow MVP-5 in release order without depending on ComfyUI.

## Objective

Verify whether a specific Python environment can perform a minimal single-GPU language-model fine-tuning step. Start with LoRA using Hugging Face Transformers and PEFT. Add QLoRA after the LoRA probe passes on AMD hardware. QLoRA exercises adapter training on a 4-bit base model, so it needs its own evidence for the quantization backend and GPU execution.

Proposed CLI:

```sh
rocm-doctor --target peft --python /opt/ml/.venv/bin/python
rocm-doctor --target peft --python /opt/ml/.venv/bin/python --deep --mode lora
rocm-doctor --target peft --python /opt/ml/.venv/bin/python --deep --mode qlora --model /models/local-test-model
```

The default invocation checks the LoRA environment. Select `--mode qlora` to add quantization backend checks. Require an explicit mode for `--deep` and a local model for a deep QLoRA run.

## Acceptance criteria

| ID | Feature | Acceptance criteria |
|---|---|---|
| F-029 | Training environment | Reuse the PyTorch HIP checks. Report Transformers, PEFT, and the selected quantization backend for QLoRA. Distinguish missing packages, import failures, and unavailable GPU support. |
| F-030 | LoRA smoke test | With explicit opt-in, use a tiny locally initialized model and synthetic inputs to perform one forward pass, backward pass, and optimizer step on one AMD GPU. Verify finite loss and gradients, an adapter weight update, and unchanged frozen base weights. |
| F-031 | QLoRA smoke test | Validate one documented 4-bit backend and test it against a caller-provided local model. Verify 4-bit base weights, GPU execution of the exercised operations, and an adapter update. Report missing model, unsupported backend, CPU fallback, and indeterminate execution distinctly. |
| F-032 | Bounded execution and reporting | Apply documented time and resource limits. Run offline without remote model code, downloads, or persistent checkpoints. Record GPU, precision, mode, and exercised operations. An incomplete requested probe must not earn a functional pass. |

## Verification and definition of done

Use fixtures and CLI integration tests for configuration failures, unsupported backends, missing models, CPU fallback, non-finite loss, timeouts, and successful reporting. Record one passing LoRA run and one passing QLoRA run on AMD Linux, with package versions, GPU, precision, backend, and local test model identity where applicable. Keep the validated backend matrix narrow until more combinations have been exercised.

Full training jobs, dataset handling, distributed training, quality evaluation, and trainer-specific integrations such as TRL are follow-ups.
