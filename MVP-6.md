# MVP-6 — Language-model LoRA fine-tuning on ROCm

Status: Planned | Depends on MVP-4. Does not depend on MVP-5 (ComfyUI, deferred). QLoRA is split out into [MVP-6.5](MVP-6.5.md).

## Objective

Verify whether a specific Python environment can perform a minimal single-GPU language-model LoRA fine-tuning step using Hugging Face Transformers and PEFT. QLoRA is a separate milestone, [MVP-6.5](MVP-6.5.md), because it needs its own evidence for the quantization backend and GPU execution.

Proposed CLI:

```sh
rocm-doctor --target peft --python /opt/ml/.venv/bin/python
rocm-doctor --target peft --python /opt/ml/.venv/bin/python --deep --mode lora
```

The default invocation checks the LoRA environment. Require an explicit `--mode` for `--deep`. In this milestone the only accepted mode is `lora`. `--mode qlora` is added in MVP-6.5.

## Acceptance criteria

| ID | Feature | Acceptance criteria |
|---|---|---|
| F-029 | Training environment | Reuse the PyTorch HIP checks. Report Transformers and PEFT. Distinguish missing packages, import failures, and unavailable GPU support. |
| F-030 | LoRA smoke test | With explicit opt-in, use a tiny locally initialized model and synthetic inputs to perform one forward pass, backward pass, and optimizer step on one AMD GPU. Verify finite loss and gradients, an adapter weight update, and unchanged frozen base weights. |
| F-032 | Bounded execution and reporting | Apply documented time and resource limits. Run offline without remote model code, downloads, or persistent checkpoints. Record GPU, precision, mode, and exercised operations. An incomplete requested probe must not earn a functional pass. |

## Verification and definition of done

Use fixtures and CLI integration tests for configuration failures, CPU fallback, non-finite loss, timeouts, and successful reporting. Record one passing LoRA run on AMD Linux, with package versions, GPU, and precision.

QLoRA (F-031) is in MVP-6.5. Full training jobs, dataset handling, distributed training, quality evaluation, and trainer-specific integrations such as TRL are follow-ups.
