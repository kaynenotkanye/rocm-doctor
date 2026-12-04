# MVP-6.5 — Language-model QLoRA fine-tuning on ROCm

Status: Planned | Depends on MVP-4 and [MVP-6](MVP-6.md). Does not depend on MVP-5 (ComfyUI, deferred).

## Objective

Verify whether a specific Python environment can perform a minimal single-GPU QLoRA step, which is adapter training on a 4-bit quantized base model. This extends the `peft` target from MVP-6. It is a separate milestone because the quantization backend (for example `bitsandbytes`) is the most fragile part on ROCm and needs its own evidence for backend support and GPU execution. Keep the validated backend matrix narrow until more combinations have been exercised.

Proposed CLI:

```sh
rocm-doctor --target peft --python /opt/ml/.venv/bin/python --mode qlora
rocm-doctor --target peft --python /opt/ml/.venv/bin/python --deep --mode qlora --model /models/Qwen2.5-0.5B-Instruct
```

`--mode qlora` adds quantization backend checks to the MVP-6 environment checks. A deep QLoRA run requires an explicit mode and a local model.

## Quantization backend

The planned backend is `bitsandbytes` with 4-bit NF4 quantization. Its ROCm support is newer and less proven than its NVIDIA support, and it has not yet been verified on the target system (AMD Instinct MI300X, gfx942, ROCm 7.2).

**Prerequisite:** Before implementation, confirm on the GPU droplet that the pinned `bitsandbytes` version installs alongside the ROCm PyTorch build, loads the reference model in 4-bit, and completes one LoRA training step on the GPU.

If that check fails, try these fallbacks in order. Each one also needs the same verification on ROCm before it is adopted.

1. **Another `bitsandbytes` build.** Try a different release, or build it from source against the installed ROCm version.
2. **A PyTorch-based 4-bit backend that quantizes at load time**, such as HQQ or torchao. Transformers and PEFT can use these, and they keep the same reference model, so nothing new is downloaded. Strictly, this is 4-bit adapter training rather than QLoRA's NF4 recipe. Document the difference.
3. **Defer the milestone,** as was done for MVP-5, until a 4-bit backend works on ROCm. MVP-6 (LoRA) does not depend on this milestone and is unaffected.

Record which backend was validated, its version, and why any earlier option was rejected.

## Reference model

The reference model for validation is [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). It is a small causal language model under Apache 2.0, and it is not gated, so downloading it needs no token or license acceptance. Its weights are one `model.safetensors` file of about 1 GB.

- The doctor never downloads it. Download it once, outside the billed GPU session, and pre-stage it on persistent storage or in a droplet snapshot. Download time on a GPU droplet is billable.
- Pin the exact revision (commit hash) and record the SHA-256 of `model.safetensors`. Record both in the definition-of-done evidence. The revision seen on 2026-12-04 was `7ae557604adf67be50417f59c2c2f167def9a775`. Re-check it when staging.
- Run the probe offline (for example `HF_HUB_OFFLINE=1`) so a missing file fails at once instead of triggering a download.
- The probe checks that the 4-bit operations run on the GPU. It does not judge output quality, so the instruct variant gives no advantage and no penalty.
- Users may pass any other local causal language model through `--model`, and the doctor will run the same checks on it. Only the reference model is validated. Results with other models are not verified, and the documentation does not claim support for them.

## Acceptance criteria

| ID | Feature | Acceptance criteria |
|---|---|---|
| F-031 | QLoRA smoke test | Validate one documented 4-bit backend and test it against a caller-provided local model. Verify 4-bit base weights, GPU execution of the exercised operations, and an adapter update. Report missing model, unsupported backend, CPU fallback, and indeterminate execution distinctly. |

Also in scope for `--mode qlora`: report the selected quantization backend and its version under the F-029 environment checks, and apply the F-032 bounds and reporting rules (offline, time-limited, no persistent checkpoints, and no functional pass for an incomplete probe).

## Verification and definition of done

Use fixtures and CLI integration tests for unsupported backends, missing models, CPU fallback, non-finite loss, timeouts, and successful reporting. Record one passing QLoRA run on AMD Linux, with package versions, GPU, precision, backend, and the model identity (`Qwen/Qwen2.5-0.5B-Instruct`, pinned revision, and weights checksum).
