# MVP-6.5 — Language-model QLoRA fine-tuning on ROCm

Status: In progress (code written on macOS, not yet validated on an AMD GPU) | Depends on MVP-4 and [MVP-6](MVP-6.md). Does not depend on MVP-5 (ComfyUI, deferred).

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

## Implementation status

Written and tested on macOS without a GPU:

- **CLI:** `--mode qlora` for `--target peft`. Without `--deep`, it adds the `bitsandbytes` package check to the PEFT environment checks. `--deep --mode qlora` requires `--model DIR`. `--model` is rejected for the `peft` target in every other case.
- **Model check (`peft.model`):** before loading, ROCm Doctor checks that the directory exists, has a valid `config.json`, and has `.safetensors` weights. Pickle-based `.bin` weights are not accepted, because loading them can run code. The report records the path, model type, and weight file sizes.
- **Training probe (`qlora` mode of `peft_worker.py`):** loads the model with `bitsandbytes` 4-bit NF4 on the selected HIP device, offline, with `local_files_only`, `use_safetensors`, and no remote code. It confirms that the model contains 4-bit layers and that they are on the GPU, adds LoRA adapters, and runs the same forward, backward, and optimizer step checks as MVP-6. It reports these failures as separate outcomes: 4-bit loading failed (likely an unsupported backend), no 4-bit layers (not quantized), CPU fallback, failed training checks, and indeterminate (4-bit layers could not be identified). An indeterminate result is an ERROR, not a pass.
- **Tests:** `tests/test_peft.py` covers the backend check, model directory failures, each QLoRA outcome, timeouts, and argument rules, using fake packages.
- **Scripts:**
  - `scripts/qlora/install.sh` adds `bitsandbytes` to `.venv-pytorch`, after `scripts/peft/install.sh`, and keeps the ROCm torch in place.
  - `scripts/models/fetch-qwen.sh` stages the reference model at the pinned revision and verifies SHA-256 checksums. It fetches `config.json`, `generation_config.json`, `LICENSE`, and `model.safetensors` (about 1 GB) and skips files that already match.
  - `scripts/qlora/feasibility.sh` checks `bitsandbytes` on the GPU independently of ROCm Doctor, in increasing steps: versions, 4-bit quantize and dequantize, a 4-bit linear layer, 4-bit model loading, a forward pass, and one LoRA training step. It stops at the first failure. This is the prerequisite check from "Quantization backend".
  - `scripts/droplet/mvp6-session.sh` runs the whole MVP-6 and MVP-6.5 droplet session (see below).

Not yet verified: nothing in this milestone has run against real `bitsandbytes`, Transformers, or PEFT, or on a GPU. The bitsandbytes calls in the probe and the feasibility script come from its documented API and are unverified on ROCm.

## Droplet session

`scripts/droplet/mvp6-session.sh` covers MVP-6 and MVP-6.5 in one session, so the droplet can be provisioned and destroyed once. It runs these steps, saves each step's output in `session-logs/`, and keeps going after a failure:

1. System information (OS, kernel, ROCm, GPU, repository commit). It deliberately omits the hostname.
2. `scripts/pytorch/install.sh`, `scripts/peft/install.sh`, and `scripts/qlora/install.sh` into `.venv-pytorch`.
3. `scripts/models/fetch-qwen.sh` (default destination `~/models/Qwen2.5-0.5B-Instruct`).
4. ROCm Doctor core checks, the PEFT environment check with `--mode qlora`, and the deep LoRA check.
5. `scripts/qlora/feasibility.sh`.
6. The deep QLoRA check, then `pip freeze` of the environment.

It ends with a per-step summary and a `.tar.gz` of the logs to copy back.

## Open decisions

Settle these on the droplet. The current values are provisional and marked `PROVISIONAL` in the code.

| Decision | Provisional value | Where |
|---|---|---|
| `bitsandbytes` build and version pin | Latest from PyPI. Set `BITSANDBYTES_SPEC` to try another build. | `scripts/qlora/install.sh` |
| 4-bit settings | NF4, no double quantization, `bfloat16` compute | `QLORA_*` in `peft_worker.py` |
| QLoRA time limit | 300 s | `TIMEOUTS` in `peft.py` |
| Model staging location | `~/models/Qwen2.5-0.5B-Instruct` | `scripts/models/fetch-qwen.sh` |
| LoRA configuration, batch, sequence length | Shared with MVP-6 | `peft_worker.py` |

