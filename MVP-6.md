# MVP-6 — Language-model LoRA fine-tuning on ROCm

Status: In progress (code written on macOS, not yet validated on an AMD GPU) | Depends on MVP-4. Does not depend on MVP-5 (ComfyUI, deferred). QLoRA is split out into [MVP-6.5](MVP-6.5.md).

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

## Implementation status

Written and tested on macOS without a GPU:

- `--target peft` and `--mode lora` in the CLI. `--mode` is accepted only with `--target peft`, and `--deep` with `--target peft` requires `--mode`. `--python` is accepted for `pytorch` and `peft`.
- `src/rocm_doctor/peft.py` reuses the PyTorch environment and HIP device checks (findings keep their `pytorch.*` IDs), then reports `peft.transformers`, `peft.peft`, and `peft.functional`. A deep run sets the verification level to `functional-peft`.
- `src/rocm_doctor/peft_worker.py` runs in the selected interpreter. The `inspect` mode reports each package as installed, absent, or failing to import. The `lora` mode builds a tiny random Llama-style model in memory, adds LoRA adapters, and runs one forward pass, backward pass, and AdamW step on the selected HIP device with synthetic token IDs. It checks tensor placement, a finite loss, finite adapter gradients, that the adapters changed, and that the frozen base weights did not. It sets `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE`, downloads nothing, and writes no files.
- `--model` and `--mode qlora` for this target are added in [MVP-6.5](MVP-6.5.md). The deep LoRA check runs in the same droplet session as MVP-6.5 (see "Droplet session" in MVP-6.5.md).
- `tests/test_peft.py` covers missing and broken packages, reused PyTorch failures, each LoRA failure outcome, timeouts, and the CLI. It uses fake packages and canned worker results.
- `scripts/peft/install.sh` adds Transformers and PEFT to an existing ROCm PyTorch environment. A pip constraint keeps the installed torch, so pip cannot replace the ROCm build, and the script fails if torch changed.

Not yet verified: the LoRA step has not run against the real Transformers and PEFT libraries. PyTorch cannot be installed on the macOS development machine, so it cannot run there. `tests/test_peft.py` has a CPU test that is skipped unless `ROCM_DOCTOR_CPU_PYTHON` points to a Python with CPU torch, transformers and peft. Expect API fixes during the first droplet session.

## Settled decisions

- **Environment layout (2026-12-04):** PEFT builds on top of the PyTorch environment. `scripts/pytorch/install.sh` is a prerequisite. It creates `.venv-pytorch` with the pinned ROCm PyTorch build (`torch==2.14.1+rocm7.2`). `scripts/peft/install.sh` then adds Transformers and PEFT to that same environment and refuses to run without a HIP-enabled torch. PEFT therefore depends on PyTorch, and the PEFT target is validated against the same known PyTorch version as MVP-4.

- **Version pins (2026-12-04):** pins exist to document the exact tested versions, not to restrict users. The install scripts reproduce the tested set. The doctor accepts whatever versions are in the user's environment and reports them.

## Open decisions

Settle these on the AMD GPU droplet, preferably from measurements. The current values are provisional and marked `PROVISIONAL` in the code.

| Decision | Provisional value | Where |
|---|---|---|
| Transformers and PEFT version pins | Unpinned. Set `TRANSFORMERS_VERSION` and `PEFT_VERSION` to pin. | `scripts/peft/install.sh` |
| Precision | `float32` | `DTYPE` in `peft_worker.py` |
| Tiny model configuration | Llama-style, 2 layers, hidden size 64, vocabulary 128 | `MODEL_CONFIG` in `peft_worker.py` |
| LoRA configuration | Rank 8, alpha 16, no dropout, `q_proj` and `v_proj` | `LORA_CONFIG` in `peft_worker.py` |
| Batch, sequence length, optimizer | Batch 2, 16 tokens, AdamW with learning rate 1e-3 | `peft_worker.py` |
| Time limits (F-032) | 60 s for package inspection, 180 s for the LoRA step | `INSPECT_TIMEOUT`, `LORA_TIMEOUT` in `peft.py` |
| GPU selection on multi-GPU hosts | First visible HIP device, as in the PyTorch target | `inspect_pytorch` in `pytorch.py` |

