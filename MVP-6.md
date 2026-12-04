# MVP-6 — Language-model LoRA fine-tuning on ROCm

Status: Implemented and validated on AMD Linux. Depends on MVP-4. QLoRA is tracked in [MVP-6.5](MVP-6.5.md).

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

## Probe bounds

The package inspection has a 60-second timeout. The deep worker has a separate 180-second timeout, uses one visible HIP device, and caps captured output at 256 KiB per worker. It builds a two-layer model with hidden size 64 and runs a single batch of two 16-token sequences. The worker uses synthetic token IDs and writes no checkpoints.

## Implementation status

- `--target peft` and `--mode lora` in the CLI. `--mode` is accepted only with `--target peft`, and `--deep` with `--target peft` requires `--mode`. `--python` is accepted for `pytorch` and `peft`.
- `src/rocm_doctor/peft.py` reuses the PyTorch environment and HIP device checks (findings keep their `pytorch.*` IDs), then reports `peft.transformers`, `peft.peft`, and `peft.functional`. A deep run sets the verification level to `functional-peft`.
- `src/rocm_doctor/peft_worker.py` runs in the selected interpreter. The `inspect` mode reports each package as installed, absent, or failing to import. The `lora` mode builds a tiny random Llama-style model in memory, adds LoRA adapters, and runs one forward pass, backward pass, and AdamW step on the selected HIP device with synthetic token IDs. It checks tensor placement, a finite loss, finite adapter gradients, that the adapters changed, and that the frozen base weights did not. It sets `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE`, downloads nothing, and writes no files.
- `--model` and `--mode qlora` for this target are part of [MVP-6.5](MVP-6.5.md).
- `tests/test_peft.py` covers missing and broken packages, reused PyTorch failures, each LoRA failure outcome, timeouts, and the CLI. It uses fake packages and canned worker results.
- `scripts/peft/install.sh` adds Transformers and PEFT to an existing ROCm PyTorch environment. A pip constraint keeps the installed torch, so pip cannot replace the ROCm build, and the script fails if torch changed.

## Live validation

On 2026-12-04 UTC, the probe ran as root on Ubuntu 24.04.5 LTS with kernel `6.8.0-151-generic`, ROCm `10.0.0`, and an AMD Instinct MI300X VF (`gfx942`, PCI `0000:83:00.0`). The tested environment used Python 3.12.3, PyTorch `2.14.1+rocm7.2` with HIP `7.2.53211`, Transformers `5.26.0`, and PEFT `0.22.0`.

On Ubuntu 24.04, install `python3.12-venv` before creating the environment. Run these commands from the repository root to reproduce the tested top-level package versions.

```sh
scripts/pytorch/install.sh
TRANSFORMERS_VERSION=5.26.0 PEFT_VERSION=0.22.0 scripts/peft/install.sh
PYTHONPATH=src python3 -m rocm_doctor --target peft --python .venv-pytorch/bin/python --json
PYTHONPATH=src python3 -m rocm_doctor --target peft --python .venv-pytorch/bin/python --deep --mode lora --json
```

| Check | Observed result | Exit |
|---|---|---|
| PyTorch with `--deep` | GPU output and gradients matched their expected values on `cuda:0` | 0 |
| Default PEFT target | Imported Transformers and PEFT and selected the MI300X VF | 0 |
| PEFT with `--deep --mode lora` | FP32 forward pass, backward pass, and AdamW step completed on `cuda:0`. Loss was 4.915885, gradients were finite, eight adapter tensors changed, and all frozen weights stayed unchanged. | 0 |
| PEFT deep probe with `HIP_VISIBLE_DEVICES=-1` | HIP reported zero visible devices and the LoRA step was skipped | 1 |

The deep invocation took about 20 seconds end to end. The LoRA worker took about 15 seconds within that run. All 67 unit and CLI tests passed with the optional real-library CPU LoRA test enabled.

## Settled decisions

- **Environment layout (2026-12-04):** PEFT builds on top of the PyTorch environment. `scripts/pytorch/install.sh` is a prerequisite. It creates `.venv-pytorch` with the pinned ROCm PyTorch build (`torch==2.14.1+rocm7.2`). `scripts/peft/install.sh` then adds Transformers and PEFT to that same environment and refuses to run without a HIP-enabled torch. PEFT therefore depends on PyTorch, and the PEFT target is validated against the same known PyTorch version as MVP-4.

- **Version pins (2026-12-04):** pins exist to document the exact tested versions, not to restrict users. The install scripts reproduce the tested set. The doctor accepts whatever versions are in the user's environment and reports them.

## Open decisions

These defaults remain provisional pending maintainer review of the live results. The code marks the provisional probe parameters `PROVISIONAL`.

| Decision | Provisional value | Where |
|---|---|---|
| Transformers and PEFT version pins | Unpinned. Set `TRANSFORMERS_VERSION` and `PEFT_VERSION` to pin. | `scripts/peft/install.sh` |
| Precision | `float32` | `DTYPE` in `peft_worker.py` |
| Tiny model configuration | Llama-style, 2 layers, hidden size 64, vocabulary 128 | `MODEL_CONFIG` in `peft_worker.py` |
| LoRA configuration | Rank 8, alpha 16, no dropout, `q_proj` and `v_proj` | `LORA_CONFIG` in `peft_worker.py` |
| Batch, sequence length, optimizer | Batch 2, 16 tokens, AdamW with learning rate 1e-3 | `peft_worker.py` |
| Time limits (F-032) | 60 s for package inspection, 180 s for the LoRA step | `INSPECT_TIMEOUT`, `TIMEOUTS["lora"]` in `peft.py` |
| GPU selection on multi-GPU hosts | First visible HIP device, as in the PyTorch target | `inspect_pytorch` in `pytorch.py` |

