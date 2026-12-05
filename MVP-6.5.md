# MVP-6.5 — Language-model QLoRA fine-tuning on ROCm

Status: Implemented and validated on AMD Linux. Depends on MVP-4 and [MVP-6](MVP-6.md).

## Objective

Verify whether a specific Python environment can perform a minimal single-GPU QLoRA step, which is adapter training on a 4-bit quantized base model. This extends the `peft` target from MVP-6. It is a separate milestone because the quantization backend (for example `bitsandbytes`) is the most fragile part on ROCm and needs its own evidence for backend support and GPU execution. Keep the validated backend matrix narrow until more combinations have been exercised.

CLI usage:

```sh
rocm-doctor --target peft --python /opt/ml/.venv/bin/python --mode qlora
rocm-doctor --target peft --python /opt/ml/.venv/bin/python --deep --mode qlora --model /models/Qwen2.5-0.5B-Instruct
```

`--mode qlora` adds quantization backend checks to the MVP-6 environment checks. A deep QLoRA run requires an explicit mode and a local model.

## Quantization backend

The validated backend is the Linux x86-64 PyPI wheel for `bitsandbytes` 0.50.2 with 4-bit NF4 (NormalFloat4) storage. It passed the standalone GPU feasibility check and the training probe. See [Live validation](#live-validation) for the tested environment.

For another environment, run `scripts/qlora/feasibility.sh` to confirm that the backend loads the reference model in 4-bit and completes one LoRA training step on the GPU.

If that check fails, try these fallbacks in order. Each one also needs the same verification on ROCm before it is adopted.

1. **Another `bitsandbytes` build.** Try a different release, or build it from source against the installed ROCm version.
2. **A PyTorch-based 4-bit backend that quantizes at load time**, such as HQQ or torchao. Transformers and PEFT can use these, and they keep the same reference model, so nothing new is downloaded. Strictly, this is 4-bit adapter training rather than QLoRA's NF4 recipe. Document the difference.
3. **Defer the milestone,** as was done for MVP-5, until a 4-bit backend works on ROCm. MVP-6 (LoRA) does not depend on this milestone and is unaffected.

Record which backend was validated, its version, and why any earlier option was rejected.

## Reference model

The reference model for validation is [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). It is a small causal language model under Apache 2.0, and it is not gated, so downloading it needs no token or license acceptance. Its weights are one `model.safetensors` file of about 1 GB.

- The doctor never downloads it. Stage it with `scripts/models/fetch-qwen.sh`, which downloads the pinned revision (about 1 GB) and verifies its checksums. Files that already match are not downloaded again, so keeping the staged copy on persistent storage or in a droplet snapshot avoids repeating the download.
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

- **CLI:** `--mode qlora` for `--target peft`. Without `--deep`, it adds the `bitsandbytes` package check to the PEFT environment checks. `--deep --mode qlora` requires `--model DIR`. `--model` is rejected for the `peft` target in every other case.
- **Model check (`peft.model`):** before loading, ROCm Doctor checks that the directory exists, has a valid `config.json`, and has `.safetensors` weights. Pickle-based `.bin` weights are not accepted, because loading them can run code. The report records the path, model type, and weight file sizes.
- The **training probe** in `peft_worker.py` loads local safetensors through `bitsandbytes` on one HIP device with Hub access, Hub kernels, and remote model code disabled. It verifies that the 4-bit layers hold packed NF4 weights on the selected GPU. During the training forward pass it records which 4-bit layers ran and checks the devices of their inputs and outputs. It reuses the MVP-6 forward, backward, and optimizer checks. Missing or unpacked 4-bit layers, off-device tensors, and failed training checks produce distinct failures. The probe reports an error if it cannot identify any exercised 4-bit layer.
- **Tests:** `tests/test_peft.py` covers the backend check, model directory failures, each QLoRA outcome, timeouts, and argument rules, using fake packages.
- **Scripts:**
  - `scripts/qlora/install.sh` adds `bitsandbytes` to `.venv-pytorch`, after `scripts/peft/install.sh`, and keeps the ROCm torch in place.
  - `scripts/models/fetch-qwen.sh` stages the reference model at the pinned revision and verifies SHA-256 checksums. It fetches `config.json`, `generation_config.json`, `LICENSE`, and `model.safetensors` (about 1 GB) and skips files that already match.
  - `scripts/qlora/feasibility.sh` checks `bitsandbytes` on the GPU independently of ROCm Doctor, in increasing steps: versions, 4-bit quantize and dequantize, a 4-bit linear layer, 4-bit model loading, a forward pass, and one LoRA training step. It stops at the first failure. This is the prerequisite check from "Quantization backend".
  - `scripts/droplet/mvp6-session.sh` runs the whole MVP-6 and MVP-6.5 droplet session (see below).

## Probe bounds

Package inspection is limited to 60 seconds and the deep worker to 300 seconds. Each worker can return up to 256 KiB of captured output. The deep worker runs one batch of two synthetic 16-token sequences on the first visible HIP device and writes no checkpoints. Memory use depends on the supplied model.

## Live validation

On 2026-12-04 UTC, the probe ran on Ubuntu 24.04.5 LTS with kernel `6.8.0-151-generic`, system ROCm `10.0.0`, and an AMD Instinct MI300X VF (`gfx942`). It reused the MVP-6 environment with Python 3.12.3, PyTorch `2.14.1+rocm7.2` (HIP `7.2.53211`), Transformers `5.26.0`, PEFT `0.22.0`, and Accelerate `1.16.0`. The only package added for the GPU run was `bitsandbytes` `0.50.2`.

The verified model was [`Qwen/Qwen2.5-0.5B-Instruct` at revision `7ae557604adf67be50417f59c2c2f167def9a775`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775). The staging script verified SHA-256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe` for the 988,097,824-byte `model.safetensors`.

| Check | Observed result | Exit |
|---|---|---|
| QLoRA environment | Imported Transformers, PEFT, and bitsandbytes and selected the MI300X VF | 0 |
| Standalone feasibility | NF4 quantization and dequantization, a 4-bit linear layer, model load, forward pass, and training step passed | 0 |
| Deep QLoRA probe | All 168 NF4 layers ran on `cuda:0` with `bfloat16` compute and double quantization disabled. Loss was 15.315644, gradients were finite, 96 adapter tensors changed, and the frozen weights stayed unchanged. | 0 |
| Missing model directory | Reported `peft.model` failure and skipped training | 1 |
| No visible HIP devices | With `HIP_VISIBLE_DEVICES=-1`, reported zero visible devices and skipped training | 1 |
| Deep LoRA regression | The MVP-6 LoRA probe still passed in the shared environment | 0 |

The deep QLoRA invocation took about 22 seconds end to end, with about 15 seconds in the training worker. The feasibility check and deep QLoRA probe passed with fresh Hugging Face caches. The first feasibility attempt reached model loading, where Transformers tried to resolve the optional `aiter-rope` Hub kernel. Setting `USE_HUB_KERNELS=0` let the local load complete offline with the same backend. All 68 unit and CLI tests passed with the real-library CPU LoRA test enabled.

These commands reproduce the run from the [MVP-6 environment](MVP-6.md#live-validation). Stage the model once with `scripts/models/fetch-qwen.sh` or reuse a staged copy.

```sh
BITSANDBYTES_SPEC=bitsandbytes==0.50.2 scripts/qlora/install.sh
scripts/qlora/feasibility.sh /models/Qwen2.5-0.5B-Instruct
PYTHONPATH=src python3 -m rocm_doctor --target peft --python .venv-pytorch/bin/python \
  --deep --mode qlora --model /models/Qwen2.5-0.5B-Instruct --json
```

The version above records the tested environment. The doctor reports the versions it finds in the workload interpreter.

## Droplet session

`scripts/droplet/mvp6-session.sh` covers MVP-6 and MVP-6.5 in one session, so the droplet can be provisioned and destroyed once. It runs these steps, saves each step's output in `session-logs/`, and keeps going after a failure:

1. System information (OS, kernel, ROCm, GPU, repository commit). It deliberately omits the hostname.
2. `scripts/pytorch/install.sh`, `scripts/peft/install.sh`, and `scripts/qlora/install.sh` into `.venv-pytorch`.
3. `scripts/models/fetch-qwen.sh` (default destination `/models/Qwen2.5-0.5B-Instruct`).
4. ROCm Doctor core checks, the PEFT environment check with `--mode qlora`, and the deep LoRA check.
5. `scripts/qlora/feasibility.sh`.
6. The deep QLoRA check, then `pip freeze` of the environment.

It ends with a per-step summary and a `.tar.gz` of the logs to copy back.

## Open decisions

The current defaults remain provisional pending maintainer review of the live results. The model staging location is settled: on 2026-12-05 the maintainer decided that models on the droplet live under `/models/`, so the reference model goes to `/models/Qwen2.5-0.5B-Instruct`.

| Decision | Provisional value | Where |
|---|---|---|
| `bitsandbytes` build and version pin | Latest from PyPI. Set `BITSANDBYTES_SPEC` to try another build. | `scripts/qlora/install.sh` |
| 4-bit settings | NF4, no double quantization, `bfloat16` compute | `QLORA_*` in `peft_worker.py` |
| QLoRA time limit | 300 s | `TIMEOUTS` in `peft.py` |
| LoRA configuration, batch, sequence length | Shared with MVP-6 | `peft_worker.py` |

