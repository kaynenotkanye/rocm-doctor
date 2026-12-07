# MVP-9 — vLLM on ROCm

Status: Implemented and validated on MI300X | First released in 0.5.0 | Depends on MVP-4, whose PyTorch environment and HIP device checks it reuses.

## Objective

Answer whether a specific Python environment can run vLLM on the AMD GPU. vLLM is a high-throughput language-model serving engine built on PyTorch, Triton, and specialized attention kernels. A passing PyTorch or llama.cpp check says little about whether vLLM works, so this target covers a stack that no other target covers. It is also the main serving engine used on MI300X-class GPUs.

The default invocation inspects the environment. An opt-in probe loads a local model with vLLM's offline engine, generates a few tokens on the GPU, and reports which ROCm platform and attention backend vLLM used.

## CLI

```sh
rocm-doctor --target vllm --python /opt/serve/.venv/bin/python
rocm-doctor --target vllm --python /opt/serve/.venv/bin/python --deep --model /models/Qwen2.5-0.5B-Instruct --json
```

Use the MVP-4 interpreter selection rules. `--model` is a local Hugging Face model directory, as for QLoRA. The probe runs vLLM's in-process offline engine and does not start the OpenAI-compatible server, in the same way that MVP-3 avoids starting `llama-server`.

## Acceptance criteria

| ID | Feature | Acceptance criteria |
|---|---|---|
| F-044 | Environment | Reuse the PyTorch HIP checks. Report the vLLM version and whether it imports. Report whether vLLM detects a ROCm platform rather than CUDA or CPU. Report Triton's presence and version. Distinguish an absent package, an import failure, and a non-ROCm build. |
| F-045 | Local model | In deep mode, validate the local model directory before loading. It must contain `config.json`, safetensors weights, and tokenizer files. Reject pickle-based weights and remote model code, as in MVP-6.5. |
| F-046 | Generation on the GPU | Load the model with vLLM's offline engine on one AMD GPU with a bounded share of GPU memory and a small context length. Generate a few tokens from a fixed prompt with deterministic sampling. Confirm that tokens were generated, that the engine ran on the ROCm platform and the selected GPU, and report the attention backend vLLM selected. Report out-of-memory, kernel or compilation failures, CPU or non-ROCm platforms, and timeouts distinctly. |
| F-047 | Bounds and reporting | Run offline with no downloads and no persistent output. Apply time and output limits. Release GPU memory when the probe ends. Report environment, model, engine start-up, and generation as separate findings, and keep the shared exit codes. An incomplete probe must not earn a functional pass. |

## Reference model

The reference model is `Qwen/Qwen2.5-0.5B-Instruct` at revision `7ae557604adf67be50417f59c2c2f167def9a775`, the same model and revision as [MVP-6.5](MVP-6.5.md). That reuses a staged model and keeps the validation records consistent.

- For offline text inference, run `scripts/models/fetch-qwen.sh --with-tokenizer DIRECTORY`. It adds four tokenizer files (about 11 MB) at the pinned revision and reuses verified weights. The default QLoRA download still skips these files. The current probe uses the staged tokenizer.
- The doctor never downloads the model.
- Users may pass any other local model through `--model`. Only the reference model is validated.

## Standalone install and verification

On Ubuntu 24.04 x86_64 with Python 3.12 and `python3.12-venv`, `python3.12-dev`, and a C compiler, run these commands from the repository root:

```sh
ROCM_SDK_TARGET_FAMILY=gfx942 scripts/vllm/install.sh
scripts/vllm/verify.sh
.venv-vllm/bin/vllm --help
```

The installer creates a dedicated environment, installs uv there, and resolves the exact ROCm wheel using the versioned upstream index. Pass a new directory to both scripts to select another location. Repeating the install in its own directory reuses the environment. The offline verifier reports the actual vLLM, PyTorch, HIP and Triton versions, checks vLLM's ROCm platform, and lists visible GPUs. It requires no model. These helpers can be used independently of the doctor target.

**PROVISIONAL:** The wheel method, vLLM 0.34.0+rocm100 and the separate environment were tested on the reference droplet. The environment verifier accepts other installed releases. [Upstream ROCm installation](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/) · [Versioned wheel index](https://wheels.vllm.ai/rocm/0.34.0/rocm100/vllm/)

## Mac preparation and handoff

From the repository root, run the resolver with `uv` on PATH and pip available to `python3`. It checks CPython 3.12, x86-64 and Ubuntu 24.04's glibc 2.39 using the installer's ROCm index priority. A successful run prints the pinned dependency list. The Mac can run Python 3.14.

```sh
scripts/vllm/prepare.sh
```

**2026-12-06 Mac result.** The real resolver selected 254 packages in 3 min 31 s with Python 3.14.5 and uv 0.13.13 targeting Linux CPython 3.12. It selected vLLM `0.34.0+rocm100`, PyTorch `2.13.0+rocm10.0.0`, Triton `3.8.0+git669b31ac`, and ROCm `10.0.0`. The later GPU run is recorded below.

The initial wheels-only attempt failed because AMD distributes the small `rocm` Python metapackage as a source archive. Preparation verifies the archive's pinned SHA-256 via pip and builds its wheel with `ROCM_SDK_TARGET_FAMILY=gfx942`. Inspection of the built metadata confirmed that its generic device extra selects the MI300X package. The rest of the stack still requires wheels and uses the original index priority. [ROCm package listing](https://wheels.vllm.ai/rocm/0.34.0/rocm100/rocm/)

The vLLM wheel requests nine architecture-specific ROCm SDK device extras. HTTP headers for those nine wheels totaled 4,302,905,885 bytes before PyTorch, vLLM and the other packages. No production wheelhouse was staged. The optional bundler checks wheel compatibility across the lock, reports known outstanding bytes and missing sizes, and checks free space before copying its selected files. Resolver caches and installed files need additional space.

Mac verification on Python 3.14.5 ran `PYTHONPATH=src python3 -m unittest discover -s tests -q` (109 tests, one optional test skipped). Fixtures exercised target-wheel selection, checksum rejection, retry, offline installation in a fresh environment, incremental tokenizer staging, check-only model verification, and pre-download disk-space failure. All four tokenizer checksums matched the pinned revision. Bash syntax checks passed for the helper scripts, and the new Python files parsed with the 3.12 grammar. The subsequent Linux session used the online installer.

After resolution succeeds, the optional commands below stage artifacts outside the checkout. Bundle creation uses Python 3.12+ with `packaging` or pip and requires curl. Keep the entire wheelhouse directory including `manifest.json`. Retrying reuses wheels whose SHA-256 matches the lock.

```sh
scripts/vllm/prepare.sh --wheelhouse "$HOME/vllm-wheels"
scripts/models/fetch-qwen.sh --with-tokenizer "$HOME/models/Qwen2.5-0.5B-Instruct"
scripts/models/fetch-qwen.sh --check-only --with-tokenizer "$HOME/models/Qwen2.5-0.5B-Instruct"
```

Check-only verifies the reference files offline and lists every missing or damaged file. It also works after transferring the directory. On the externally prepared Linux host, use the paths where those directories were placed. Install with `scripts/vllm/install.sh --wheelhouse /path/to/vllm-wheels`, then run `scripts/vllm/verify.sh`. Run the doctor command in the live validation record with the staged model.

## Live validation

The Ubuntu 24.04.5 reference droplet exposed one AMD Instinct MI300X VF (gfx942) at `0000:83:00.0`. On 2026-12-07, the online install and standalone verifier ran with Python 3.12.3, ROCm 10.0.0, vLLM `0.34.0+rocm100`, PyTorch `2.13.0+rocm10.0.0` (HIP `7.15.26333`), and Triton `3.8.0+git669b31ac`. Check-only verification matched the pinned Qwen revision and all tokenizer and weight checksums.

Two deep CLI runs returned `ready` (exit 0) with identical generation evidence. It generated four tokens offline from `Qwen/Qwen2.5-0.5B-Instruct` revision `7ae557604adf67be50417f59c2c2f167def9a775`. The engine reported `RocmPlatform`, attention backend `ROCM_ATTN`, and model parameters on `cuda:0`. The report had 15 passes and one core compatibility-matrix warning. Validation ran as root. The default environment-only CLI also returned `ready` with no model loaded.

The Python 3.12.3 test run (`PYTHONPATH=src python3 -m unittest discover -s tests -q`) ran 112 tests with 110 passes and two skips. The optional CPU LoRA test requires a separately configured interpreter. The installer’s incompatible-interpreter test skips on a compatible interpreter. The vLLM fixtures exercised absent and broken imports, a non-ROCm platform, incomplete or unsafe models, startup and kernel failures, out-of-memory, zero tokens, wrong-device execution, missing backend evidence, timeout and success.

The model-inspection subprocess initially aborted because it loaded both the system and wheel copies of ROCm's compiler library. The tested workload environment puts the wheel libraries first. Triton also needs the Python development headers to compile its HIP helper on first use.

From the checkout, after installing the environment and staging the reference model:

```sh
sdk="$PWD/.venv-vllm/lib/python3.12/site-packages/_rocm_sdk_core/lib"
LD_LIBRARY_PATH="$sdk:$sdk/llvm/lib" PYTHONPATH=src python3 -m rocm_doctor \
    --target vllm --python .venv-vllm/bin/python --deep \
    --model /models/Qwen2.5-0.5B-Instruct --json
```

## Installation notes

Installation research from 2026-12-04:

- The latest vLLM release was `v0.34.0`. Its PyPI wheels are CUDA builds, so `pip install vllm` does not give a ROCm build.
- vLLM publishes a ROCm wheel index at `https://wheels.vllm.ai/rocm/`. It includes `vllm-0.34.0+rocm100` for Python 3.12 on x86-64, which matches the droplet's Python 3.12 and system ROCm 10.0. The same index carries AMD's own PyTorch packages per GPU architecture, including `gfx942` for the MI300X.
- AMD also publishes Docker images as `rocm/vllm`. The newest tags were about 23 GB, with Python 3.14, PyTorch 2.14.0, and vLLM 0.32.0.
- The Mac resolution selected a different PyTorch build from the pinned `torch==2.14.1+rocm7.2` in `.venv-pytorch`. The helper uses a separate environment.

## Open decisions

| Decision | Notes |
|---|---|
| Installation method | PROVISIONAL helper uses the ROCm wheel index. Other candidates are the `rocm/vllm` Docker image and a source build. |
| Environment layout | PROVISIONAL helper uses a dedicated `.venv-vllm`. Sharing `.venv-pytorch` would require verifying package compatibility. |
| vLLM version to pin | PROVISIONAL helper selects 0.34.0+rocm100. `v0.34.0` was the latest on 2026-12-04 |
| Tokenizer handling | PROVISIONAL: use the staged tokenizer and a fixed text prompt |
| GPU memory share and context length | PROVISIONAL: 10% memory utilization, 128-token context, one sequence |
| Eager mode versus graph capture or compilation | PROVISIONAL: use eager mode. Compilation exercises more of the stack but takes longer. |
| Prompt, number of tokens, and timeouts | PROVISIONAL: “The capital of France is”, greedy sampling, up to four tokens, 90 seconds for inspection and 300 seconds for startup plus generation |
| Device evidence | PROVISIONAL: inspect the engine worker’s platform, model parameter devices and attention layer backends after generation |
| GPU selection on multi-GPU hosts | PROVISIONAL: use the first visible device with tensor parallelism set to one |

## Out of scope

- The OpenAI-compatible API server and client compatibility
- Throughput and latency benchmarks
- Multi-GPU and tensor parallelism
- Quantized models and comparisons between attention backends
- Installing or managing vLLM from the doctor

## Verification and definition of done

Use fixtures and CLI integration tests for an absent package, an import failure, a non-ROCm build, an incomplete model directory, an out-of-memory error, an engine start-up failure, zero generated tokens, a timeout, and success. Record one live pass on the AMD Developer Cloud MI300X droplet with the vLLM, PyTorch, and ROCm versions, the GPU, the model identity, the attention backend, and the generated token count.
