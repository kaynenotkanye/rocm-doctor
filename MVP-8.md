# MVP-8 — Ollama on ROCm

Status: Planned | Depends on the core checks (MVP-1). It does not depend on the PyTorch milestones. Ollama runs a llama.cpp-style engine, so it is related to [MVP-2](MVP-2.md) and [MVP-3](MVP-3.md), but it ships its own bundled ROCm libraries and runs as a background service.

## Objective

Answer whether an installed Ollama can run a locally pulled model on the AMD GPU. Trace the path from the Ollama installation and its bundled ROCm runtime, through the local Ollama service, to a short generation that is confirmed to run on the GPU. Report each layer separately, so a failure can be placed in system ROCm (core checks), the Ollama installation, the service, the model, or GPU offload.

Ollama is in scope because it has the largest hobbyist audience of the local LLM runners, and its bundled ROCm can fail differently from the system ROCm.

## Proposed CLI

```sh
rocm-doctor --target ollama
rocm-doctor --target ollama --target-path /usr/local/bin
rocm-doctor --target ollama --deep --model qwen2.5:0.5b --json
```

For this target, `--model` is an Ollama model name (`name:tag`), not a path. The model must already be pulled. ROCm Doctor never pulls models. `--target-path` restricts executable discovery, as for llama.cpp.

## Acceptance criteria

| ID | Feature | Acceptance criteria |
|---|---|---|
| F-040 | Installation | Find the `ollama` executable on PATH or in `--target-path`. Report its version and location, and whether the installation includes Ollama's bundled ROCm libraries. Distinguish a missing executable, a CPU-only installation, and an unrecognized layout. |
| F-041 | Local service | Check that the local Ollama API is reachable and report the server version. Report a stopped or unreachable service, and a version mismatch between the CLI and the server. Do not start, stop, or reconfigure the service by default. |
| F-042 | Generation on the GPU | With `--deep --model NAME`, confirm that the model is already present locally, without pulling. Run one short, bounded generation through the local API and confirm that tokens were generated. Confirm from the service's loaded-model status that the model is in GPU memory. Report full offload, partial offload, and none (CPU fallback) distinctly. Unload the model afterwards. |
| F-043 | Bounds and reporting | Contact only the local service and run no network downloads. Apply time and output limits. Report installation, service, model, offload, and generation as separate findings in terminal and JSON output, and keep the shared exit codes. An incomplete probe must not earn a functional pass. |

## Reference model

The reference model is `qwen2.5:0.5b` from the Ollama library. It is the same model as the [MVP-6.5](MVP-6.5.md) reference, Qwen2.5-0.5B-Instruct, packaged in Ollama's format.

- The model file is 397,807,936 bytes (about 398 MB). Its digest on 2026-12-04 was `sha256:c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515`. Record the digest again when staging.
- It is Apache 2.0 and needs no account or token. Its license file has the same SHA-256 as the Qwen `LICENSE` staged for MVP-6.5.
- Stage it once with `ollama pull qwen2.5:0.5b`, outside the probe. The doctor never pulls it.
- Users may pass any other pulled model through `--model`. Only the reference model is validated.

## Setup notes

These notes come from Ollama's install script and release page on 2026-12-04. Confirm them during implementation.

- The official install script (`https://ollama.com/install.sh`) installs a systemd service that listens on `127.0.0.1:11434`. It accepts `OLLAMA_VERSION` to install a specific release. The latest release was `v0.40.21`.
- The script downloads the ROCm bundle (`ollama-linux-amd64-rocm`) only if it detects an AMD GPU with `lspci` or `lshw`. If neither tool is installed, it installs a CPU-only Ollama and prints a warning. Install `pciutils` before running it. A silent CPU-only install is one of the failures this target should detect.
- Ollama's bundled ROCm libraries are separate from the system ROCm that the core checks inspect.

## Open decisions

| Decision | Proposal |
|---|---|
| Ollama version to pin for validation | The latest release at validation time |
| When the service is not running | Report it and stop. Don't start a temporary server. |
| Which service address to contact | Local only (`127.0.0.1:11434`). Whether to honor `OLLAMA_HOST` is open. |
| Evidence of GPU offload | The loaded-model status from the local API, which is expected to report how much of the model is in GPU memory. Confirm the exact field during implementation. |
| Prompt, generation length, and timeouts | Short fixed prompt and a few tokens, as in MVP-3 |
| How to verify the model digest after `ollama pull` | Open |
| Unloading the model after the probe | Yes |
| GPU selection on multi-GPU hosts | Open |

## Out of scope

- Pulling models, creating Modelfiles, and managing the service (install, start, stop, configure)
- Ollama's OpenAI-compatible API and other clients, such as SillyTavern
- Performance measurement
- Multi-GPU placement and remote Ollama servers
- Consumer-GPU workarounds such as `HSA_OVERRIDE_GFX_VERSION`, because only the MI300X droplet is in scope

## Verification and definition of done

Use fixtures and CLI integration tests for a missing executable, a CPU-only installation, a stopped service, a missing model, CPU fallback, partial offload, zero generated tokens, a timeout, and success. Record one live pass on the AMD Developer Cloud MI300X droplet with the Ollama version, the bundled ROCm evidence, the GPU, the model digest, the offload evidence, and the generated token count.
