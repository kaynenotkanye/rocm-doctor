# MVP-8 — Ollama on ROCm

Status: Implemented and validated on MI300X | Depends on the core checks (MVP-1). It does not depend on the PyTorch milestones. Ollama runs a llama.cpp-style engine, so it is related to [MVP-2](MVP-2.md) and [MVP-3](MVP-3.md), but it ships its own bundled ROCm libraries and runs as a background service.

## Objective

Answer whether an installed Ollama can run a locally pulled model on the AMD GPU. Trace the path from the Ollama installation and its bundled ROCm runtime, through the local Ollama service, to a short generation that is confirmed to run on the GPU. Report each layer separately, so a failure can be placed in system ROCm (core checks), the Ollama installation, the service, the model, or GPU offload.

Ollama is in scope because it has the largest hobbyist audience of the local LLM runners, and its bundled ROCm can fail differently from the system ROCm.

## CLI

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
- Users may pass any other pulled model through `--model`. The live validation covers the reference model.

## Setup notes

These notes come from Ollama's install script and release page on 2026-12-04. Confirm them during implementation.

- The official install script (`https://ollama.com/install.sh`) installs a systemd service that listens on `127.0.0.1:11434`. It accepts `OLLAMA_VERSION` to install a specific release. The latest release was `v0.40.21`.
- The script downloads the ROCm bundle (`ollama-linux-amd64-rocm`) only if it detects an AMD GPU with `lspci` or `lshw`. If neither tool is installed, it installs a CPU-only Ollama and prints a warning. Install `pciutils` before running it. A silent CPU-only install is one of the failures this target should detect.
- Ollama's bundled ROCm libraries are separate from the system ROCm that the core checks inspect.

## Implementation decisions

- The doctor checks the existing service at `127.0.0.1:11434` and ignores host and proxy overrides. A stopped service ends the probe. A CLI/server version mismatch produces a warning.
- The installation check looks for bundled HIP under the executable prefix in `lib/ollama/rocm*`. A recognizable CPU backend without HIP fails the AMD installation check. Other layouts produce an indeterminate result.
- The deep check resolves an omitted tag to `:latest`, reads the manifest digest from the local inventory, and checks local model metadata before generation. Cloud models are ineligible.
- The prompt is “Say hello.” with an eight-token cap. Generation has a 60-second deadline. Each other request has eight seconds. Output is limited to 256 KiB per call.
- Ollama selects the GPU. The probe matches the loaded name and digest and compares `size_vram` with `size`. Full offload passes, partial offload warns, and CPU fallback fails. Missing evidence produces an indeterminate result.
- The generation request uses a 30-second keep-alive. After attempting generation, the doctor requests immediate unload, including on timeout, and checks the acknowledgement.

## Live validation

On 2026-12-05, the probe returned exit 0 on Ubuntu 24.04.5, Python 3.12.3, system ROCm 10.0.0, and an AMD Instinct MI300X VF (gfx942, PCI 0000:83:00.0). The official Linux amd64 and ROCm archives for v0.40.21 were extracted into one temporary prefix. Its server ran with cloud inference disabled. The staged executable and server both reported 0.40.21. These versions record the tested setup.

| Observation | Result |
|---|---|
| Bundled HIP | `lib/ollama/rocm_v7_2/libamdhip64.so.7` |
| Reference model | `qwen2.5:0.5b` |
| Local manifest digest | `a8b0c51577010a279d933d14c2a8ab4b268079d44c5c8830c0a93900f1827c67` |
| Weight blob SHA-256, independently hashed after pull | `c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515` |
| Loaded model | 936,126,709 of 936,126,709 bytes in GPU memory |
| Generation and cleanup | 8 output tokens, unload acknowledged |
| Summary | 14 PASS, 1 WARN (core compatibility matrix unavailable), 0 FAIL, 0 ERROR |

To reproduce with that release installed and its local service running, stage the model once and run the probe from the repository:

```sh
ollama pull qwen2.5:0.5b
PYTHONPATH=src python3 -m rocm_doctor --target ollama --deep --model qwen2.5:0.5b --json
```

## Repeatable setup and validation

From the repository root on Ubuntu x86_64, run the following commands with Bash, Python 3.12+, curl, tar, zstd, and sha256sum available. The installer downloads about 2.74 GB of compressed archives for v0.40.21, checks their release digests, and extracts them under `~/.local/ollama-v0.40.21`. Pass a new directory to the installer and use `--prefix DIR` on the session runner to choose another location.

```sh
scripts/ollama/install.sh
scripts/droplet/mvp8-session.sh
```

The default session starts a local server on port 11434, checks installation and service readiness, and stops that server. The port must be free. Each run prints the path of its archive under `session-logs/`. The archive contains the server log, doctor reports and exit codes.

For a deep check, first stage the model if needed. Run the following in one terminal. To reuse a persistent model store, set `OLLAMA_MODELS` to its path before starting the server and use the same setting for subsequent sessions.

```sh
prefix="$HOME/.local/ollama-v0.40.21"
export OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1
"$prefix/bin/ollama" serve
```

In a second terminal, pull the model from the registry through that local service.

```sh
OLLAMA_HOST=127.0.0.1:11434 "$HOME/.local/ollama-v0.40.21/bin/ollama" pull qwen2.5:0.5b
```

Stop the staging server with Ctrl-C. In the first terminal run `scripts/droplet/mvp8-session.sh --deep`. It runs the environment check first and then tests the locally staged model. Use `--deep --model NAME` for another model.

## Out of scope

- Pulling models, creating Modelfiles, and managing the service (install, start, stop, configure)
- Ollama's OpenAI-compatible API and other clients, such as SillyTavern
- Performance measurement
- Multi-GPU placement and remote Ollama servers
- Consumer-GPU workarounds such as `HSA_OVERRIDE_GFX_VERSION`, because only the MI300X droplet is in scope

## Verification and definition of done

Use fixtures and CLI integration tests for a missing executable, a CPU-only installation, a stopped service, a missing model, CPU fallback, partial offload, zero generated tokens, a timeout, and success. Record one live pass on the AMD Developer Cloud MI300X droplet with the Ollama version, the bundled ROCm evidence, the GPU, the model digest, the offload evidence, and the generated token count.
