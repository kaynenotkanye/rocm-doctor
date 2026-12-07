# ROCm Doctor

ROCm Doctor checks ROCm configuration on Linux and reports whether HIP can see your AMD GPU. It also checks llama.cpp, PyTorch, and LoRA fine-tuning environments and can verify GPU execution with an opt-in probe.

The tool was developed for Ubuntu GPU droplets in the **AMD Developer Cloud (powered by DigitalOcean)**. The [core validation record](#core-validation-on-the-development-server) covers an Ubuntu droplet with an AMD Instinct MI300X. Compatibility on other configurations is unverified.

The CLI requires Python 3.12+ and uses only the standard library. Target checks use your existing llama.cpp executables or PyTorch environment. Checks run offline. The setup helpers use the network to obtain source code or packages.

See the [roadmap](https://github.com/kaynenotkanye/rocm-doctor/blob/main/ROADMAP.md) and [reporting contract](https://github.com/kaynenotkanye/rocm-doctor/blob/main/SPECS.md) for milestone and reporting details.

See [Practical usage after MVP-9](https://github.com/kaynenotkanye/rocm-doctor/blob/main/PRACTICAL-USAGE.md) for ideas on exercising inference backends and building your own image workflows.

| Target | Default checks | Opt-in probe |
|---|---|---|
| [`llama.cpp`](#check-an-installed-llamacpp-build) | Inspect binaries and enumerate HIP devices | `--deep --model GGUF` verifies local inference and GPU layer offload |
| [`pytorch`](#check-a-pytorch-environment) | Inspect the Python environment, PyTorch build, and visible HIP devices | `--deep` verifies GPU forward computation and gradients |
| [`peft`](#check-a-peft-environment-for-lora) | Inspect PyTorch HIP devices and Transformers and PEFT imports | Verify one LoRA or [QLoRA](#check-a-peft-environment-for-qlora) training step |
| [`diffusers`](https://github.com/kaynenotkanye/rocm-doctor/blob/main/MVP-7.md#cli) | Inspect PyTorch HIP devices and the Diffusers pipeline import | `--deep --model DIR` checks one local Stable Diffusion UNet forward pass. Validated on the MI300X with Diffusers 0.43.0. |
| [`ollama`](https://github.com/kaynenotkanye/rocm-doctor/blob/main/MVP-8.md#cli) | Inspect the client, bundled ROCm runtime, and local service | `--deep --model qwen2.5:0.5b` generates tokens with a pulled model, checks GPU offload, and unloads it. |
| [`comfyui`](#check-a-comfyui-installation) | Inspect the installation, its revision and base requirements, and PyTorch HIP devices in ComfyUI's interpreter | `--deep` checks ComfyUI's device selection, runs a computation on that device, and starts a headless server to read the devices it reports. Validated on the MI300X with ComfyUI `v0.47.3`. |
| [`vllm`](https://github.com/kaynenotkanye/rocm-doctor/blob/main/MVP-9.md#cli) | Inspect PyTorch HIP devices, vLLM’s ROCm platform and Triton | `--deep --model DIR` generates tokens offline and reports the device and attention backend. |

For a standalone vLLM installation, see the [ROCm wheel installer and environment check](https://github.com/kaynenotkanye/rocm-doctor/blob/main/MVP-9.md#standalone-install-and-verification).

## Quick start

Install ROCm Doctor from [PyPI](https://pypi.org/project/rocm-doctor/) in a Python 3.12+ virtual environment. Run the checks as the same user who runs your GPU workload, since device permissions are checked for that user.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install rocm-doctor
rocm-doctor --version
rocm-doctor --verbose
```

### Run from a source checkout

From the project root (the directory containing `pyproject.toml`), run:

```sh
PYTHONPATH=src python3 -m rocm_doctor
PYTHONPATH=src python3 -m rocm_doctor --verbose
PYTHONPATH=src python3 -m rocm_doctor --json
PYTHONPATH=src python3 -m rocm_doctor --list-targets
```

To install the checkout into an activated virtual environment, run `python -m pip install .` from the project root.

Alternatively, run `just zipapp` and invoke `./dist/rocm-doctor`. Use `just test` for the fixture and CLI suite. With the Python build frontend installed, `just build` produces a wheel and source distribution.

## What the report covers

The CLI inspects the visible PCI inventory, AMDGPU driver links, KFD topology, VRAM counters and device nodes. It attempts a read/write open under the caller's identity. A separate, time-limited Python process loads the HIP runtime. When prerequisites pass, HIP device PCI addresses are matched against accessible GPUs. Runtime discovery checks the dynamic loader, ROCM_PATH, HIP_PATH, tool locations on PATH and conventional ROCm prefixes. An absent HIP compiler is informational.

Exit codes are 0 for passed required checks, 1 for a confirmed unmet requirement, 2 for invalid arguments and 3 for indeterminate coverage or diagnostic errors. JSON schema version 1 includes evidence, remediation, timings and counts. Official compatibility is unknown without a versioned matrix. The verification level identifies configuration and enumeration coverage or the requested functional probe.

## Core validation on the development server

Tested on 2026-12-03 with Python 3.12.3, Ubuntu 24.04.5 LTS x86_64, kernel `6.8.0-147-generic` and ROCm prefix version `10.0.0`. HIP enumerated one AMD Instinct MI300X VF at `0000:83:00.0` (PCI ID `1002:74b5`). Sysfs reported the `amdgpu` driver, `gfx942` and 205822885888 bytes of VRAM.

| Execution identity and device visibility | Observed result | Exit |
|---|---|---|
| Root on host | Opened KFD and renderD129, loaded HIP and enumerated the GPU | 0 |
| UID 65534 with supplementary render group | Opened both nodes and enumerated the GPU | 0 |
| UID 65534 without supplementary groups | Permission denied on both nodes, enumeration skipped | 1 |
| Root in the earlier restricted session | Both device nodes missing, enumeration skipped | 1 |

The non-root checks used temporary process credentials. Healthy core runs recorded seven passes and one warning for unknown official compatibility.

## Build llama.cpp with HIP

Run these helpers from the repository root on an Ubuntu AMD GPU host with the matching ROCm development toolchain installed.

```bash
scripts/llama-cpp/prepare.sh
scripts/llama-cpp/build.sh
```

The build script enables HIP with `GGML_HIP=ON`, selects GitHub’s latest published release, and prints the executable directory. To reproduce the validated build, set `LLAMA_CPP_TAG=v1.1.0` when running the build script. The default source directory is `$HOME/src/llama.cpp-releases/<tag>`. Set `LLAMA_CPP_ROOT` to change its parent or `BUILD_JOBS` to adjust parallelism.

Pass the printed executable directory to the verification script, for example:

```bash
scripts/llama-cpp/verify.sh "$HOME/src/llama.cpp-releases/v1.1.0/build/bin"
```

The script saves each executable’s version, device listing and exit status in a fresh temporary directory and prints its path. Inspect the listings for the AMD GPU and HIP backend. A successful exit means both executables completed the probes.

## Check an installed llama.cpp build

```sh
rocm-doctor --target llama.cpp
rocm-doctor --target llama.cpp --target-path "$HOME/src/llama.cpp-releases/v1.1.0/build/bin" --json
```

By default the target searches PATH. An explicit directory restricts discovery to that installation. After core HIP enumeration succeeds, the CLI runs each discovered executable's version and help probes and uses the advertised `--list-devices` option. Each command has an eight-second timeout and a 256 KiB output limit. A pass requires a HIP/ROCm device entry for every discovered executable. A single installed executable is sufficient.

The probe works with static or shared backends that expose a recognizable device inventory. A Vulkan-only inventory or an explicit empty list fails the HIP visibility requirement. An empty list can result from a CPU-only build or a hidden GPU. Unsupported flags, ambiguous backend names, and unrecognized output yield an indeterminate result. The default target invocation stops after configuration and enumeration.

On 2026-12-04, the target passed as root on Ubuntu 24.04 with ROCm 10.0.0. Both the v1.1.0 llama-cli and llama-server (commit `1715275`) listed the MI300X VF as `ROCm0`. A separate CPU-only llama-cli built from the same revision listed `(none)` and returned diagnostic exit 1 with core HIP enumeration still passing. Vulkan-only inventory handling was tested with a fixture.

### Verify local inference

```sh
rocm-doctor --target llama.cpp --target-path "$HOME/src/llama.cpp-releases/v1.1.0/build/bin" \
  --deep --model /models/Qwen_Qwen3.5-122B-A10B-Q4_K_M-00001-of-00002.gguf
```

Select the first shard for a split GGUF and keep the other shards beside it. The deep check starts a separate offline llama-cli process, selects the first enumerated HIP device, and loads the model with a 512-token context and a four-token generation limit. Allow enough spare GPU memory for this process. It has a 180-second timeout and captures up to 4 MiB of diagnostics.

Both text and JSON reports include model loading, observed layer placement, and generation findings. A passing functional result requires successful completion, full or partial HIP layer offload, and positive completion-token evidence. An unsupported CLI or unrecognized diagnostics yield indeterminate coverage.

The MI300X validation run recorded 50 of 50 layers on `ROCm0` and four generated tokens. See the [live validation record](https://github.com/kaynenotkanye/rocm-doctor/blob/main/MVP-3.md#live-validation).

## Check a PyTorch environment

To reproduce the MVP-4 setup, install the tested PyTorch build in a dedicated environment from the repo root. This helper needs Python 3.12 with venv support (`python3.12-venv` on Ubuntu 24.04) and downloads `torch==2.14.1+rocm7.2` from PyTorch's ROCm 7.2 wheel index.

```sh
scripts/pytorch/install.sh
PYTHONPATH=src python3 -m rocm_doctor --target pytorch --python .venv-pytorch/bin/python --deep
```

The helper defaults to `.venv-pytorch` in the repo root. Pass a directory argument to use a different virtual environment.

For an existing workload environment, pass its interpreter to ROCm Doctor.

```sh
rocm-doctor --target pytorch --python /opt/ml/.venv/bin/python
rocm-doctor --target pytorch --python /opt/ml/.venv/bin/python --deep --json
```

Omit `--python` to use the interpreter running ROCm Doctor. Point `--python` at the Python executable that runs your workload, especially if PyTorch is installed in a virtual environment. The report shows the Python prefix, PyTorch version, HIP build version and visible devices. PyTorch uses names like `cuda:0` for AMD GPUs in its HIP builds.

With `--deep`, the CLI selects the first visible HIP device and runs a small FP32 forward and backward pass. It verifies GPU tensor placement, synchronization, the computed output and gradients. The default inspection has a 20-second timeout and the separate computation worker has a 60-second timeout. On the MI300X, PyTorch `2.14.1+rocm7.2` reported HIP `7.2.53211` and passed both checks. See the [PyTorch validation record](https://github.com/kaynenotkanye/rocm-doctor/blob/main/MVP-4.md#live-validation).

## Check a PEFT environment for LoRA

LoRA (low-rank adaptation) fine-tunes a model by training small adapter weights while keeping the base weights frozen. To set up the probe on Ubuntu 24.04, ensure `python3.12-venv` is installed, then run these commands from the repository root.

```sh
scripts/pytorch/install.sh
scripts/peft/install.sh
PYTHONPATH=src python3 -m rocm_doctor --target peft --python .venv-pytorch/bin/python
PYTHONPATH=src python3 -m rocm_doctor --target peft --python .venv-pytorch/bin/python --deep --mode lora --json
```

For an existing workload environment, pass its interpreter with `--python`. The default check reports the PyTorch HIP devices and whether Transformers and PEFT can be imported. The deep check builds a tiny model in memory and runs one forward pass, backward pass, and optimizer step on the first visible HIP device. It checks for finite loss and gradients, updated adapter weights, and unchanged base weights. The offline probe uses synthetic inputs and generates its own model weights. See the [MVP-6 specification](https://github.com/kaynenotkanye/rocm-doctor/blob/main/MVP-6.md).

## Check a PEFT environment for QLoRA

QLoRA trains LoRA adapters on a frozen, 4-bit base model. Use the same PyTorch and PEFT environment as for LoRA. Install the tested `bitsandbytes` build and stage the reference model before running the offline probe.

```sh
BITSANDBYTES_SPEC=bitsandbytes==0.50.2 scripts/qlora/install.sh
scripts/models/fetch-qwen.sh
PYTHONPATH=src python3 -m rocm_doctor --target peft --python .venv-pytorch/bin/python \
  --deep --mode qlora --model /models/Qwen2.5-0.5B-Instruct --json
```

Use `--mode qlora` alone with the PEFT target to check whether `bitsandbytes` imports. The deep probe requires a local model directory with `config.json` and safetensors weights. It checks that packed 4-bit layers run on the selected HIP device and that the training step updates the adapters. The reference Qwen model and the tested versions are recorded in the [MVP-6.5 validation record](https://github.com/kaynenotkanye/rocm-doctor/blob/main/MVP-6.5.md#live-validation).

## Check a ComfyUI installation

With ROCm Doctor 1.0.0 installed, pass the ComfyUI directory and the interpreter that launches it. Use `--deep` for the GPU computation and server check.

```sh
rocm-doctor --target comfyui --target-path /opt/ComfyUI --python /opt/ComfyUI/.venv/bin/python
rocm-doctor --target comfyui --target-path /opt/ComfyUI --python /opt/ComfyUI/.venv/bin/python --deep --json
```

To reproduce the tested installation on Ubuntu 24.04, run these setup helpers from the repository root. The prepare step needs root or sudo for `apt-get`.

```sh
scripts/comfyui/prepare.sh
scripts/comfyui/install.sh ~/ComfyUI-rocm-doctor v0.47.3
```

Use `~/ComfyUI-rocm-doctor` and its `.venv/bin/python` in the checks above.

The default check reports the ComfyUI version and git revision. It checks each entry in `requirements.txt` against the interpreter's installed packages and runs the PyTorch HIP checks in that interpreter. Custom nodes are never read or loaded.

With `--deep`, the CLI imports ComfyUI's device-management code and reports the device it selects. It runs a small forward and backward computation on that device. It then starts ComfyUI on `127.0.0.1` with custom nodes disabled and its writable directories in a temporary directory, and reads the devices from `/system_stats`. The server is always stopped afterwards. No model is loaded and no image is generated.

On the MI300X, ComfyUI `v0.47.3` (commit `e99239bf30d4`) with PyTorch `2.14.1+rocm7.2` (HIP `7.2.53211`) selected `cuda:0 AMD Instinct MI300X VF` and passed the computation. Its server started in about 7 seconds and reported the GPU. See the [ComfyUI validation record](https://github.com/kaynenotkanye/rocm-doctor/blob/main/MVP-5.md#live-validation) for the full set of tested versions.
