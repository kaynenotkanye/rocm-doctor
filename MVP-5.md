# MVP-5 — ComfyUI on ROCm

Status: Validated on the MI300X on 2026-12-07. | ROCm Doctor version: 1.0.0. | Depends on MVP-4.

## Objective

Confirm that ComfyUI can see and use the AMD GPU. Trace readiness from the ComfyUI installation through its Python environment to the ROCm GPU, and then through ComfyUI's own device selection and a running ComfyUI server. Reuse the PyTorch checks to show whether a failure belongs to ROCm, the Python environment, or ComfyUI.

## CLI

```sh
rocm-doctor --target comfyui --target-path /opt/ComfyUI --python /opt/ComfyUI/.venv/bin/python
rocm-doctor --target comfyui --target-path /opt/ComfyUI --python /opt/ComfyUI/.venv/bin/python --deep --json
```

For this target, `--target-path` identifies the ComfyUI installation directory. Require an explicit installation and interpreter in the first release so the result is tied to a known setup. `--model` is not accepted, because no probe loads a model.

## Acceptance criteria

| ID | Feature | Acceptance criteria |
|---|---|---|
| F-026 | Installation and environment | Validate the supplied installation and interpreter paths. Report the ComfyUI version or revision when available, and inspect the environment used to launch it. |
| F-027 | ROCm and dependencies | Run core checks and reuse the PyTorch HIP checks with the selected interpreter. Report missing or incompatible base dependencies where the installation provides usable dependency metadata. Label unresolved dependency coverage. |
| F-028 | Scope and reporting | Separate installation, dependency, GPU visibility, and deep-probe findings. Preserve JSON and exit behavior. Keep all probes offline and bounded, with no model loading, no image generation, and no custom-node execution. Start a ComfyUI server only with `--deep`. |
| F-048 | ComfyUI device selection and computation (`--deep`) | Import ComfyUI's device-management code in the selected interpreter, without starting the server, and report the device ComfyUI selects and its memory. Run a short computation on that device and check it against a CPU reference. Report a CPU selection as a failure, distinct from a missing GPU in PyTorch. |
| F-049 | ComfyUI server startup (`--deep`) | Start the installed ComfyUI on a local address with custom nodes disabled and its writable data in a temporary directory. Wait for its system status endpoint, with a time limit. Report the devices, ComfyUI version, and PyTorch version that the server reports, and whether it selected the AMD GPU. Always stop the server and its child processes afterwards, including on failure and timeout. Report a startup crash, a timeout, an unreadable response, and CPU fallback distinctly, with the end of the server log as evidence. |

## Probe levels

The default run covers F-026 and F-027. `--deep` adds F-048 and F-049.

| Level | Runs with | What it does | What it proves |
|---|---|---|---|
| PyTorch environment | Default | MVP-4 PyTorch checks in ComfyUI's interpreter | PyTorch in that environment sees the GPU |
| ComfyUI device selection | `--deep` | Imports `comfy.model_management` and asks which device and memory mode ComfyUI selects | ComfyUI's own logic picks the AMD GPU |
| Computation on ComfyUI's device | `--deep` | Short tensor computation on the selected device, checked against the CPU | The device ComfyUI selects actually computes |
| Server startup | `--deep` | Starts `main.py` headless, reads `/system_stats`, then stops it | The real ComfyUI server starts and reports the GPU |

## Settled decisions

Settled on 2026-12-07. The maintainer chose the first group. For the second group, the maintainer delegated the choice to the Mac agent and asked for the most pragmatic option that keeps the check useful. The droplet agent settled the rows marked "Droplet agent" from the live session (see "Live validation").

| Decision | Choice | Decided by |
|---|---|---|
| What `--deep` runs | Both ComfyUI device selection with a computation on that device (F-048), and headless server startup (F-049) | Maintainer |
| Image generation | Out of scope. No workflow is submitted and no model is loaded. | Maintainer |
| Model downloads | None. ComfyUI starts with an empty `models/` directory. | Maintainer |
| Installation and interpreter | Both `--target-path` and `--python` are required. No auto-detection in the first release. | Maintainer |
| GPU selection on multi-GPU hosts | The first visible device, as the other targets do | Maintainer |
| Upstream repository | `https://github.com/Comfy-Org/ComfyUI.git`. The older `comfyanonymous/ComfyUI` address redirects there. | Maintainer |
| Severity of a missing dependency | Every missing or incompatible base requirement fails `comfyui.dependencies`. ComfyUI imports most of them at startup, so a missing one usually stops it from running. | Mac agent |
| Dependency check strictness | Every `requirements.txt` entry is checked for presence. Version ranges and environment markers are checked when `packaging` is importable in the selected interpreter (it usually is, because ComfyUI's requirements include `transformers`, which depends on it. Session step 07 shows whether this holds). Otherwise those entries are listed as unchecked in a `comfyui.coverage` WARN that doesn't affect the exit code. Options, URLs, and paths are always unchecked. | Mac agent |
| Custom nodes | Ignored in every run. Nothing in `custom_nodes/` is read, listed, or loaded. | Mac agent |
| Computation in F-048 | The MVP-4 forward and backward computation, run in the selected interpreter on the device index that ComfyUI selected | Mac agent |
| Server address and port | `127.0.0.1` and a free port from the kernel, so a ComfyUI already running on 8188 is not disturbed. The server's reported `argv` must contain that port, which guards against reading another server. | Mac agent |
| ComfyUI revision to validate | `v0.47.3` (commit `e99239bf30d4`, 2026-12-05), the newest upstream `v*` release tag at the time of the session. It passed every step, so no fallback was needed. | Droplet agent |
| Installation method and environment layout | Kept: `scripts/comfyui/install.sh`, a git clone with its own `.venv`, ROCm `torch` from `scripts/pytorch/install.sh`, `torchvision` and `torchaudio` from the ROCm index, then `requirements.txt` constrained to those builds. Step 03 kept `torch 2.14.1+rocm7.2`, and `pip check` found no broken requirements. | Droplet agent |
| Installation markers | Kept: `main.py`, `comfy/model_management.py`, and `requirements.txt`. The version comes from `comfyui_version.py` (`0.47.3`), and the revision from `.git` (commit and `v0.47.3` tag, detached HEAD). | Droplet agent |
| Server launch flags and data directory | Kept: `--listen 127.0.0.1 --port N --disable-all-custom-nodes` plus `--user-directory`, `--input-directory`, `--output-directory`, and `--temp-directory` in a temporary directory. Step 04 found every flag. Step 13 showed no change to the installation. ComfyUI wrote only `input/3d` and `temp/temp` inside the scratch directory, and the doctor removed it. | Droplet agent |
| Timeouts | Dependency probe 10 s, device selection 20 s, computation 60 s, server startup 30 s, and a clean stop 10 s. Each is about three times the slowest first run, rounded up. Device selection and computation never go below the MVP-4 limits for the same PyTorch work (inspection 20 s, computation 60 s), so ComfyUI's probe can't time out on work that MVP-4 allows. The stop timeout is a grace period before SIGKILL and stays at 10 s. | Droplet agent |
| Evidence of GPU selection from the server | Kept: the first `/system_stats` device has type `cuda` and its name contains the PyTorch device name. ComfyUI v0.47.3 reported `cuda:0 AMD Instinct MI300X VF : native`, type `cuda`. With the GPU hidden, ComfyUI exits at startup (`RuntimeError: No CUDA GPUs are available`) instead of falling back to the CPU. | Droplet agent |

## Implementation

Implemented on the Mac on 2026-12-07 and validated on the MI300X droplet the same day.

- `src/rocm_doctor/comfyui.py`: the installation check, the dependency, device and computation probes, and the server start, poll, and stop
- `src/rocm_doctor/comfyui_worker.py`: runs in ComfyUI's interpreter. It checks `requirements.txt` against installed distributions and imports `comfy.model_management` from a scratch directory.
- `tests/test_comfyui.py`: a fake installation with a fake `comfy.model_management`, a fake `main.py` that serves `/system_stats` with `http.server`, the fake `torch` from the PyTorch tests, and a fake `packaging`
- `TARGET_SPECS` gained a `requires` field. `--target comfyui` without `--target-path` and `--python` is a usage error (exit 2).

Findings: `pytorch.*` as in MVP-4, then `comfyui.installation`, `comfyui.dependencies`, `comfyui.coverage` (WARN only when something is unchecked, not required), and either `comfyui.functional` (SKIP without `--deep`) or `comfyui.device`, `comfyui.computation`, and `comfyui.server`. `--deep` sets `verification_level` to `functional-comfyui`. The JSON report has a `comfyui` section with `installation`, `dependencies`, `device`, `computation`, and `server`, including the end of the server log.

## Droplet session

`scripts/droplet/mvp5-session.sh [git-tag-or-commit]` is the scouting run and the live validation in one. It ran on 2026-12-07 (see "Live validation"). It installs ComfyUI with `scripts/comfyui/install.sh` into `~/ComfyUI-rocm-doctor` (override with `COMFYUI_DIR`). It uses the given revision, or the newest upstream `v*` release tag, and records which one. Then it collects:

- the `main.py --help` output, with a present or missing line for each flag the doctor uses
- an import of `comfy.model_management` with an extra bogus argument, which shows whether the import parses arguments
- ROCm Doctor's core, default, and `--deep` runs, a repeat `--deep` run for timing, a hidden-GPU run and a bad-path run (both expected to fail), and a `--deep` run without network access
- a listing of the installation directory before and after the doctor runs, to show that nothing was written
- raw `/system_stats` responses and startup times with the GPU visible and hidden, for the test fixtures
- `pip freeze` and the ComfyUI commit

Logs and a `.tar.gz` go under `session-logs/`. Step 00 runs `scripts/comfyui/prepare.sh`, which installs `python3.12-venv`, `git`, `curl`, `util-linux`, and `iproute2` with `apt-get` and checks that `rocminfo` reports a GPU. It needs root or passwordless sudo.

## Out of scope

- Image generation, workflow submission, and model loading
- Custom-node execution
- Installing, updating, or configuring ComfyUI
- ComfyUI Desktop and other installation layouts
- Performance measurement

## Verification and definition of done

Cover invalid installation paths, missing dependencies, a CPU-only PyTorch environment, and a healthy HIP environment. For `--deep`, cover ComfyUI selecting the CPU, a failed computation, a server that crashes at startup, a server that never becomes ready, an unreadable status response, server-reported CPU fallback, cleanup after each failure, and success. Mac tests use fake installations, including a fake `main.py` that serves canned status responses. Include CLI integration coverage for path selection, `--deep`, and JSON. Record a live pass against a real ComfyUI installation on the AMD Developer Cloud MI300X droplet, including its revision, interpreter, ComfyUI's selected device, the computation result, and the server's reported devices.

## Live validation

On 2026-12-07, the Ubuntu 24.04.5 reference droplet exposed one AMD Instinct MI300X VF (gfx942), with 20 CPUs and 235 GiB of RAM. It ran Python 3.12.3 and system ROCm 10.0.0. ROCm Doctor ran from commit `4b098a7982cff444aa2d38c8974ca6a4db6d45b7` (`main` after PR #18, on a local `mvp-5-comfyui` branch) as root.

Tested and verified:

- ComfyUI `v0.47.3`, commit `e99239bf30d448c613b640a05e352dfe41d3834f` (2026-12-05), from `https://github.com/Comfy-Org/ComfyUI.git`
- Interpreter `/root/ComfyUI-rocm-doctor/.venv/bin/python` (Python 3.12.3)
- PyTorch `2.14.1+rocm7.2` (HIP `7.2.53211`), torchvision `0.29.1+rocm7.2`, torchaudio `2.11.0+rocm7.2`
- `packaging` `26.4`, `transformers` `5.27.0`, `comfyui-frontend-package` `1.59.15`, `comfyui-workflow-templates` `0.11.126`, `comfyui-embedded-docs` `0.5.18`, `comfy-aimdo` `0.6.0`, `comfy-kitchen` `0.2.42`. The full `pip freeze` is in session step 16.

Session results:

| Step | Result |
|---|---|
| 00 prepare, 01 system info, 02 revision (`v0.47.3`, newest tag) | Pass |
| 03 install | Pass in 198 s. `pip check` found no broken requirements, and the ROCm builds were kept. |
| 04 `main.py --help` | Pass. Every flag the doctor uses is present, as are `--base-directory` and `--cpu`. |
| 05 import probe | Pass in 2.7 s. Importing `comfy.model_management` with a bogus extra argument didn't parse arguments. It selected `cuda:0`, `NORMAL_VRAM`, `cpu_state GPU`, and `is_amd True`, and wrote nothing to the scratch directory. |
| 06 doctor core | `ready`, exit 0 |
| 07 doctor default | `ready`, exit 0, with 34 of 34 base requirements satisfied. The dependency worker found `packaging` 26.4, so version ranges were checked and no `comfyui.coverage` WARN was raised. |
| 08 doctor `--deep` | `ready`, exit 0, 16 passes. Server ready in 7.5 s. |
| 09 doctor `--deep` repeat | `ready`, exit 0. Server ready in 7.0 s. |
| 10 GPU hidden (`HIP_VISIBLE_DEVICES=-1`) | Expected failure, exit 1. `core.runtime.enumeration` and `pytorch.devices` FAIL. Device, computation, and server SKIP with clear reasons. No crash or hang. |
| 11 bad installation path | Expected failure, exit 1. `comfyui.installation` FAIL names the missing directory, and later findings SKIP. |
| 12 doctor `--deep` without network (`unshare -n`) | `ready`, exit 0. Startup doesn't need the network. |
| 13 installation unchanged | Pass. The file listing outside `.venv` and `.git` was identical before and after the doctor runs. |
| 14 raw server, GPU visible | Pass. Ready after 7.1 s. |
| 15 raw server, GPU hidden | Exit 1, recorded as allowed. ComfyUI exits at startup with `RuntimeError: No CUDA GPUs are available`, raised from `comfy.model_management.get_torch_device`. It doesn't fall back to the CPU. |
| 16 `pip freeze`, 17 revision | Pass |

Definition-of-done evidence from the `--deep` run:

- ComfyUI's selected device: `cuda:0`, named `cuda:0 AMD Instinct MI300X VF : native`, with 205,822,885,888 bytes of total memory, `vram_state NORMAL_VRAM`, and `is_amd True`
- Computation on `cuda:0`: output `14.0` and gradients `[4.0, 6.0, -4.0]`, both matching the CPU reference (rtol 1e-5, atol 1e-6). Input, output, and gradient tensors were all on `cuda:0`.
- Devices reported by the server's `/system_stats`: one device, `cuda:0 AMD Instinct MI300X VF : native`, type `cuda`, index 0, `vram_total` 205,822,885,888. The server reported ComfyUI `0.47.3`, PyTorch `2.14.1+rocm7.2`, and an `argv` containing the doctor's port and scratch directories.
- After every run, no ComfyUI server process remained and no `rocm-doctor-comfyui-server-*` directory was left in `/tmp`.

Timing measurements for the timeout decision. A separate `--deep` run with the page cache dropped (`echo 3 > /proc/sys/vm/drop_caches`) timed each worker. Its results were the dependency probe 0.1 s, device selection 3.2 s, computation 2.1 s, PyTorch inspection 3.6 s, server startup 6.5 s, server stop 0.1 s, and 15.9 s for the whole run. Warm-cache `--deep` runs took 12 to 15 s in total, with server startup between 5.5 and 7.5 s.

Changes made on the droplet:

- `src/rocm_doctor/comfyui.py` and `scripts/comfyui/install.sh`: removed the `PROVISIONAL` markers. Timeouts changed from 60/90/60/180/10 s to 10/20/60/30/10 s. After the change, the default, `--deep`, GPU-hidden, and offline steps were rerun, with the same verdicts and server startup in 5.5 s.
- `tests/test_comfyui.py`: the fake server's `argv[0]` is now the absolute path to `main.py`, as the real server reports it. `test_default_run` now hides any `packaging` that the host interpreter provides. It failed on the droplet because Ubuntu's system Python has `packaging` 24.0 in `dist-packages`. The test had relied on the Mac's interpreter lacking it.
- Python 3.12.3 test run (`PYTHONPATH=src python3 -m unittest discover -s tests`): 123 tests, OK, with 2 skips.

Reproduce from the checkout:

```sh
scripts/droplet/mvp5-session.sh v0.47.3
# or, against an existing installation:
PYTHONPATH=src python3 -m rocm_doctor --target comfyui --target-path ~/ComfyUI-rocm-doctor \
    --python ~/ComfyUI-rocm-doctor/.venv/bin/python --deep --json
```
