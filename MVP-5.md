# MVP-5 — ComfyUI on ROCm

Status: Implemented on the Mac and awaiting droplet validation. Planned for 1.0.0. | Depends on MVP-4.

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

Settled on 2026-12-07. The maintainer chose the first group. For the second group, the maintainer delegated the choice to the Mac agent and asked for the most pragmatic option that keeps the check useful.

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

## Decisions delegated to the droplet agent

The maintainer delegated these to the agent that runs the droplet session, because they depend on what the session measures. Each has a `PROVISIONAL` placeholder in the code. If the session supports the placeholder, the agent keeps it and removes the `PROVISIONAL` marker. If it doesn't, the agent makes the smallest change the evidence supports, reruns the affected steps, and records the change. Either way, the agent records the choice and the evidence in "Live validation" and moves the row into "Settled decisions".

| Decision | PROVISIONAL placeholder | Evidence from the session |
|---|---|---|
| ComfyUI revision to validate | The newest upstream `v*` release tag. Fall back to the previous release if the newest fails for reasons unrelated to ROCm Doctor. | Steps 02, 03, 17 |
| Installation method and environment layout | `scripts/comfyui/install.sh`: a git clone with its own `.venv`, ROCm `torch` from `scripts/pytorch/install.sh`, then `torchvision` and `torchaudio` from the ROCm index, then `requirements.txt` constrained to those builds | Step 03 keeps the ROCm build, and `pip check` passes |
| Installation markers | `main.py`, `comfy/model_management.py`, and `requirements.txt`. The version comes from `comfyui_version.py`, then `pyproject.toml`. The revision is read from `.git` without running git. | Step 07 reports the version and commit |
| Server launch flags and data directory | `--listen 127.0.0.1 --port N --disable-all-custom-nodes` plus `--user-directory`, `--input-directory`, `--output-directory`, and `--temp-directory` in a temporary directory that is removed afterwards. The working directory, `TMPDIR`, and `XDG_CACHE_HOME` also point there. | Step 04 flag check, step 13 listing diff, steps 14 and 15 scratch contents |
| Timeouts | 60 s for the dependency probe, 90 s for device selection, 60 s for the computation, 180 s for server startup, and 10 s for a clean stop before SIGKILL | Durations in steps 05, 08, 09, 14, and 15. Choose about three times the slowest observed first-run time, rounded up. |
| Evidence of GPU selection from the server | The first `/system_stats` device has type `cuda` (PyTorch's label for HIP devices) and its name contains the PyTorch device name. Type `cpu` fails. Anything else is an ERROR. | Raw responses in steps 14 and 15 |

## Implementation

Implemented on the Mac on 2026-12-07, and not yet run on the droplet.

- `src/rocm_doctor/comfyui.py`: the installation check, the dependency, device and computation probes, and the server start, poll, and stop
- `src/rocm_doctor/comfyui_worker.py`: runs in ComfyUI's interpreter. It checks `requirements.txt` against installed distributions and imports `comfy.model_management` from a scratch directory.
- `tests/test_comfyui.py`: a fake installation with a fake `comfy.model_management`, a fake `main.py` that serves `/system_stats` with `http.server`, the fake `torch` from the PyTorch tests, and a fake `packaging`
- `TARGET_SPECS` gained a `requires` field. `--target comfyui` without `--target-path` and `--python` is a usage error (exit 2).

Findings: `pytorch.*` as in MVP-4, then `comfyui.installation`, `comfyui.dependencies`, `comfyui.coverage` (WARN only when something is unchecked, not required), and either `comfyui.functional` (SKIP without `--deep`) or `comfyui.device`, `comfyui.computation`, and `comfyui.server`. `--deep` sets `verification_level` to `functional-comfyui`. The JSON report has a `comfyui` section with `installation`, `dependencies`, `device`, `computation`, and `server`, including the end of the server log.

## Droplet session

`scripts/droplet/mvp5-session.sh [git-tag-or-commit]` is the scouting run and the live validation in one. It has not been run. It installs ComfyUI with `scripts/comfyui/install.sh` into `~/ComfyUI-rocm-doctor` (override with `COMFYUI_DIR`). It uses the given revision, or the newest upstream `v*` release tag, and records which one. Then it collects:

- the `main.py --help` output, with a present or missing line for each flag the doctor uses
- an import of `comfy.model_management` with an extra bogus argument, which shows whether the import parses arguments
- ROCm Doctor's core, default, and `--deep` runs, a repeat `--deep` run for timing, a hidden-GPU run and a bad-path run (both expected to fail), and a `--deep` run without network access
- a listing of the installation directory before and after the doctor runs, to show that nothing was written
- raw `/system_stats` responses and startup times with the GPU visible and hidden, for the test fixtures
- `pip freeze` and the ComfyUI commit

Logs and a `.tar.gz` go under `session-logs/`. Step 00 runs `scripts/comfyui/prepare.sh`, which installs `python3.12-venv`, `git`, `curl`, `util-linux`, and `iproute2` with `apt-get` and checks that `rocminfo` reports a GPU. It needs root or passwordless sudo. The agent running the session settles the delegated decisions above and records them in "Live validation".

## Out of scope

- Image generation, workflow submission, and model loading
- Custom-node execution
- Installing, updating, or configuring ComfyUI
- ComfyUI Desktop and other installation layouts
- Performance measurement

## Verification and definition of done

Cover invalid installation paths, missing dependencies, a CPU-only PyTorch environment, and a healthy HIP environment. For `--deep`, cover ComfyUI selecting the CPU, a failed computation, a server that crashes at startup, a server that never becomes ready, an unreadable status response, server-reported CPU fallback, cleanup after each failure, and success. Mac tests use fake installations, including a fake `main.py` that serves canned status responses. Include CLI integration coverage for path selection, `--deep`, and JSON. Record a live pass against a real ComfyUI installation on the AMD Developer Cloud MI300X droplet, including its revision, interpreter, ComfyUI's selected device, the computation result, and the server's reported devices.
