# ROCm Doctor

ROCm Doctor checks ROCm configuration on Linux and reports whether HIP can see your AMD GPU. It uses standard Linux and ROCm interfaces, so it should also work on workstations, on-premises servers, and cloud instances with ROCm-compatible AMD GPUs.

The tool was developed for Ubuntu GPU droplets in the **AMD Developer Cloud (powered by DigitalOcean)**. The [validation record](#validation-on-the-development-server) covers an Ubuntu droplet with an AMD Instinct MI300X. Compatibility on other configurations is unverified.

The tool requires Python 3.12+ and uses only the standard library. **Checks run offline:** you can run them on a droplet with no internet connection. The CLI inspects local files and devices, checks whether it can load the local HIP runtime, and writes the report to standard output. It makes no network requests, downloads, or telemetry uploads during a check. Obtaining Python, ROCm, or the tool itself may require internet access during setup.

Version 0.1.0 implements the core diagnostics. See the [roadmap](ROADMAP.md) for planned targets and the [project specification](SPECS.md) for the reporting contract.

## Quick start

From the project root (the directory containing `pyproject.toml`), run the checks as the same user who runs your GPU workload. Device permissions are checked for that user.

```sh
PYTHONPATH=src python3 -m rocm_doctor
PYTHONPATH=src python3 -m rocm_doctor --verbose
PYTHONPATH=src python3 -m rocm_doctor --json
```

To install the CLI on Ubuntu, create a virtual environment from the project root and run the installed command.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/rocm-doctor --verbose
```

Alternatively, run `just zipapp` and invoke `./dist/rocm-doctor`. Use `just test` for the fixture and CLI suite. With the Python build frontend installed, `just build` produces a wheel and source distribution.

## What the report covers

The CLI inspects the visible PCI inventory, AMDGPU driver links, KFD topology, VRAM counters and device nodes. It attempts a read/write open under the caller's identity. A separate, time-limited Python process loads the HIP runtime. When prerequisites pass, HIP device PCI addresses are matched against accessible GPUs. Runtime discovery checks the dynamic loader, ROCM_PATH, HIP_PATH, tool locations on PATH and conventional ROCm prefixes. An absent HIP compiler is informational.

Exit codes are 0 for passed required checks, 1 for a confirmed unmet requirement, 2 for invalid arguments and 3 for indeterminate coverage or diagnostic errors. JSON schema version 1 includes evidence, remediation, timings and counts. Official compatibility is unknown without a versioned matrix. The verification level covers configuration and enumeration only.

## Validation on the development server

Tested on 2026-12-03 with Python 3.12.3, Ubuntu 24.04.5 LTS x86_64, kernel `6.8.0-147-generic` and ROCm prefix version `10.0.0`. HIP enumerated one AMD Instinct MI300X VF at `0000:83:00.0` (PCI ID `1002:74b5`). Sysfs reported the `amdgpu` driver, `gfx942` and 205822885888 bytes of VRAM.

| Execution identity and device visibility | Observed result | Exit |
|---|---|---|
| Root on host | Opened KFD and renderD129, loaded HIP and enumerated the GPU | 0 |
| UID 65534 with supplementary render group | Opened both nodes and enumerated the GPU | 0 |
| UID 65534 without supplementary groups | Permission denied on both nodes, enumeration skipped | 1 |
| Root in the earlier restricted session | Both device nodes missing, enumeration skipped | 1 |

The non-root checks used temporary process credentials. Healthy runs recorded seven passes and one warning for unknown official compatibility. GPU computation and inference are outside MVP-1.
