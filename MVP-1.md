# MVP-1 — Generic ROCm diagnostics

Status: Implemented and hardware-validated | Version: v0.1.0

See the [validation record](README.md#validation-on-the-development-server) for the tested environment and outcomes.

## Objective

Provide a standalone Python 3.12+ CLI that identifies whether ROCm is installed and configured correctly for the current execution identity, without requiring an AI framework, model or target. Follow SPECS.md for shared terminology, security and result contracts.

```sh
rocm-doctor
rocm-doctor --json
rocm-doctor --verbose
```

## Features and acceptance criteria

| ID | Feature | Acceptance criteria |
|---|---|---|
| F-001 | OS and kernel detection | Report distro, release, architecture and kernel. Handle missing or malformed metadata; clearly identify untested platforms. |
| F-002 | AMD GPU detection | Discover AMD GPU devices through available Linux interfaces; do not count CPU agents as GPUs; distinguish absence from inability to inspect. |
| F-003 | GPU properties | Report each available GPU name, architecture/GFX target and VRAM where discoverable; label unknown values; do not conflate shared and dedicated memory. |
| F-004 | Driver validation | Inspect AMDGPU driver binding and relevant device nodes; do not assume a loaded module alone means the GPU works; support built-in drivers and report container limitations. |
| F-005 | GPU access | Check current effective identity and applicable `/dev/kfd` and render nodes; report permission failures with evidence. Group membership alone is not proof of access. Root is informational. |
| F-006 | ROCm discovery | Discover installation prefixes, package/runtime version evidence and available utilities; distinguish runtime-only, development and absent installations; tolerate custom prefixes. |
| F-007 | Environment | Inspect relevant PATH and library resolution evidence; do not require redundant environment variables when discovery succeeds. Identify conflicting installations or missing expected tools where justified. |
| F-008 | Runtime libraries | Verify required runtime libraries can be resolved/loaded by the diagnostic method; distinguish missing dependency from optional development package. |
| F-009 | GPU enumeration | Use a verified ROCm/HIP enumeration method to confirm at least one AMD GPU is visible; distinguish failed initialization, zero devices, CPU-only agents and missing probe tooling. If using rocminfo alone, label the result HSA enumeration, not verified HIP execution. |
| F-010 | Compatibility | Report known incompatibilities when supported by versioned evidence; unknown compatibility is a warning, not invented support. Offline data is optional and must be source/version labeled. |
| F-011 | Remediation | Provide concise evidence-based guidance for common failures, e.g. missing runtime, inaccessible device, missing driver. Never execute suggested commands. |
| F-012 | CLI/reporting | Implement help, version, verbose and JSON; stable IDs, statuses, summary, exit codes, bounded execution, and no unexpected output on JSON stdout. |

## Example terminal output (illustrative)

```text
$ rocm-doctor
ROCm Doctor v0.1.0
OS: Ubuntu 24.04 LTS
GPU: AMD Instinct MI300X (gfx942)
[INFO] Executing as root (UID 0); non-root GPU access not validated.
[PASS] AMD GPU detected
[PASS] AMDGPU driver bound
[PASS] GPU device access for current user
[PASS] ROCm runtime detected
[PASS] Runtime library resolution
[PASS] AMD GPU enumeration
[WARN] Official compatibility not verified (offline data unavailable)
Verdict: Configuration and enumeration checks passed.
GPU computation and application inference have not been tested.
```

## Minimum test matrix

| Scenario | Expected behavior |
|---|---|
| Healthy root GPU droplet | Required checks pass; root notice; exit 0 |
| Healthy normal user, no sudo membership | Required checks pass; exit 0 |
| Normal user with denied GPU access | FAIL with remediation; blocked checks SKIP; exit 1 if no independent ERROR |
| AMD GPU absent | Clearly report absent GPU; exit 1 if absence confirmed |
| GPU present, ROCm absent | Required runtime check FAIL; exit 1 |
| Runtime-only install without hipcc | No false failure solely due to absent compiler |
| Custom ROCm prefix | Discover supported path or clearly report inability to verify |
| CPU agents only | Not a successful AMD GPU enumeration |
| Multiple GPUs | Report per-device results, partial failures and scope explicitly |
| Missing optional diagnostic tool | WARN/SKIP when equivalent evidence exists or check is optional |
| Required probe unavailable or malformed | ERROR/indeterminate; exit 3 unless condition already conclusively established |
| Hung command | Bounded timeout; structured ERROR; no crash |
| Invalid CLI option | Exit 2; no hardware probes |
| Offline execution | No network requirement; unknown compatibility accurately labeled |
| JSON mode | Parseable schema, accurate counts and exit code, no ANSI or stray stdout |

Use unit tests with fixture outputs and mocked filesystem/command execution; include CLI integration tests. Before release, record a passing run on actual ROCm hardware. Running directly as root (effective UID 0) is sufficient. Normal-user access and denial scenarios may use fixtures. Record the execution identity, Python version, OS, kernel, GPU and ROCm version.

## Out of scope

Application targets, inference, GPU kernel correctness, model downloads, benchmarks, automatic remediation, user creation, package installation, dynamic plugins, Windows/macOS native support, production hardening, web UI and telemetry.

## Definition of done

All F-001–F-012 acceptance criteria and shared non-functional requirements satisfied; real hardware validation recorded; current-user access and permission-denial scenarios covered; failure fixtures reproducible; usage documented. The verdict must never imply inference was tested. A developer can use this milestone alone immediately after provisioning a droplet.
