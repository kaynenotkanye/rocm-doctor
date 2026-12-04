# MVP-2 — llama.cpp target diagnostics

Status: Implemented and hardware-validated | Version: v0.2.0 | Depends on MVP-1

## Objective

Validate that an installed llama.cpp build is configured to use the ROCm/HIP backend. This is the first software target because it is the developer's primary current use case. Preserve generic invocation unchanged.

```sh
rocm-doctor --target llama.cpp
rocm-doctor --target llama.cpp --target-path /opt/llama.cpp/build/bin
rocm-doctor --target llama.cpp --json
rocm-doctor --list-targets
```

`--target-path` is an explicit directory containing target executables; it takes precedence over PATH-based discovery. Do not silently select another installation if an explicit path is invalid. Support common source builds via explicit path without scanning the entire filesystem. No model file required for MVP-2.

## Features and acceptance criteria

| ID | Feature | Acceptance criteria |
|---|---|---|
| F-013 | Target registry | Register llama.cpp with stable canonical name and target-specific checks; core checks run first; invalid targets produce exit 2. No dynamic plugins. |
| F-014 | Executable discovery | Discover `llama-cli` and/or `llama-server` in explicit path or PATH; report resolved paths and absent tools. At least one usable executable is required; absence of the other is informational unless explicitly required later. |
| F-015 | Version evidence | Capture upstream version/build information where supported; unknown version does not fabricate a result. |
| F-016 | HIP backend validation | Verify runtime/build evidence of HIP/ROCm backend. Distinguish CPU-only, Vulkan-only and unknown builds; library presence alone is insufficient. Support static and dynamic backend layouts when evidence allows. |
| F-017 | Runtime dependency validation | Identify missing or conflicting libraries and backend loading failures from trustworthy evidence. Avoid executing arbitrary shell commands or using unsafe dependency inspection on untrusted binaries. |
| F-018 | Device visibility | Use a device enumeration mechanism supported by the installed llama.cpp version; confirm AMD HIP device visible to the target process. Do not confuse Vulkan device visibility with HIP. |
| F-019 | GPU architecture compatibility | Report demonstrated incompatibility or unknown support based on available build/device evidence; do not infer supported compiled architectures solely from detected hardware. |
| F-020 | Target remediation | Explain likely corrective steps, e.g. rebuild with upstream HIP option, correct runtime library resolution or choose correct executable path. Verify commands against tested upstream versions; never execute them automatically. |
| F-021 | Target CLI and reporting | List supported targets without hardware probes; include target identity and scoped findings in JSON; preserve core check IDs and exit semantics. |

## Diagnostic behavior

Execute core diagnostics first. Independent target discovery checks may still run on a broken core installation; checks requiring a functioning runtime must skip with a prerequisite reason. If both llama-cli and llama-server exist, report results separately when behavior differs. A partial pass must not imply that an untested or failed executable is ready. Prefer a supported target device-list command after verifying its availability; upstream CLI flags and backend output vary across versions. Apply timeouts and output bounds. Only execute installed target binaries as the current user; do not fetch binaries or start a listening server. Never pass shell-interpolated input.

## Example output (illustrative)

```text
$ rocm-doctor --target llama.cpp
[PASS] Core ROCm configuration and GPU enumeration
TARGET: llama.cpp
[PASS] llama-cli discovered
[PASS] llama-server discovered
[PASS] HIP backend identified
[PASS] AMD HIP device visible to llama-cli
[PASS] AMD HIP device visible to llama-server
Verdict: llama.cpp configuration and device visibility checks passed.
Model loading, GPU offloading and token generation have not been tested.
```

## Minimum test matrix

| Scenario | Expected behavior |
|---|---|
| Healthy HIP build | Target readiness at configuration/enumeration level; exit 0 |
| ROCm healthy, llama.cpp absent | FAIL; discovery guidance; exit 1 |
| CPU-only or Vulkan-only build | FAIL for ROCm/HIP target; explain distinction |
| HIP backend present but GPU not visible | FAIL if confirmed; ERROR if probe indeterminate |
| Missing shared library | FAIL when confirmed; evidence and remediation |
| Only llama-cli installed | Validate available executable; report missing server as informational |
| Both executables, one broken | Report per-executable results; do not claim both healthy |
| Custom path containing spaces | Correct direct execution; no shell expansion |
| Invalid explicit path | Clear failure; no fallback to unrelated PATH binary |
| Unsupported upstream probe syntax | Try only verified alternatives or report indeterminate; never false PASS |
| Core permission failure | Core FAIL; dependent target checks SKIP |
| Root and non-root runs | Preserve MVP-1 privilege policy |
| Generic invocation regression | No llama.cpp checks without target selection |

Test via fixtures plus actual HIP-enabled llama.cpp on AMD hardware. Record the llama.cpp build/revision and probe methods verified. Verify representative CPU-only and HIP builds, and Vulkan-only if available. Document unsupported layouts explicitly rather than promising universal detection.

## Out of scope

Model loading, actual layer offload, inference/token generation, benchmarks, automatic rebuilds, installation, server startup, other targets, Python environment management and user creation.

## Definition of done

F-013–F-021 and shared requirements satisfied. Generic CLI remains backward compatible. The tool reliably distinguishes a detected HIP-capable target from CPU-only or indeterminate configurations and explains common failures. The developer can execute it as root on an ephemeral DigitalOcean droplet after compiling llama.cpp. The MVP-1 hardware validation policy applies. A passing target run as root is sufficient for live validation. No claim of functional inference readiness beyond observed evidence.
