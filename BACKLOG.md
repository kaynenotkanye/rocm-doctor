# Future capabilities and exploratory backlog

Status: Unscheduled ideas

## Purpose

These ideas are unscheduled. The [roadmap](ROADMAP.md) lists the milestones with defined scope.

## 1. Standalone HIP functional verification

Move beyond installation and device enumeration to real computation. Possible `--deep` mode should explicitly opt into resource-consuming checks.

- Allocate and release device memory; test bounded host/device transfer and verify data integrity.
- Run a small deterministic HIP computation and compare results against a CPU reference with documented tolerances.
- Distinguish runtime initialization failure, allocation failure, kernel launch failure, synchronization failure and incorrect output.
- Consider prebuilt probe portability versus compiling a small kernel locally. Do not silently require hipcc on runtime-only installations.
- Handle multiple GPUs individually; report which device performed the operation.
- Bound runtime, VRAM, output and cleanup; report incomplete tests rather than implying success.
- Consider optional FP16/BF16 and matrix operations with capability-dependent expectations.

## 2. llama.cpp follow-ups

Consider distributing a tiny opt-in test model with verified license and integrity metadata after [MVP-3](MVP-3.md).

## 3. Additional targets

| Candidate | Possible diagnostic areas |
|---|---|
| Ollama | Scoped as [MVP-8](MVP-8.md). Moved out of the backlog, with open decisions pending. |
| Additional Stable Diffusion pipelines | Extend MVP-7 coverage to other pipeline classes, precision modes, and full image generation |
| vLLM | Scoped as [MVP-9](MVP-9.md). Moved out of the backlog, with open decisions pending. |
| Transformers | Backend dependencies, model loading, optional GPU inference |
| Other projects | Prioritize based on community demand, real hardware access and reproducible issues |

PyTorch is a useful foundation for downstream targets. The [Diffusers milestone](MVP-7.md) covers one Stable Diffusion pipeline. Additional pipelines need their own validation. Avoid conflating target selection with actual workload selection. Consider `--workload inference`, `--workload training` or similar only once a real need exists. Shared dependencies should reuse checks rather than duplicate them. Do not execute arbitrary custom nodes or remote model code by default.

## 4. Compatibility intelligence

Maintain source-attributed versioned compatibility data for ROCm, GPU architectures, OS/kernel combinations and target versions. Investigate differences between official support and empirically working configurations; neither implies universal correctness. Provide an explicit unknown state, offline snapshot date, and optional user-initiated update. Explore public compatibility matrices generated from real automated tests, with run metadata and reproducibility instructions. Avoid treating an untested combination as definitively broken.

## 5. Benchmarking (separate from correctness)

Possible opt-in `--benchmark` functionality: GPU memory bandwidth, small matrix operations, prompt processing speed, generation throughput, time to first token, peak VRAM, model loading time, energy use and tokens per dollar. Separate diagnostics from performance reporting. Record hardware, power limits, software versions, model hash, quantization, context, batch size and repetition counts. Compare ROCm against CUDA, Vulkan, Metal or CPU only where comparable measurement protocols exist. Consider a separate companion benchmark tool if scope grows. Do not require benchmarks to pass generic diagnostics.

## 6. Automation and build verification

Use the CLI in DigitalOcean provisioning, Packer golden images, Terraform workflows, Justfile recipes, container validation and CI/CD. Validate driver/runtime after launch on actual GPU hardware; do not assume image-builder hardware is identical to final droplets. Run checks under the workload identity when available. Future artifacts may include sanitized JSON reports, JUnit export, regression comparison and automated compatibility dashboards. Establish stable schemas and test fixtures before integrations proliferate.

## 7. Diagnostics and reporting improvements

- Optional sanitized support report for GitHub issues; local file only unless explicitly shared.
- More precise remediation catalog with source links and version-dependent instructions.
- Optional `--strict` for CI policy, individual check selection, target listing with descriptions, multiple targets and configurable timeouts.
- Detect containers, device passthrough, host/container runtime mismatches, cgroup restrictions and custom installation layouts.
- Explore kernel logs or system service diagnostics when accessible without escalation; unavailable optional logs should not block results.
- Consider runtime conflicts, mixed GPU vendors, multiple AMD GPUs, heterogeneous architecture support and device selection.
- Improve accessibility, terminal presentation, machine-readable evidence and schema migration policy.

## 8. Distribution and project governance

Explore static or minimally dependent Rust binary releases, checksums, signed artifacts, package distribution, release CI and reproducible builds. Determine naming and licensing after checking existing AMD and community projects; consider contributing reusable checks upstream instead of duplicating functionality. Keep target contributors' contract small and documented. Dynamic plugins, configuration files and third-party target packs are deferred until justified; evaluate trust and execution risks first. No telemetry by default.

## 9. User management and operational hardening (separate workstream)

Current droplets are throwaway root-based development machines. No user-management work is required before MVP-1 or MVP-2 development. Later, automate creation of a regular development user, GPU group/device permissions, cloud-init SSH access and provisioning separation. Validate using the intended execution identity; do not bake personal SSH keys into distributable images. Production service accounts should have only necessary permissions. ROCm Doctor must remain a diagnostic tool, not an account manager. MVP-1 and MVP-2 accept root for live hardware validation and allow fixture coverage of normal-user permissions.

## 10. Potential non-goals or separate projects

Automatic system repair, package installation, full observability, hosted dashboard, graphical UI, generic multi-vendor diagnostics and complex performance tuning should each require separate justification. In particular, automatic remediation would alter the central read-only trust contract and should not be added casually. A separate ROCm BVT or benchmark project may be preferable to an increasingly large doctor CLI.
