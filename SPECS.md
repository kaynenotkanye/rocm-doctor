# ROCm Doctor — Project Specification

Status: Proposed baseline | Scope: MVP-1 through MVP-7 | License: TBD

## 1. Mission

ROCm Doctor is a lightweight, extensible, read-only diagnostic CLI that determines whether an AMD ROCm environment is correctly installed and whether it is ready for a selected AI software target. It should reduce time to first successful GPU inference and make failures actionable for developers and automation systems.

The project is not a package manager, installer, system administrator, general-purpose benchmark suite, or replacement for AMD's existing tooling. It should complement existing ROCm utilities by orchestrating useful checks and reporting their results consistently.

## 2. Goals and scope

- Generic invocation answers: is ROCm installed, accessible, and able to enumerate GPUs in this execution environment?
- Target invocation answers: is the ROCm environment configured for a particular software stack, initially llama.cpp?
- Functional verification answers: can a specific computation, inference, or training operation execute on the AMD GPU?
- Support repeatable development and build verification on ephemeral DigitalOcean Ubuntu GPU droplets, with later portability to other environments.
- Provide useful human output, stable machine-readable output, and actionable remediation.
- Prefer small, independently releasable milestones. Follow the [roadmap](ROADMAP.md) for milestone status and release order.

## 3. Terminology

| Term | Meaning |
|---|---|
| Core | Generic ROCm diagnostic checks |
| Target | Software subject under examination, e.g. llama.cpp, PyTorch, ComfyUI |
| Workload | Actual computational activity, e.g. inference, image generation, training |
| Check | Individual diagnostic operation |
| Finding | Structured result of a check |
| Remediation | Suggested corrective action, never automatically executed |
| Functional verification | Execution of real GPU computation to validate behavior |
| Benchmark | Measurement of performance, distinct from correctness |

Use `--target`, not `--profile` or `--workload`, for selecting a software target. Reserve the latter terms for future purposes if needed. No aliases are required initially.

## 4. CLI contract

```sh
# Current core CLI (MVP-1)
rocm-doctor
rocm-doctor --json
rocm-doctor --verbose

# Target CLI
rocm-doctor --target llama.cpp
rocm-doctor --target llama.cpp --target-path /opt/llama.cpp/build/bin
rocm-doctor --list-targets
rocm-doctor --target pytorch --python /opt/ml/.venv/bin/python --deep
```

MVP-1 implements the generic invocation, `--json`, `--verbose`, `--help`, and `--version`. MVP-2 adds target selection, target path and target listing. A single target per invocation is sufficient initially. Unknown targets and invalid combinations must be rejected with usage guidance. `--list-targets`, help and version must not probe hardware. Target selection runs core checks first, then eligible target checks. MVP-3 adds opt-in llama.cpp inference with `--deep` and `--model`. MVP-4 adds the `pytorch` target with `--python` to select the workload interpreter and `--deep` for a forward and backward pass. Further options such as `--benchmark`, `--strict` and report export are provisional.

### Output and exit status

Human-readable output includes environment summary, grouped results, evidence, remediation, counts and a qualified readiness verdict. JSON mode writes one valid JSON document to stdout; incidental logs go to stderr. No ANSI escapes in JSON. Human output should avoid color when not attached to a terminal and respect NO_COLOR.

| Status | Meaning |
|---|---|
| PASS | The stated requirement was demonstrated |
| WARN | Potential problem or limitation, not a required-check failure |
| FAIL | A required condition is demonstrably unmet |
| SKIP | Check is inapplicable, disabled, or blocked by a prerequisite; reason required |
| ERROR | Diagnostic could not be executed or interpreted reliably |

Exit codes: 0 = required checks passed, no diagnostic errors; 1 = required check failed; 2 = invalid CLI arguments; 3 = diagnostic execution error or required coverage indeterminate. Precedence: usage errors before execution; during execution 3 takes precedence over 1, which takes precedence over 0. A required check skipped due to an upstream FAIL does not independently cause exit 3; otherwise unresolved required checks prevent exit 0. Warnings and optional skips alone do not fail the run.

The following example illustrates the structure of a schema version 1 report.

```json
{
  "schema_version": 1,
  "tool_version": "0.1.0",
  "target": null,
  "execution": {"effective_uid": 0, "permission_scope": "root"},
  "environment": {"os": "Ubuntu", "kernel": "example", "rocm_version": null, "gpus": []},
  "findings": [
    {"id": "core.runtime.enumeration", "scope": "core", "status": "PASS", "required": true,
     "message": "AMD GPU agent enumerated", "evidence": [], "remediation": [], "duration_ms": 42}
  ],
  "summary": {"pass": 1, "warn": 0, "fail": 0, "skip": 0, "error": 0},
  "verification_level": "configuration-and-enumeration",
  "verdict": "ready",
  "exit_code": 0
}
```

Illustrative only; no implied actual test result. Stable IDs must not depend on display text. Represent unavailable values explicitly; never invent hardware or version data. Findings should identify the failing condition and evidence, with conditional remediation where possible. Verdict `ready` always refers only to the stated verification level and current user, not guaranteed inference success.

## 5. Architecture and implementation principles

Implement the CLI in Python 3.12 or newer using the standard library. See PACKAGING.md for wheel and zipapp distribution. Linux/Ubuntu is the initial platform; exact supported Ubuntu and ROCm versions should be declared and tested rather than assumed. DigitalOcean is a reference environment, not a hard dependency.

```text
CLI / orchestration
  -> environment discovery and shared execution context
  -> core check registry
  -> optional target registry
  -> dependency-aware diagnostic runner
  -> structured findings
  -> terminal / JSON renderers and exit code
```

Suggested source modules: `core/`, `checks/`, `targets/`, `reporting/`, `execution/`, `cli.py`. Add the smallest target abstraction needed for MVP-2; do not build a dynamic plugin system prematurely. Core checks must remain reusable and not depend on llama.cpp. Checks should declare prerequisites, stable IDs and required/optional applicability. Collect shared facts once where practical. Inject command execution and filesystem access for deterministic unit tests. Use bounded subprocess execution, explicit arguments (no shell interpolation), controlled output sizes, and meaningful handling of missing tools and malformed output.

## 6. Security and operational requirements

- NFR-001: Run under either root or a normal user; never require root or sudo membership.
- NFR-002: Never invoke sudo, change users, install packages, change device permissions, modify system configuration, or automatically execute remediation.
- NFR-003: Root execution is supported and informational, not a failure. Clearly state that non-root GPU access is not validated when effective UID is zero.
- NFR-004: Test the effective permissions of the executing identity, rather than inferring access solely from `render`/`video` group membership. Group membership is explanatory evidence only.
- NFR-005: Default diagnostics are read-only with respect to persistent configuration; runtime initialization and transient device access are permitted. No automatic downloads, network calls, telemetry or persistent model caches.
- NFR-006: Optional or inaccessible resources (e.g. restricted kernel logs) must not be treated as mandatory; do not escalate privileges to inspect them.
- NFR-007: Avoid exposing secrets, environment dumps, private paths or unrelated configuration unnecessarily. Reports must be local by default.
- NFR-008: Core validation requires only Python 3.12+ and the standard library on the Python side. Model files and a GPU compiler are optional. Optional development components may be checked separately.
- NFR-009: No hardcoded assumptions about install prefixes, GPU models, device numbering, package source or cloud provider.
- NFR-010: Avoid claiming official support when compatibility evidence is missing. Distinguish unsupported, unknown and known-supported combinations; preserve source/version of any offline compatibility data.
- NFR-011: GPU detection must distinguish AMD GPU agents from CPU agents. Multiple GPUs and partial availability must be represented explicitly.
- NFR-012: All subprocesses must have bounded execution and failures must be reported without panicking.

### Current development environment

The developer uses short-lived DigitalOcean Ubuntu droplets, often created and destroyed several times daily. Root is acceptable for this immediate development workflow; user creation and SSH hardening are deferred. Do not introduce a user-management prerequisite. A live run as root (effective UID 0) on a GPU-enabled host satisfies the hardware validation requirement when the required checks pass. Cover normal-user behavior and denied GPU access with fixtures or additional live runs. Production deployment security and creation of non-root users are separate operational concerns.

## 7. Verification boundaries

Configuration and enumeration are not proof of GPU computation correctness. A detected GPU is not necessarily supported by a particular ROCm version; a visible HIP device is not evidence of successful model offload. A working llama.cpp executable may be CPU-only or use Vulkan instead of HIP. Report these distinctions rather than presenting an unconditional healthy status. An optional compiler or utility missing from PATH is not automatically evidence of a broken runtime.

## 8. Acceptance strategy

The [roadmap](ROADMAP.md) links to each milestone’s feature IDs and acceptance criteria. Keep feature specifications and their tests together as development proceeds. Treat requirements, CLI semantics, diagnostic fixtures and acceptance tests as durable artifacts, independent of any generated implementation. Changes to the shared contract should update affected milestone specifications. Do not claim features implemented until tested. Use a Justfile for developer workflows if implemented. No license choice is assumed.

## 9. Reference sources to verify during implementation

- AMD ROCm Linux installation documentation: https://rocm.docs.amd.com/projects/install-on-linux/en/latest/
- AMD ROCm documentation and compatibility resources: https://rocm.docs.amd.com/
- AMD ROCm CLI repository (evaluate overlap/reuse before implementation): https://github.com/ROCm/rocm-cli
- llama.cpp upstream: https://github.com/ggml-org/llama.cpp

These are reference starting points, not a claim that specific versions or current command flags have been verified in this specification. Pin tested versions and review upstream changes during implementation.
