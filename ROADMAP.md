# ROCm Doctor roadmap

The current CLI version is **1.0.0**. Live validations use an AMD Instinct MI300X VF running Ubuntu. The [backlog](BACKLOG.md) collects unscheduled ideas.

| Milestone | Status | Version | Scope |
|---|---|---|---|
| [MVP-1](MVP-1.md) | Implemented | 0.1.0 | Core ROCm diagnostics |
| [MVP-2](MVP-2.md) | Implemented | 0.2.0 | `llama.cpp` executable and HIP device checks |
| [MVP-3](MVP-3.md) | Implemented | 0.3.0 | Opt-in `llama.cpp` inference and verified HIP offload with a local GGUF |
| [MVP-4](MVP-4.md) | Implemented | 0.4.0 | `pytorch` environment and HIP device checks with an optional GPU forward and backward probe |
| [MVP-5](MVP-5.md) | Validated on MI300X | 1.0.0 | ComfyUI installation, dependency, and GPU visibility diagnostics, with an opt-in check of ComfyUI's device selection and server startup |
| [MVP-6](MVP-6.md) | Implemented and validated | TBD | Language-model LoRA fine-tuning smoke test |
| [MVP-6.5](MVP-6.5.md) | Implemented and validated | TBD | Language-model QLoRA fine-tuning smoke test (4-bit base model) |
| [MVP-7](MVP-7.md) | Validated on MI300X | TBD | Diffusers environment checks and an optional local GPU denoising step |
| [MVP-8](MVP-8.md) | Validated on MI300X | TBD | Ollama installation, local service, and GPU offload checks with an optional short generation |
| [MVP-9](MVP-9.md) | Validated on MI300X | 0.5.0 | vLLM environment and ROCm platform checks with an optional offline generation on the GPU |

## Release milestones

- **0.5.0** introduced vLLM support. The MI300X run verified ROCm platform detection and offline GPU token generation. [MVP-9 validation](MVP-9.md#live-validation)
- **1.0.0** adds ComfyUI alongside vLLM. The MI300X run verified ComfyUI `v0.47.3` installation, dependencies, device selection, GPU computation, and headless server startup. [MVP-5 validation](MVP-5.md#live-validation)

## Milestone dependencies

MVP-5, MVP-6, MVP-6.5, and MVP-7 each reuse MVP-4’s PyTorch checks.

MVP-6.5 also depends on MVP-6 and adds the QLoRA slice. ComfyUI and vLLM can be developed independently.

MVP-8 (Ollama) depends only on the core checks. It does not reuse the PyTorch checks. The tested release and probe decisions are recorded in MVP-8.md.

MVP-9 (vLLM) depends on MVP-4 and reuses its PyTorch checks. The tested standalone Python environment and open decisions are recorded in MVP-9.md.
