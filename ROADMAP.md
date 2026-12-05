# ROCm Doctor roadmap

The current CLI version is **0.4.0**. Live validations use an AMD Instinct MI300X VF running Ubuntu. The [backlog](BACKLOG.md) collects unscheduled ideas.

| Milestone | Status | Version | Scope |
|---|---|---|---|
| [MVP-1](MVP-1.md) | Implemented | 0.1.0 | Core ROCm diagnostics |
| [MVP-2](MVP-2.md) | Implemented | 0.2.0 | `llama.cpp` executable and HIP device checks |
| [MVP-3](MVP-3.md) | Implemented | 0.3.0 | Opt-in `llama.cpp` inference and verified HIP offload with a local GGUF |
| [MVP-4](MVP-4.md) | Implemented | 0.4.0 | `pytorch` environment and HIP device checks with an optional GPU forward and backward probe |
| [MVP-5](MVP-5.md) | Deferred | TBD | ComfyUI installation, dependency, and GPU visibility diagnostics |
| [MVP-6](MVP-6.md) | Implemented and validated | TBD | Language-model LoRA fine-tuning smoke test |
| [MVP-6.5](MVP-6.5.md) | Implemented and validated | TBD | Language-model QLoRA fine-tuning smoke test (4-bit base model) |
| [MVP-7](MVP-7.md) | Implemented, live validation pending | TBD | Diffusers environment checks and an optional local GPU denoising step |
| [MVP-8](MVP-8.md) | Planned | TBD | Ollama installation, local service, and GPU offload checks with an optional short generation |
| [MVP-9](MVP-9.md) | Planned | TBD | vLLM environment and ROCm platform checks with an optional offline generation on the GPU |

MVP-5, MVP-6, MVP-6.5, and MVP-7 each reuse MVP-4’s PyTorch checks.

**MVP-5 is deferred.** Milestone numbers are identities, not a release order, so nothing is renumbered. No other milestone depends on MVP-5, so deferring it blocks nothing. MVP-6, MVP-6.5, and MVP-7 depend only on MVP-4. MVP-6.5 also depends on MVP-6 and adds the QLoRA slice. Work on the remaining milestones can proceed without ComfyUI.

MVP-8 (Ollama) depends only on the core checks. It does not reuse the PyTorch checks. Its scope is defined, and its open decisions remain unsettled.

MVP-9 (vLLM) depends on MVP-4 and reuses its PyTorch checks. It likely needs its own Python environment. Its scope is defined, and its open decisions remain unsettled.
