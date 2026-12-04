# ROCm Doctor roadmap

The current CLI version is **0.4.0**. The implemented milestones were validated on an AMD Instinct MI300X VF running Ubuntu. The [backlog](BACKLOG.md) collects unscheduled ideas.

| Milestone | Status | Version | Scope |
|---|---|---|---|
| [MVP-1](MVP-1.md) | Implemented | 0.1.0 | Core ROCm diagnostics |
| [MVP-2](MVP-2.md) | Implemented | 0.2.0 | `llama.cpp` executable and HIP device checks |
| [MVP-3](MVP-3.md) | Implemented | 0.3.0 | Opt-in `llama.cpp` inference and verified HIP offload with a local GGUF |
| [MVP-4](MVP-4.md) | Implemented | 0.4.0 | `pytorch` environment and HIP device checks with an optional GPU forward and backward probe |
| [MVP-5](MVP-5.md) | Planned next | TBD | ComfyUI installation, dependency, and GPU visibility diagnostics |
| [MVP-6](MVP-6.md) | Planned | TBD | Language-model LoRA and QLoRA fine-tuning smoke tests |
| [MVP-7](MVP-7.md) | Planned | TBD | Diffusers environment checks and an optional local GPU denoising step |

MVP-5, MVP-6, and MVP-7 each reuse MVP-4’s PyTorch checks. MVP-6 and MVP-7 can proceed independently of ComfyUI.
