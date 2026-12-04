# MVP-3 — llama.cpp inference and HIP offload

Implemented in v0.3.0 after [MVP-2](MVP-2.md).

## Objective

Answer whether this llama.cpp executable can load the user's local GGUF, offload layers to the AMD GPU through HIP, and generate a token. Use the executable and backend identified by MVP-2. Keep ordinary target checks model-free.

## Proposed invocation

```sh
rocm-doctor --target llama.cpp --target-path /opt/llama.cpp/build/bin --deep --model /models/test.gguf
```

## Acceptance criteria

| ID | Feature | Acceptance criteria |
|---|---|---|
| F-033 | Local inference probe | Require an explicit local GGUF for the deep check. Run a supported llama-cli directly with a fixed prompt, small context, token limit, timeout, and bounded output. Use offline operation and avoid starting a server. Report the executable, build revision, and device exercised. |
| F-034 | Evidence of HIP offload | Report observed layer placement on an identified AMD HIP device. Distinguish partial offload, full offload, CPU-only execution, and inconclusive evidence. A requested GPU-layer count alone cannot establish placement. |
| F-035 | Generation and verdict | Report model load, offload, and token generation separately in human and JSON output. Require successful completion, observed HIP offload of at least one layer, and at least one generated token for a functional pass. Exclude echoed prompt text from generation evidence. Preserve shared exits and prerequisite handling. |

## Verification and definition of done

Cover a missing or unreadable model, a server-only installation, insufficient VRAM, CPU fallback, partial offload, ambiguous backend output, zero generated tokens, and a timeout. A server-only installation with no supported probe yields an indeterminate functional verdict. Unit fixtures and CLI end-to-end tests should exercise success and failure, including an ordinary target run without a model. Record a live pass on AMD Linux with the llama.cpp revision, GGUF identity, ROCm version, GPU, and observed offload evidence. Token content may vary across runs.

## Live validation

On 2026-12-04 the deep CLI check passed as root on Ubuntu 24.04, ROCm 10.0.0, AMD Instinct MI300X VF (gfx942). The v1.1.0 llama-cli (commit `1715275`) loaded the two-shard `Qwen_Qwen3.5-122B-A10B-Q4_K_M` GGUF from /models. Its final load diagnostics recorded 50 distinct layer assignments to ROCm0 and 50/50 layers offloaded. The completion evaluation reported four generated tokens. The CLI exited 0. Other revisions with different diagnostic formats may yield an indeterminate result.
