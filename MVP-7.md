# MVP-7 — Hugging Face Diffusers on ROCm

Planned target. Depends on the Python environment and HIP device checks in [MVP-4](MVP-4.md).

## Objective

Check whether a selected Python environment can run a diffusion model on an AMD GPU. The default invocation inspects the environment. An optional functional probe exercises one documented Stable Diffusion text-to-image pipeline with a caller-provided local model.

## Proposed CLI

```sh
rocm-doctor --target diffusers --python /opt/images/.venv/bin/python
rocm-doctor --target diffusers --python /opt/images/.venv/bin/python --deep --model /models/bk-sdm-v2-tiny --json
```

Use the MVP-4 interpreter selection rules. Require a local pipeline directory for the deep probe. Document the supported pipeline class, model layout, and tested package versions with the release.

## Reference model

The reference model for validation is [`nota-ai/bk-sdm-v2-tiny`](https://huggingface.co/nota-ai/bk-sdm-v2-tiny), chosen on 2026-12-04. It is a distilled (compressed) Stable Diffusion model. Its model card says it was obtained by compressing Stable Diffusion v2.1-base. It is not gated, so downloading it needs no account or token. Its license is CreativeML OpenRAIL-M, an open license with use-based restrictions.

- **Pipeline:** `model_index.json` declares `StableDiffusionPipeline` with `UNet2DConditionModel`, `AutoencoderKL`, `CLIPTextModel`, `CLIPTokenizer`, and `PNDMScheduler`. It ships no safety checker (`requires_safety_checker` is false).
- **Weights:** only the fp16 safetensors files are needed, about 1.5 GB in total. The repository also has full-precision copies and pickle-based `.bin` files, which are not needed and are not to be loaded.

| File | Bytes | SHA-256 |
|---|---|---|
| `unet/diffusion_pytorch_model.fp16.safetensors` | 653,694,536 | `23a70270f3ee099bd42647944a2c9ad5e4eecc09eb4b9e193b0fac8898389591` |
| `text_encoder/model.fp16.safetensors` | 680,821,096 | `681c555376658c81dc273f2d737a2aeb23ddb6d1d8e5b3a7064636d359a22668` |
| `vae/diffusion_pytorch_model.fp16.safetensors` | 167,335,350 | `c8b011e5a18c53888d51a81aa28223ddec87b450c14dc9650d9c3ebbcd17624e` |

- **Revision:** pin the repository revision. The revision seen on 2026-12-04 was `68277af553777858cd47e133f92e4db47321bc74`. Re-check it when staging. The small configuration and tokenizer files (`model_index.json`, the `config.json` files, `scheduler/`, `tokenizer/`, and `feature_extractor/`) are also needed and should be fetched at the same revision.
- **Staging:** the doctor never downloads models. Stage this one once and verify the checksums, as `scripts/models/fetch-qwen.sh` does for MVP-6.5.
- **Other models:** users may pass any other local Stable Diffusion pipeline through `--model`. Only the reference model is validated.
- **Probe scope:** the deep probe runs one denoising step to prove the GPU path works. It does not generate a full image or judge image quality, so a distilled model is enough.

## Acceptance criteria

| ID | Feature | Acceptance criteria |
|---|---|---|
| F-036 | Environment | Reuse the PyTorch HIP checks. Report the selected interpreter, Diffusers version, and import results for the supported pipeline class. Distinguish an absent package from a broken dependency. Default checks run without model weights. |
| F-037 | Local pipeline | In deep mode, validate the local model layout and load the supported pipeline offline. Identify missing components and unsupported pipeline classes. Load local safetensors weights and use installed pipeline code without executing model-supplied Python. |
| F-038 | Denoising on HIP | Run a bounded single denoising step with fixed inputs. Confirm that the denoiser executes on the selected AMD GPU and that its output has the expected shape and finite values. Report CPU fallback, insufficient memory, timeouts, and indeterminate device evidence distinctly. |
| F-039 | Reporting | Expose environment, model loading, and denoising as separate findings in terminal and JSON output. Record device, precision, and pipeline class. Limit the functional verdict to the step actually exercised. |

## Open decisions

All of these are unsettled and left for the maintainer to decide. The reference model, the single-step scope, and the safetensors-only rule are settled.

- **Environment layout.** Install Diffusers into `.venv-pytorch` on top of PyTorch, as PEFT is, or use a separate environment. Transformers is already in `.venv-pytorch` from MVP-6, and Diffusers needs it for the text encoder.
- **Diffusers version** to pin for validation.
- **Model staging.** A fetch script like `scripts/models/fetch-qwen.sh` that downloads only the needed files at the pinned revision and verifies checksums, and where to store the model.
- **Supported pipeline classes.** Accept only `StableDiffusionPipeline`, which the reference model uses, or others as well.
- **What the single step includes.** Only the UNet with prepared inputs, or the text encoder first as well.
- **Precision.** fp16 (the format of the reference weights), bf16, or fp32.
- **Step inputs.** Resolution (the model is designed for 512×512, and a smaller size is faster), the fixed prompt, and the timestep.
- **Device evidence.** Placement checks only, or also recording that the UNet layers ran on the GPU, as the MVP-6.5 QLoRA probe does.
- **Weight variants.** Require the fp16 safetensors files, or also accept full-precision safetensors.
- **Timeouts and memory limits.** Best settled from droplet measurements.
- **GPU selection on multi-GPU hosts.** The other targets use the first visible HIP device.

## Verification and definition of done

Include unit fixtures and CLI end-to-end coverage for a working environment, missing dependencies, CPU-only PyTorch, an incomplete local model, CPU fallback, non-finite output, and a timeout. Record a live AMD Linux run with the GPU, ROCm and library versions, local model identity, and device evidence from the denoising step. Full image generation and image LoRA training are possible follow-ups.
