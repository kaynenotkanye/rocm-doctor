# MVP-7 — Hugging Face Diffusers on ROCm

Implemented with Mac fixture coverage and validated on the MI300X on 2026-12-05. Depends on the Python environment and HIP device checks in [MVP-4](MVP-4.md).

## Objective

Check whether a selected Python environment can run a diffusion model on an AMD GPU. The default invocation inspects the environment. An optional functional probe exercises one documented Stable Diffusion text-to-image pipeline with a caller-provided local model.

## CLI

```sh
rocm-doctor --target diffusers --python /opt/images/.venv/bin/python
rocm-doctor --target diffusers --python /opt/images/.venv/bin/python --deep --model /models/bk-sdm-v2-tiny --json
```

The default invocation uses MVP-4's interpreter selection rules and checks the Diffusers version and Stable Diffusion pipeline import without model files. The deep invocation requires a local pipeline directory. It reports model layout, pipeline loading, and the GPU result separately.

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
- **Staging:** run `scripts/models/fetch-bk-sdm.sh /models/bk-sdm-v2-tiny`. Models on the droplet live under `/models/`. It fetches the pinned configuration and fp16 safetensors files, verifies SHA-256 for each file, and reuses files that already match. The doctor never downloads models.
- **Other models:** the probe accepts local `StableDiffusionPipeline` models with the reference component classes and fp16 safetensors files. Hardware validation uses the reference model.
- **Probe scope:** the probe loads the pipeline offline and runs one UNet forward pass, the part of a denoising step that predicts noise. The functional verdict covers that computation and its output shape, finiteness, and device placement.

## Droplet setup helpers

Diffusers shares `.venv-pytorch` with PyTorch and PEFT. On the Ubuntu GPU Droplet, create or reuse it with `scripts/pytorch/install.sh`, then add Diffusers at the release you want to validate.

```sh
scripts/diffusers/install.sh .venv-pytorch 0.43.0
```

The installer adds Diffusers and Transformers while constraining PyTorch to the installed version. It checks that the Stable Diffusion pipeline imports and that PyTorch can see the GPU. Stage the model separately when ready to validate the deep probe.

`scripts/diffusers/measure.sh /models/bk-sdm-v2-tiny .venv-pytorch` collects measurements for the open decisions, independently of ROCm Doctor. It runs the UNet pass in fp16, bf16, and fp32 at the model's latent size and at half of it, and records times and peak GPU memory. It also runs the UNet with random inputs at the last training timestep, with forward hooks that record where each layer ran, and as a full step: text encoder, UNet, and one scheduler step.

### Session script

`scripts/droplet/mvp7-session.sh [MODEL_DIR]` bundles the whole validation into one run. It records system identity, installs PyTorch and Diffusers, stages the model, and runs ROCm Doctor: core, environment, and the deep probe twice, so first-run costs show. It then checks two expected failures (a missing model directory and no visible GPU), reruns the MVP-6 LoRA probe because the environment is shared, and runs `measure.sh` and `pip freeze`. Logs and a `.tar.gz` go under `session-logs/`. Steps keep going after a failure. `DIFFUSERS_VERSION` pins Diffusers. Without it, the latest PyPI release is used and recorded. `VENV_DIR` overrides the environment (default `.venv-pytorch`), and the model defaults to `/models/bk-sdm-v2-tiny`, so `/models` must be writable. The Mac tests use stubbed steps. The live run and its setup prerequisite are recorded below.

## Acceptance criteria

| ID | Feature | Acceptance criteria |
|---|---|---|
| F-036 | Environment | Reuse the PyTorch HIP checks. Report the selected interpreter, Diffusers version, and import results for the supported pipeline class. Distinguish an absent package from a broken dependency. Default checks run without model weights. |
| F-037 | Local pipeline | In deep mode, validate the local model layout and load the supported pipeline offline. Identify missing components and unsupported pipeline classes. Load local safetensors weights and use installed pipeline code without executing model-supplied Python. |
| F-038 | Denoising on HIP | Run a bounded single denoising step with fixed inputs. Confirm that the denoiser executes on the selected AMD GPU and that its output has the expected shape and finite values. Report CPU fallback, insufficient memory, timeouts, and indeterminate device evidence distinctly. |
| F-039 | Reporting | Expose environment, model loading, and denoising as separate findings in terminal and JSON output. Record device, precision, and pipeline class. Limit the functional verdict to the step actually exercised. |

## Settled decisions

Settled by the maintainer on 2026-12-05, in addition to the reference model, the single-step scope, and the safetensors-only rule.

| Decision | Choice |
|---|---|
| Environment layout | Install Diffusers into the shared `.venv-pytorch`, on top of PyTorch and alongside PEFT |
| Diffusers version | Validate with the latest release, then pin the version that passed in the install instructions and validation record |
| Model storage | `/models/` on the droplet, so the reference model lives at `/models/bk-sdm-v2-tiny` |
| Pipeline classes | `StableDiffusionPipeline` only, with the reference component classes and no safety checker or image encoder |
| Weight variants | fp16 safetensors files only |
| GPU selection | The first visible HIP device only, as the other targets do |

## Open decisions

These are unsettled and left for the maintainer to decide from the droplet measurements that `scripts/diffusers/measure.sh` collects. The code uses the provisional choices below, marked `PROVISIONAL`.

| Decision | Provisional implementation | Measurement that informs it |
|---|---|---|
| What the single step includes | The UNet only, with prepared inputs | `full-step` (text encoder, UNet, and one scheduler step) compared with the UNet-only passes |
| Precision | fp16, the format of the reference weights | `float16-*`, `bfloat16-*`, and `float32-*` |
| Step inputs | Zero-valued latents at the model's latent size (512×512 pixels), zero-valued conditioning, and timestep 0 | `*-512px` against `*-256px`, and `inputs` (seeded random latents and conditioning at the last training timestep) |
| Device evidence | Compare the inputs, one UNet parameter, and the output to the selected device, and synchronize before checking finiteness | `layers` (forward hooks on every leaf layer, and their extra time) |
| Timeouts and memory limits | 60 seconds for the environment subprocess, and 180 seconds for model loading and denoising together | The times of `08-doctor-diffusers-deep` and `09-doctor-deep-repeat`, and peak GPU memory in `measure.sh` |

## Verification and definition of done

Include unit fixtures and CLI end-to-end coverage for a working environment, missing dependencies, CPU-only PyTorch, an incomplete local model, CPU fallback, non-finite output, and a timeout. Record a live AMD Linux run with the GPU, ROCm and library versions, local model identity, and device evidence from the denoising step. Full image generation and image LoRA training are possible follow-ups.

## Live validation

On 2026-12-05, both offline deep probes passed on a DigitalOcean AMD Instinct MI300X VF (`gfx942`). The host ran Ubuntu 24.04.5 LTS, kernel `6.8.0-151-generic`, and ROCm 10.0.0 (reported by the core check from `/opt/rocm/core-10.0`). The shared environment used Python 3.12.3, PyTorch 2.14.1+rocm7.2, PyTorch HIP 7.2.53211, Diffusers 0.43.0, Transformers 5.26.0, and PEFT 0.22.0. The compatibility check warned that the doctor has no bundled version matrix.

The fetch script verified the files for `nota-ai/bk-sdm-v2-tiny` at revision `68277af553777858cd47e133f92e4db47321bc74`, including all three SHA-256 values in [Reference model](#reference-model). The probe loaded that local pipeline from `/models/bk-sdm-v2-tiny`. Both runs reported the latent, conditioning, timestep, sampled UNet parameter, and output on `cuda:0`. The finite fp16 output matched the input shape of `[1, 4, 64, 64]`.

| Session step | Observed result | Exit |
|---|---|---:|
| 01–02 Identity and version selection | MI300X VF visible. PyPI returned Diffusers 0.43.0. | 0 each |
| 03 PyTorch install | First attempt lacked Ubuntu's venv package. Retried successfully after installing it. | 1, then 0 |
| 04 Diffusers install | Initial environment lacked PyTorch. Pipeline import and GPU check passed in the prepared shared environment. | 1, then 0 |
| 05–06 Model staging and core checks | Files verified. HIP enumerated one device. | 0 each |
| 07 Environment | Stable Diffusion pipeline imported, 6 s | 0 |
| 08–09 Deep probe | Functional PASS twice, 20 s then 13 s end to end | 0 each |
| 10 Missing model | Model finding identified missing model_index.json | 1 |
| 11 Hidden GPU | HIP and PyTorch both reported zero devices | 1 |
| 12 LoRA regression | Functional PEFT probe passed, 19 s | 0 |
| 13 Measurements | All variants passed, 27 s | 0 |
| 14 Package inventory | Recorded pip freeze | 0 |

Steps 07–14 above are from the retry after preparing the shared environment. The archive retains the original session and the retry logs. To reproduce from a fresh Ubuntu droplet, prepare the shared PEFT environment before running the session:

```sh
apt-get install -y python3.12-venv
mkdir -p /models
scripts/pytorch/install.sh
TRANSFORMERS_VERSION=5.26.0 PEFT_VERSION=0.22.0 scripts/peft/install.sh
DIFFUSERS_VERSION=0.43.0 scripts/droplet/mvp7-session.sh
```

## Droplet measurements

Times below come from one session. First and second calls refer to consecutive calls within each precision and size combination. Peak memory is allocated GPU tensor memory.

| Open decision | Observations |
|---|---|
| Single-step scope | At 512 px the fp16 UNet took 1.932 s then 0.013 s, peaking at 779 MiB. Later in the same process the text encoder, UNet, and scheduler step together took 0.180 s at timestep 961 and peaked at 1,431 MiB. |
| Precision | At 512 px, bf16 took 7.039 / 0.013 s and peaked at 803 MiB. fp32 took 8.471 / 0.014 s and peaked at 1,527 MiB. All three precisions produced finite output. |
| Step inputs | At 256 px, first / second calls and peak MiB were fp16 1.310 / 0.012 s, 768 MiB; bf16 1.249 / 0.012 s, 767 MiB; fp32 1.158 / 0.012 s, 1,455 MiB. At 512 px, seeded random inputs at timestep 999 produced mean absolute output 0.799294, compared with 0.093615 for zero inputs at timestep 0 in fp16. |
| Device evidence | Hooks observed outputs on cuda:0 for all 254 leaf layers. The hooked call took 0.016 s, compared with 0.013 s for the repeated fp16 call. |
| Timeouts and memory limits | Environment check 6 s. Complete deep probes 20 s and 13 s. Peak allocations across the six precision and size combinations ranged from 767 to 1,527 MiB. |
