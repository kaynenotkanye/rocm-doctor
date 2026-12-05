#!/usr/bin/env bash
# MVP-7 measurements for the open decisions in MVP-7.md, independently of ROCm Doctor.
# Each measurement runs even if an earlier one failed:
#   versions      torch, HIP, Diffusers, Transformers, the GPU, and the number of visible GPUs
#   load          load the local pipeline offline from fp16 safetensors on the CPU
#   <precision>-<size>
#                 one UNet forward pass with zero inputs at timestep 0, as the provisional probe does, for float16,
#                 bfloat16, and float32 at the model's latent size and at half of it. Records the first and second
#                 call times and peak GPU memory.
#   inputs        float16 UNet pass with seeded random latents at the last training timestep
#   layers        float16 UNet pass with forward hooks recording where each leaf layer ran
#   full-step     text encoder on a fixed prompt, UNet, and the model's own scheduler for the first step of a
#                 25-step schedule, all on the GPU
# Prerequisites: scripts/pytorch/install.sh, scripts/diffusers/install.sh, and a staged model
# (scripts/models/fetch-bk-sdm.sh). Runs offline. Exit 0 means every measurement completed.
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
if [[ ${1:-} == -h || ${1:-} == --help ]] || (( $# < 1 || $# > 2 )); then
    printf 'Usage: %s <model-directory> [venv-directory]\nDefault venv: %s\n' "${0##*/}" "$repo_dir/.venv-pytorch"
    [[ ${1:-} == -h || ${1:-} == --help ]] && exit 0
    exit 2
fi
model_dir=$1
venv_dir=${2:-$repo_dir/.venv-pytorch}
if [[ ! -f $model_dir/model_index.json ]]; then
    printf 'No model_index.json in %s\n' "$model_dir" >&2
    exit 1
fi
if [[ ! -x $venv_dir/bin/python ]]; then
    printf 'Python not found in %s\n' "$venv_dir" >&2
    exit 1
fi

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
timeout 900s "$venv_dir/bin/python" -I - "$model_dir" <<'PY'
import json
import sys
import time

model_dir = sys.argv[1]
summary = {"steps": {}}
state = {}


def step(name, function):
    started = time.monotonic()
    try:
        detail = function()
    except Exception as exc:
        detail, ok = f"{type(exc).__name__}: {str(exc)[:1500]}", False
    else:
        ok = True
    seconds = round(time.monotonic() - started, 2)
    summary["steps"][name] = {"ok": ok, "seconds": seconds, "detail": detail}
    print(f"{'PASS' if ok else 'FAIL'}  {name:<16} {seconds:>7}s  {json.dumps(detail) if ok else detail}", flush=True)


def versions():
    import torch
    import diffusers
    import transformers
    if not torch.version.hip:
        raise RuntimeError(f"torch {torch.__version__} has no HIP support")
    if not torch.cuda.is_available():
        raise RuntimeError("no HIP GPU visible to torch")
    state.update(torch=torch, device=torch.device("cuda", 0))
    properties = torch.cuda.get_device_properties(0)
    found = {"torch": torch.__version__, "hip": torch.version.hip, "diffusers": diffusers.__version__,
             "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0),
             "gfx": getattr(properties, "gcnArchName", None), "gpu_count": torch.cuda.device_count(),
             "gpu_memory_gib": round(properties.total_memory / 2**30, 1)}
    summary["versions"] = found
    return found


def load():
    torch = state["torch"]
    from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import StableDiffusionPipeline
    pipeline = StableDiffusionPipeline.from_pretrained(model_dir, local_files_only=True, use_safetensors=True,
                                                       variant="fp16", torch_dtype=torch.float16)
    state["pipeline"] = pipeline
    config = pipeline.unet.config
    return {"unet_parameters": sum(p.numel() for p in pipeline.unet.parameters()),
            "sample_size": config.sample_size, "in_channels": config.in_channels,
            "cross_attention_dim": config.cross_attention_dim, "train_timesteps":
            pipeline.scheduler.config.num_train_timesteps}


def unet_on(dtype):
    unet = state["pipeline"].unet.to(state["device"], dtype).eval()
    state["torch"].cuda.empty_cache()
    return unet


def check(output, latent):
    torch = state["torch"]
    torch.cuda.synchronize(state["device"])
    if output.device != state["device"] or output.shape != latent.shape:
        raise RuntimeError(f"output on {output.device} with shape {tuple(output.shape)}")
    if not bool(torch.isfinite(output).all()):
        raise RuntimeError("output contains non-finite values")
    return {"output_shape": list(output.shape), "output_abs_mean": round(float(output.float().abs().mean()), 6)}


def zero_pass(dtype_name, size):
    def measure():
        torch, device = state["torch"], state["device"]
        dtype = getattr(torch, dtype_name)
        unet = unet_on(dtype)
        config = unet.config
        latent = torch.zeros((1, config.in_channels, size, size), device=device, dtype=dtype)
        conditioning = torch.zeros((1, 1, config.cross_attention_dim), device=device, dtype=dtype)
        timestep = torch.tensor(0, device=device)
        torch.cuda.reset_peak_memory_stats(device)
        calls = []
        with torch.inference_mode():
            for _ in range(2):
                started = time.monotonic()
                output = unet(latent, timestep, encoder_hidden_states=conditioning).sample
                torch.cuda.synchronize(device)
                calls.append(round(time.monotonic() - started, 3))
        result = check(output, latent)
        result.update(first_call_seconds=calls[0], second_call_seconds=calls[1],
                      peak_gpu_mib=torch.cuda.max_memory_allocated(device) // 2**20)
        return result
    return measure


def inputs():
    torch, device = state["torch"], state["device"]
    unet = unet_on(torch.float16)
    config = unet.config
    generator = torch.Generator(device="cpu").manual_seed(0)
    latent = torch.randn((1, config.in_channels, config.sample_size, config.sample_size), generator=generator)
    conditioning = torch.randn((1, 77, config.cross_attention_dim), generator=generator)
    timestep = torch.tensor(state["pipeline"].scheduler.config.num_train_timesteps - 1, device=device)
    latent, conditioning = (value.to(device, torch.float16) for value in (latent, conditioning))
    with torch.inference_mode():
        output = unet(latent, timestep, encoder_hidden_states=conditioning).sample
    return {**check(output, latent), "timestep": int(timestep)}


def layers():
    torch, device = state["torch"], state["device"]
    unet = unet_on(torch.float16)
    config = unet.config
    seen = {}

    def observe(module, args, output):
        value = output[0] if isinstance(output, (tuple, list)) else output
        seen[module] = str(getattr(value, "device", None))

    leaves = [module for module in unet.modules() if not list(module.children())]
    handles = [module.register_forward_hook(observe) for module in leaves]
    try:
        latent = torch.zeros((1, config.in_channels, config.sample_size, config.sample_size), device=device,
                             dtype=torch.float16)
        conditioning = torch.zeros((1, 1, config.cross_attention_dim), device=device, dtype=torch.float16)
        started = time.monotonic()
        with torch.inference_mode():
            output = unet(latent, torch.tensor(0, device=device), encoder_hidden_states=conditioning).sample
        result = check(output, latent)
        result["hooked_call_seconds"] = round(time.monotonic() - started, 3)
    finally:
        for handle in handles:
            handle.remove()
    devices = {}
    for value in seen.values():
        devices[value] = devices.get(value, 0) + 1
    return {**result, "leaf_layers": len(leaves), "layers_run": len(seen), "output_devices": devices}


def full_step():
    torch, device = state["torch"], state["device"]
    pipeline = state["pipeline"]
    unet = unet_on(torch.float16)
    encoder = pipeline.text_encoder.to(device, torch.float16).eval()
    config = unet.config
    tokens = pipeline.tokenizer(["a photograph of a lighthouse on a rocky coast"], padding="max_length",
                                max_length=pipeline.tokenizer.model_max_length, truncation=True,
                                return_tensors="pt").input_ids.to(device)
    scheduler = pipeline.scheduler
    # The first step of a typical 25-step schedule, which starts from pure noise at a high timestep.
    scheduler.set_timesteps(25, device=device)
    generator = torch.Generator(device="cpu").manual_seed(0)
    latent = torch.randn((1, config.in_channels, config.sample_size, config.sample_size), generator=generator)
    latent = (latent * scheduler.init_noise_sigma).to(device, torch.float16)
    timestep = scheduler.timesteps[0]
    torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    with torch.inference_mode():
        conditioning = encoder(tokens)[0]
        noise = unet(latent, timestep, encoder_hidden_states=conditioning).sample
        stepped = scheduler.step(noise, timestep, latent).prev_sample
    result = check(stepped, latent)
    if not bool(torch.isfinite(conditioning).all()):
        raise RuntimeError("text encoder output contains non-finite values")
    result.update(seconds=round(time.monotonic() - started, 3), timestep=int(timestep),
                  conditioning_shape=list(conditioning.shape),
                  peak_gpu_mib=torch.cuda.max_memory_allocated(device) // 2**20)
    encoder.to("cpu")
    return result


step("versions", versions)
if "torch" in state:
    step("load", load)
if "pipeline" in state:
    native = state["pipeline"].unet.config.sample_size
    for dtype_name in ("float16", "bfloat16", "float32"):
        for size in (native, native // 2):
            step(f"{dtype_name}-{size * 8}px", zero_pass(dtype_name, size))
    for name, function in [("inputs", inputs), ("layers", layers), ("full-step", full_step)]:
        step(name, function)
print("SUMMARY " + json.dumps(summary), flush=True)
sys.exit(0 if all(entry["ok"] for entry in summary["steps"].values()) and "pipeline" in state else 1)
PY
