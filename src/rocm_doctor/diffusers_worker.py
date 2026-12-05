"""Worker source executed in the workload's Python interpreter."""
import importlib.util
import json
import os
import sys


def inspect(result):
    if importlib.util.find_spec("diffusers") is None:
        result["outcome"] = "absent"
        return

    import diffusers

    result.update(version=str(diffusers.__version__), outcome="pipeline-import")
    from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import StableDiffusionPipeline

    result.update(outcome="ready", pipeline_class=StableDiffusionPipeline.__name__)


def forward(result, torch, pipeline, device, dtype):
    unet = pipeline.unet.to(device).eval()
    # PROVISIONAL: use the model's latent size, zero latents and conditioning, and timestep 0.
    # Exercise the UNet only. See the open decisions in MVP-7.md.
    config = unet.config
    shape = (1, config.in_channels, config.sample_size, config.sample_size)
    result["input_shape"] = list(shape)
    with torch.inference_mode():
        latent = torch.zeros(shape, device=device, dtype=dtype)
        conditioning = torch.zeros((1, 1, config.cross_attention_dim), device=device, dtype=dtype)
        timestep = torch.tensor(0, device=device)
        output = unet(latent, timestep, encoder_hidden_states=conditioning).sample

    # PROVISIONAL: device evidence is the placement of the inputs, one UNet parameter, and the output.
    parameter = next(unet.parameters(), None)
    devices = {name: getattr(value, "device", None)
               for name, value in (("latent", latent), ("conditioning", conditioning),
                                   ("timestep", timestep), ("denoiser_parameter", parameter), ("output", output))}
    result.update(tensor_devices={name: str(value) if value is not None else None for name, value in devices.items()},
                  output_shape=list(output.shape))
    if any(getattr(value, "type", None) == "cpu" for value in devices.values()):
        result["outcome"] = "cpu-fallback"
    elif None in devices.values():
        result["outcome"] = "indeterminate"
    elif any(value != device for value in devices.values()):
        result["outcome"] = "placement"
    elif output.shape != latent.shape:
        result["outcome"] = "shape"
    else:
        torch.cuda.synchronize(device)
        result["outcome"] = "ready" if torch.isfinite(output).all().item() else "non-finite"


def denoise(result, index, model):
    import torch
    from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import StableDiffusionPipeline

    if not torch.version.hip:
        result["outcome"] = "non-hip"
        return
    device = torch.device("cuda", index)
    # PROVISIONAL: fp16 matches the reference weights.
    dtype = torch.float16
    result.update(device=str(device), precision="float16", pipeline_class=StableDiffusionPipeline.__name__)
    try:
        pipeline = StableDiffusionPipeline.from_pretrained(model, local_files_only=True, use_safetensors=True,
                                                           variant="fp16", torch_dtype=dtype)
        result.update(loaded=True, outcome="compute")
        forward(result, torch, pipeline, device, dtype)
    except (torch.cuda.OutOfMemoryError, MemoryError) as exc:
        result.update(outcome="oom", error=f"{type(exc).__name__}: {str(exc)[:2048]}")


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    result = {"outcome": "import"} if sys.argv[1] == "inspect" else {"outcome": "load", "loaded": False}
    try:
        if sys.argv[1] == "inspect":
            inspect(result)
        else:
            denoise(result, int(sys.argv[2]), sys.argv[3])
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {str(exc)[:2048]}"
    print("\nROCM_DOCTOR_DIFFUSERS " + json.dumps(result, allow_nan=False), flush=True)
