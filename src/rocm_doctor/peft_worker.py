"""PEFT worker source executed by the Python interpreter used for the workload.

Modes:
  inspect          report whether transformers and peft are installed and importable
  lora <index>     run one LoRA training step on HIP device <index>

The LoRA step builds a tiny model in memory from a config and uses synthetic token IDs, so it downloads
nothing, reads no model files, and writes no checkpoints.
"""
import importlib
import importlib.util
import json
import math
import os
import sys

PACKAGES = ("transformers", "peft")

# PROVISIONAL probe parameters. These are open decisions to settle on the AMD GPU droplet (see MVP-6.md,
# "Open decisions"). They are deliberately tiny so the step is fast and needs little memory.
SEED = 0
DTYPE = "float32"
MODEL_CONFIG = dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                    num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64)
LORA_CONFIG = dict(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "v_proj"])
BATCH_SIZE = 2
SEQUENCE_LENGTH = 16
LEARNING_RATE = 1e-3


def inspect(result):
    result["packages"] = packages = {}
    for name in PACKAGES:
        if importlib.util.find_spec(name) is None:
            packages[name] = {"status": "absent"}
            continue
        try:
            module = importlib.import_module(name)
        except Exception as exc:
            packages[name] = {"status": "import", "error": "{}: {}".format(type(exc).__name__, str(exc)[:2048])}
            continue
        packages[name] = {"status": "ok", "version": str(getattr(module, "__version__", "unknown"))}
    ok = all(package["status"] == "ok" for package in packages.values())
    result["outcome"] = "ready" if ok else "packages"


def finite(value):
    return value if math.isfinite(value) else str(value)


def lora_step(result, torch, device, synchronize=lambda: None):
    """Run one LoRA forward pass, backward pass, and optimizer step on device and record the evidence.

    Kept separate from the HIP checks in lora() so the same logic can be exercised on a CPU during development.
    """
    from transformers import LlamaConfig, LlamaForCausalLM
    from peft import LoraConfig, get_peft_model

    dtype = getattr(torch, DTYPE)
    result.update(mode="lora", device=str(device), dtype=DTYPE, model="LlamaForCausalLM (random, in memory)",
                  model_config=MODEL_CONFIG, lora_config=LORA_CONFIG, batch_size=BATCH_SIZE,
                  sequence_length=SEQUENCE_LENGTH, operations=[])
    result["outcome"] = "compute"
    torch.manual_seed(SEED)
    base = LlamaForCausalLM(LlamaConfig(**MODEL_CONFIG)).to(device=device, dtype=dtype)
    model = get_peft_model(base, LoraConfig(**LORA_CONFIG))
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    frozen = {name: p for name, p in model.named_parameters() if not p.requires_grad}
    result.update(trainable_parameters=sum(p.numel() for p in trainable.values()),
                  frozen_parameters=sum(p.numel() for p in frozen.values()))
    if not trainable or any("lora_" not in name for name in trainable):
        result["outcome"] = "adapter"
        result["unexpected_trainable"] = sorted(name for name in trainable if "lora_" not in name)[:20]
        return
    before_trainable = {name: p.detach().clone() for name, p in trainable.items()}
    before_frozen = {name: p.detach().clone() for name, p in frozen.items()}

    generator = torch.Generator().manual_seed(SEED)
    tokens = torch.randint(0, MODEL_CONFIG["vocab_size"], (BATCH_SIZE, SEQUENCE_LENGTH), generator=generator)
    tokens = tokens.to(device)
    optimizer = torch.optim.AdamW(trainable.values(), lr=LEARNING_RATE)

    loss = model(input_ids=tokens, labels=tokens).loss
    result["operations"].append("forward")
    loss.backward()
    result["operations"].append("backward")
    missing = sorted(name for name, p in trainable.items() if p.grad is None)
    gradients_finite = all(bool(torch.isfinite(p.grad).all()) for p in trainable.values() if p.grad is not None)
    optimizer.step()
    result["operations"].append("optimizer-step")
    result["outcome"] = "synchronize"
    synchronize()
    result["outcome"] = "compute"

    tensors = [loss, tokens, *trainable.values(), *frozen.values()]
    result["tensor_devices"] = sorted({str(t.device) for t in tensors})
    loss_value = float(loss.detach().float().cpu())
    result["loss"] = finite(loss_value)
    result["gradients_finite"] = gradients_finite
    result["adapter_changed"] = sum(not torch.equal(before_trainable[name], p.detach())
                                    for name, p in trainable.items())
    result["frozen_changed"] = sorted(name for name, p in frozen.items()
                                      if not torch.equal(before_frozen[name], p.detach()))[:20]
    if any(t.device != device for t in tensors):
        result["outcome"] = "placement"
    elif not math.isfinite(loss_value):
        result["outcome"] = "non-finite-loss"
    elif missing:
        result.update(outcome="missing-gradient", missing_gradients=missing[:20])
    elif not gradients_finite:
        result["outcome"] = "non-finite-gradient"
    elif not result["adapter_changed"]:
        result["outcome"] = "no-update"
    elif result["frozen_changed"]:
        result["outcome"] = "base-changed"
    else:
        result["outcome"] = "ready"


def lora(result, index):
    # Fail instead of contacting the Hugging Face Hub if anything tries to.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    import torch

    result["device_index"] = index
    if not torch.version.hip:
        result["outcome"] = "non-hip"
        return
    device = torch.device("cuda", index)
    lora_step(result, torch, device, lambda: torch.cuda.synchronize(device))


if __name__ == "__main__":
    result = {"outcome": "import", "python": {"executable": sys.executable, "prefix": sys.prefix,
                                             "version": sys.version.split()[0]}}
    try:
        if sys.argv[1] == "inspect":
            inspect(result)
        else:
            lora(result, int(sys.argv[2]))
    except Exception as exc:
        result["error"] = "{}: {}".format(type(exc).__name__, str(exc)[:2048])
    print("\nROCM_DOCTOR_PEFT " + json.dumps(result, allow_nan=False), flush=True)
