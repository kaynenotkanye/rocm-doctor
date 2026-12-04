"""PEFT worker source executed by the Python interpreter used for the workload.

Modes:
  inspect <package>...    report whether each package is installed and importable
  lora <index>            run one LoRA training step on HIP device <index>
  qlora <index> <model>   run one QLoRA training step on HIP device <index> with a local model directory

The LoRA step builds a tiny model in memory from a config. The QLoRA step loads a caller-provided local model in
4-bit. Both use synthetic token IDs, run offline, and write no files.
"""
import importlib
import importlib.util
import json
import math
import os
import sys
from contextlib import ExitStack

# PROVISIONAL probe parameters. These are open decisions to settle on the AMD GPU droplet (see "Open decisions" in
# MVP-6.md and MVP-6.5.md). They are deliberately small so each step is fast and needs little memory.
SEED = 0
DTYPE = "float32"
MODEL_CONFIG = dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                    num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64)
LORA_CONFIG = dict(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "v_proj"])
BATCH_SIZE = 2
SEQUENCE_LENGTH = 16
LEARNING_RATE = 1e-3
# QLoRA: 4-bit NF4 storage with this compute dtype. Non-quantized layers load in the same dtype.
QLORA_QUANT_TYPE = "nf4"
QLORA_DOUBLE_QUANT = False
QLORA_COMPUTE_DTYPE = "bfloat16"


def offline():
    # Transformers can otherwise try to resolve an optional Hub kernel even for local weights.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      USE_HUB_KERNELS="0")


def inspect(result, names):
    result["packages"] = packages = {}
    for name in names:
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


def train_step(result, torch, model, device, vocab_size, synchronize):
    """Run one forward pass, backward pass, and AdamW step on a PEFT model and record the evidence."""
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    frozen = {name: p for name, p in model.named_parameters() if not p.requires_grad}
    result.update(trainable_parameters=sum(p.numel() for p in trainable.values()),
                  frozen_parameters=sum(p.numel() for p in frozen.values()), operations=[])
    if not trainable or any("lora_" not in name for name in trainable):
        result["outcome"] = "adapter"
        result["unexpected_trainable"] = sorted(name for name in trainable if "lora_" not in name)[:20]
        return
    before_trainable = {name: p.detach().clone() for name, p in trainable.items()}
    before_frozen = {name: p.detach().clone() for name, p in frozen.items()}

    generator = torch.Generator().manual_seed(SEED)
    tokens = torch.randint(0, vocab_size, (BATCH_SIZE, SEQUENCE_LENGTH), generator=generator).to(device)
    optimizer = torch.optim.AdamW(trainable.values(), lr=LEARNING_RATE)

    result["outcome"] = "compute"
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


def lora_step(result, torch, device, synchronize=lambda: None):
    """Run one LoRA step on a tiny in-memory model.

    Kept separate from the HIP checks in lora() so the same logic can be exercised on a CPU during development.
    """
    from transformers import LlamaConfig, LlamaForCausalLM
    from peft import LoraConfig, get_peft_model

    result.update(mode="lora", device=str(device), dtype=DTYPE, model="LlamaForCausalLM (random, in memory)",
                  model_config=MODEL_CONFIG, lora_config=LORA_CONFIG, batch_size=BATCH_SIZE,
                  sequence_length=SEQUENCE_LENGTH)
    result["outcome"] = "compute"
    torch.manual_seed(SEED)
    base = LlamaForCausalLM(LlamaConfig(**MODEL_CONFIG)).to(device=device, dtype=getattr(torch, DTYPE))
    model = get_peft_model(base, LoraConfig(**LORA_CONFIG))
    train_step(result, torch, model, device, MODEL_CONFIG["vocab_size"], synchronize)


def quantized_layers(model):
    """Identify bitsandbytes 4-bit linear layers, or return None if the class is unavailable."""
    try:
        from bitsandbytes.nn import Linear4bit
    except Exception:
        return None
    return [module for module in model.modules() if isinstance(module, Linear4bit)]


def qlora_step(result, torch, device, path, device_map, synchronize=lambda: None):
    """Load a local model in 4-bit with bitsandbytes, add LoRA adapters, and run one training step."""
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model

    compute_dtype = getattr(torch, QLORA_COMPUTE_DTYPE)
    result.update(mode="qlora", device=str(device), dtype="4-bit " + QLORA_QUANT_TYPE,
                  compute_dtype=QLORA_COMPUTE_DTYPE, double_quant=QLORA_DOUBLE_QUANT, model_path=path,
                  lora_config=LORA_CONFIG, batch_size=BATCH_SIZE, sequence_length=SEQUENCE_LENGTH)
    torch.manual_seed(SEED)
    result["outcome"] = "load"
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=QLORA_QUANT_TYPE,
                                      bnb_4bit_use_double_quant=QLORA_DOUBLE_QUANT,
                                      bnb_4bit_compute_dtype=compute_dtype)
    # local_files_only and use_safetensors keep loading offline and avoid pickle-based weights.
    base = AutoModelForCausalLM.from_pretrained(path, quantization_config=quantization, device_map=device_map,
                                                torch_dtype=compute_dtype, local_files_only=True,
                                                use_safetensors=True, trust_remote_code=False)
    result["model_type"] = getattr(base.config, "model_type", None)
    layers = quantized_layers(base)
    if layers is None:
        result["outcome"] = "indeterminate"
        result["error"] = "bitsandbytes.nn.Linear4bit is unavailable, so 4-bit layers cannot be identified"
        return
    result["quantized_layers"] = len(layers)
    result["quantized_devices"] = sorted({str(layer.weight.device) for layer in layers})
    if not layers:
        result["outcome"] = "not-quantized"
        return
    if result["quantized_devices"] != [str(device)]:
        result["outcome"] = "placement"
        return
    for layer in layers:
        state = getattr(layer.weight, "quant_state", None)
        if getattr(state, "quant_type", None) != QLORA_QUANT_TYPE or layer.weight.dtype != torch.uint8:
            result["outcome"] = "unpacked-weights"
            return

    # Observe the base layers through the adapter wrappers during the training forward pass.
    executed = set()
    activation_devices = set()

    def observe(layer, inputs, output):
        executed.add(layer)
        activation_devices.update((str(inputs[0].device), str(output.device)))

    result["outcome"] = "compute"
    model = get_peft_model(base, LoraConfig(**LORA_CONFIG))
    with ExitStack() as hooks:
        for layer in layers:
            hooks.enter_context(layer.register_forward_hook(observe))
        train_step(result, torch, model, device, base.config.vocab_size, synchronize)
    result["quantized_layers_exercised"] = len(executed)
    result["quantized_activation_devices"] = sorted(activation_devices)
    if result["outcome"] == "ready":
        if not executed:
            result.update(outcome="indeterminate", error="No 4-bit linear layer ran during the training forward pass")
        elif activation_devices != {str(device)}:
            result["outcome"] = "placement"


def gpu(result, index):
    import torch

    result["device_index"] = index
    if not torch.version.hip:
        result["outcome"] = "non-hip"
        return None, None
    device = torch.device("cuda", index)
    return torch, device


def lora(result, index):
    offline()
    torch, device = gpu(result, index)
    if torch is not None:
        lora_step(result, torch, device, lambda: torch.cuda.synchronize(device))


def qlora(result, index, path):
    offline()
    torch, device = gpu(result, index)
    if torch is not None:
        qlora_step(result, torch, device, path, {"": index}, lambda: torch.cuda.synchronize(device))


if __name__ == "__main__":
    result = {"outcome": "import", "python": {"executable": sys.executable, "prefix": sys.prefix,
                                             "version": sys.version.split()[0]}}
    try:
        if sys.argv[1] == "inspect":
            inspect(result, sys.argv[2:])
        elif sys.argv[1] == "lora":
            lora(result, int(sys.argv[2]))
        elif sys.argv[1] == "qlora":
            qlora(result, int(sys.argv[2]), sys.argv[3])
        else:
            raise ValueError(f"unknown mode {sys.argv[1]!r}")
    except Exception as exc:
        result["error"] = "{}: {}".format(type(exc).__name__, str(exc)[:2048])
    print("\nROCM_DOCTOR_PEFT " + json.dumps(result, allow_nan=False), flush=True)
