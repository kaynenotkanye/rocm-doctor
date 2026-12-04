#!/usr/bin/env bash
# MVP-6.5 prerequisite: check whether bitsandbytes 4-bit (NF4) works on this ROCm GPU, independently of ROCm Doctor.
# It runs increasingly demanding steps and stops at the first failure:
#   1. versions        torch, HIP, transformers, peft, bitsandbytes, and the GPU
#   2. roundtrip       quantize and dequantize a tensor to 4-bit on the GPU
#   3. linear4bit      run a 4-bit linear layer on the GPU and compare it with a dequantized reference
#   4. load            load the local reference model in 4-bit on the GPU
#   5. forward         run a forward pass with synthetic token IDs
#   6. train           add LoRA adapters and run one backward pass and optimizer step
# Prerequisites: scripts/pytorch/install.sh, scripts/peft/install.sh, scripts/qlora/install.sh, and a staged model
# (scripts/models/fetch-qwen.sh). Runs offline. Exit 0 means every step passed.
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
if [[ ${1:-} == -h || ${1:-} == --help ]] || (( $# < 1 || $# > 2 )); then
    printf 'Usage: %s <model-directory> [venv-directory]\nDefault venv: %s\n' "${0##*/}" "$repo_dir/.venv-pytorch"
    [[ ${1:-} == -h || ${1:-} == --help ]] && exit 0
    exit 2
fi
model_dir=$1
venv_dir=${2:-$repo_dir/.venv-pytorch}
if [[ ! -d $model_dir ]]; then
    printf 'Model directory not found: %s\n' "$model_dir" >&2
    exit 1
fi
if [[ ! -x $venv_dir/bin/python ]]; then
    printf 'Python not found in %s\n' "$venv_dir" >&2
    exit 1
fi

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 USE_HUB_KERNELS=0
timeout 900s "$venv_dir/bin/python" -I - "$model_dir" <<'PY'
import json
import sys
import time

model_dir = sys.argv[1]
summary = {"steps": {}}


def step(name, function):
    started = time.monotonic()
    try:
        detail = function()
    except Exception as exc:
        detail, ok = f"{type(exc).__name__}: {exc}", False
    else:
        ok = True
    seconds = round(time.monotonic() - started, 2)
    summary["steps"][name] = {"ok": ok, "seconds": seconds, "detail": str(detail)[:2000]}
    print(f"{'PASS' if ok else 'FAIL'}  {name:<11} {seconds:>7}s  {detail}", flush=True)
    if not ok:
        print("SUMMARY " + json.dumps(summary), flush=True)
        sys.exit(1)
    return detail


def versions():
    global torch, device
    import torch
    import transformers
    import peft
    import bitsandbytes
    if not torch.version.hip:
        raise RuntimeError(f"torch {torch.__version__} has no HIP support")
    if not torch.cuda.is_available():
        raise RuntimeError("no HIP GPU visible to torch")
    device = torch.device("cuda", 0)
    found = {"torch": torch.__version__, "hip": torch.version.hip, "transformers": transformers.__version__,
             "peft": peft.__version__, "bitsandbytes": bitsandbytes.__version__,
             "gpu": torch.cuda.get_device_name(0),
             "gfx": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)}
    summary["versions"] = found
    return found


def roundtrip():
    import bitsandbytes.functional as F
    torch.manual_seed(0)
    x = torch.randn(256, 256, device=device, dtype=torch.bfloat16)
    packed, state = F.quantize_4bit(x, quant_type="nf4")
    y = F.dequantize_4bit(packed, state)
    torch.cuda.synchronize(device)
    if y.shape != x.shape or y.device != device or not bool(torch.isfinite(y).all()):
        raise RuntimeError(f"bad result: shape {tuple(y.shape)}, device {y.device}")
    error = float((x - y).abs().mean() / x.abs().mean())
    if error > 0.5:
        raise RuntimeError(f"relative error {error:.3f} is far above what NF4 should give")
    return f"packed dtype {packed.dtype}, mean relative error {error:.3f}"


def linear4bit():
    import bitsandbytes as bnb
    import bitsandbytes.functional as F
    torch.manual_seed(0)
    layer = bnb.nn.Linear4bit(256, 256, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4")
    layer = layer.to(device)
    x = torch.randn(8, 256, device=device, dtype=torch.bfloat16)
    out = layer(x)
    reference = x @ F.dequantize_4bit(layer.weight.data, layer.weight.quant_state).to(torch.bfloat16).t()
    torch.cuda.synchronize(device)
    if out.device != device or not bool(torch.isfinite(out).all()):
        raise RuntimeError(f"output on {out.device} or not finite")
    error = float((out.float() - reference.float()).abs().max() / reference.float().abs().max())
    if error > 0.05:
        raise RuntimeError(f"4-bit matmul differs from the dequantized reference by {error:.3f}")
    return f"weight dtype {layer.weight.dtype}, max relative difference {error:.4f}"


def load():
    global model
    import bitsandbytes as bnb
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(model_dir, quantization_config=config, device_map={"": 0},
                                                 torch_dtype=torch.bfloat16, local_files_only=True,
                                                 use_safetensors=True, trust_remote_code=False)
    layers = [m for m in model.modules() if isinstance(m, bnb.nn.Linear4bit)]
    if not layers:
        raise RuntimeError("no Linear4bit layers after loading; the model was not quantized")
    devices = sorted({str(m.weight.device) for m in layers})
    if devices != [str(device)]:
        raise RuntimeError(f"4-bit weights on {devices}")
    return f"{model.config.model_type}, {len(layers)} Linear4bit layers on {devices[0]}, " \
           f"{torch.cuda.memory_allocated(device) // 2**20} MiB allocated"


def tokens():
    generator = torch.Generator().manual_seed(0)
    return torch.randint(0, model.config.vocab_size, (2, 16), generator=generator).to(device)


def forward():
    with torch.no_grad():
        loss = model(input_ids=tokens(), labels=tokens()).loss
    torch.cuda.synchronize(device)
    if not bool(torch.isfinite(loss)):
        raise RuntimeError(f"loss {float(loss)}")
    return f"loss {float(loss):.4f} on {loss.device}"


def train():
    from peft import LoraConfig, get_peft_model
    peft_model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                                                  target_modules=["q_proj", "v_proj"]))
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    before = [p.detach().clone() for p in trainable]
    optimizer = torch.optim.AdamW(trainable, lr=1e-3)
    loss = peft_model(input_ids=tokens(), labels=tokens()).loss
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize(device)
    changed = sum(not torch.equal(b, p.detach()) for b, p in zip(before, trainable))
    finite = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in trainable)
    if not bool(torch.isfinite(loss)) or not finite or not changed:
        raise RuntimeError(f"loss {float(loss)}, finite gradients {finite}, adapters changed {changed}")
    return f"loss {float(loss):.4f}, {sum(p.numel() for p in trainable)} trainable parameters, " \
           f"{changed}/{len(trainable)} adapter tensors changed"


for name, function in [("versions", versions), ("roundtrip", roundtrip), ("linear4bit", linear4bit),
                       ("load", load), ("forward", forward), ("train", train)]:
    step(name, function)
print("SUMMARY " + json.dumps(summary), flush=True)
PY
