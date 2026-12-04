"""Probe Transformers, PEFT, and optionally a LoRA or QLoRA training step, in the workload's interpreter."""
import json
from pathlib import Path
from stat import S_ISREG
import subprocess

from .pytorch import finding_adder, inspect_pytorch, run_pytorch_probe, run_worker

MODES = ("lora", "qlora")
LABELS = {"lora": "LoRA", "qlora": "QLoRA"}
# Packages each mode needs. Without --mode, the target checks the LoRA environment.
PACKAGES = {"lora": ("transformers", "peft"), "qlora": ("transformers", "peft", "bitsandbytes")}
# PROVISIONAL limits, to be settled from measurements on the AMD GPU droplet (see "Open decisions" in MVP-6.md
# and MVP-6.5.md).
INSPECT_TIMEOUT = 60
TIMEOUTS = {"lora": 180, "qlora": 300}
PROBE_ERRORS = (OSError, ValueError, KeyError, IndexError, TypeError, subprocess.TimeoutExpired)


def run_peft_probe(executable, mode, *args, timeout):
    return run_worker("peft_worker.py", "ROCM_DOCTOR_PEFT", "PEFT", executable, mode, *args, timeout=timeout)


def check_peft(report, interpreter=None, *, deep=False, mode=None, model=None, pytorch_probe=run_pytorch_probe,
               probe=run_peft_probe):
    if mode is not None and mode not in MODES:
        raise ValueError(f"PEFT mode must be one of {MODES}")
    if deep and mode is None:
        raise ValueError("deep PEFT checks require a mode")
    if deep and (mode == "qlora") != bool(model):
        raise ValueError("a deep QLoRA check requires a model directory, and other modes take none")
    effective = mode or "lora"
    label = LABELS[effective]
    if deep:
        report["verification_level"] = "functional-peft"
    # Reuse the PyTorch environment and HIP device checks. Their findings keep the pytorch.* IDs.
    executable, selected = inspect_pytorch(report, interpreter, finding_adder(report, "pytorch", "PyTorch"),
                                           pytorch_probe)
    add = finding_adder(report, "peft", "PEFT")
    details = report["peft"] = dict(mode=mode, packages=None, model=None, functional=None)

    packages_ready = False
    if report["pytorch"]["torch"] is None:
        add("packages", "SKIP", f"{label} package checks require an importable torch")
    else:
        try:
            inspection = probe(executable, "inspect", *PACKAGES[effective], timeout=INSPECT_TIMEOUT)
            details["packages"] = inspection["packages"]
            packages_ready = report_packages(inspection["packages"], PACKAGES[effective], add)
        except PROBE_ERRORS as exc:
            add("packages", "ERROR", f"Package probe incomplete: {exc}")

    model_ready = True
    if deep and model:
        details["model"] = inspect_model(model, add)
        model_ready = details["model"] is not None

    usage = "--deep --mode qlora --model DIR" if effective == "qlora" else "--deep --mode lora"
    if not deep:
        add("functional", "SKIP", f"{label} training step requires {usage}", required=False)
    elif selected is None:
        add("functional", "SKIP", f"{label} training step requires a visible PyTorch HIP device")
    elif not packages_ready:
        add("functional", "SKIP", f"{label} training step requires importable {', '.join(PACKAGES[effective])}")
    elif not model_ready:
        add("functional", "SKIP", f"{label} training step requires a usable local model")
    else:
        args = [str(selected["index"])] + ([details["model"]["path"]] if effective == "qlora" else [])
        try:
            result = probe(executable, effective, *args, timeout=TIMEOUTS[effective])
            report_functional(result, selected, label, add)
            details["functional"] = {key: value for key, value in result.items() if key != "python"}
        except PROBE_ERRORS as exc:
            add("functional", "ERROR", f"{label} training probe incomplete: {exc}")


def report_packages(packages, names, add):
    ready = True
    for name in names:
        package = packages[name]
        role = " (4-bit quantization backend)" if name == "bitsandbytes" else ""
        if package["status"] == "ok":
            add(name, "PASS", f"{name} {package['version']} imported{role}")
        elif package["status"] == "absent":
            ready = False
            add(name, "FAIL", f"{name} is absent from this Python environment{role}",
                remedy=[f"Install {name} in this environment without replacing its ROCm build of PyTorch."])
        elif package["status"] == "import":
            ready = False
            add(name, "FAIL", f"{name} import failed in this Python environment{role}",
                [package.get("error", "Import error unavailable")],
                ["Check the installed package and its dependencies in this environment."])
        else:
            raise ValueError(f"unexpected {name} status {package['status']!r}")
    return ready


def inspect_model(path, add):
    """Check a local Hugging Face model directory without loading it. Return its identity or None."""
    directory = Path.cwd() / path
    remedy = ["Pass a local Hugging Face model directory that contains config.json and .safetensors weights.",
              "ROCm Doctor never downloads models. Stage the model before the run."]
    if not directory.is_dir():
        add("model", "FAIL", f"Model directory not found at {directory}", remedy=remedy)
        return None
    try:
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("config.json is not a JSON object")
    except (OSError, ValueError) as exc:
        add("model", "FAIL", f"Model config.json is missing or invalid in {directory}", [str(exc)], remedy)
        return None
    weights = []
    for weight in sorted(directory.glob("*.safetensors")):
        try:
            info = weight.stat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            add("model", "FAIL", f"Cannot inspect weights at {weight}", [str(exc)], remedy)
            return None
        if S_ISREG(info.st_mode):
            weights.append({"file": weight.name, "bytes": info.st_size})
    if not weights:
        # Pickle-based .bin weights can run code when loaded, so only safetensors are accepted.
        add("model", "FAIL", f"No .safetensors weights in {directory}", remedy=remedy)
        return None
    identity = dict(path=str(directory), model_type=config.get("model_type"),
                    architectures=config.get("architectures"), weights=weights)
    add("model", "PASS", f"Local model {identity['model_type'] or 'of unknown type'} at {directory}",
        [f"{weight['file']}: {weight['bytes']} bytes" for weight in identity["weights"]])
    return identity


MESSAGES = {
    "import": "torch, transformers, peft or bitsandbytes import failed in the training worker",
    "non-hip": "training worker loaded a PyTorch build without HIP",
    "load": "Loading the model in 4-bit failed; the quantization backend may not support this GPU",
    "not-quantized": "The loaded model has no 4-bit layers; the quantization backend did not quantize it",
    "unpacked-weights": "The loaded 4-bit layers do not all contain packed NF4 weights",
    "compute": "training step failed",
    "synchronize": "GPU synchronization failed after the training step",
    "adapter": "adapter setup did not leave only adapter weights trainable",
    "placement": "Tensors were not on the selected HIP GPU (CPU fallback or wrong device)",
    "non-finite-loss": "training loss was not finite",
    "missing-gradient": "adapter weights received no gradient",
    "non-finite-gradient": "adapter gradients were not finite",
    "no-update": "The optimizer step did not change the adapter weights",
    "base-changed": "The optimizer step changed frozen base model weights",
    "indeterminate": "GPU execution of the 4-bit layers could not be confirmed",
}
EVIDENCE = ("dtype", "compute_dtype", "operations", "loss", "trainable_parameters", "frozen_parameters",
            "quantized_layers", "quantized_devices", "quantized_layers_exercised", "quantized_activation_devices",
            "adapter_changed", "tensor_devices")


def report_functional(result, selected, label, add):
    outcome = result["outcome"]
    gpu = f"cuda:{selected['index']} ({selected['name']})"
    evidence = [f"{key}: {result[key]}" for key in EVIDENCE if key in result]
    if outcome == "ready":
        add("functional", "PASS", f"{label} forward, backward and optimizer step passed on {gpu}", evidence)
        return
    if outcome not in MESSAGES:
        raise ValueError(f"unexpected {label} outcome {outcome!r}")
    if "error" in result:
        evidence.insert(0, result["error"])
    for key in ("missing_gradients", "frozen_changed", "unexpected_trainable"):
        if result.get(key):
            evidence.append(f"{key}: {result[key]}")
    message = MESSAGES[outcome]
    message = message if message[0].isupper() else f"{label} {message}"
    add("functional", "ERROR" if outcome == "indeterminate" else "FAIL", message, evidence)
