"""Probe Transformers and PEFT, and optionally one LoRA training step, in the workload's interpreter."""
import subprocess

from .pytorch import finding_adder, inspect_pytorch, run_pytorch_probe, run_worker

MODES = ("lora",)
# PROVISIONAL limits, to be settled from measurements on the AMD GPU droplet (see MVP-6.md, "Open decisions").
INSPECT_TIMEOUT = 60
LORA_TIMEOUT = 180
PROBE_ERRORS = (OSError, ValueError, KeyError, IndexError, TypeError, subprocess.TimeoutExpired)


def run_peft_probe(executable, mode, *args, timeout):
    return run_worker("peft_worker.py", "ROCM_DOCTOR_PEFT", "PEFT", executable, mode, *args, timeout=timeout)


def check_peft(report, interpreter=None, *, deep=False, mode=None, pytorch_probe=run_pytorch_probe,
               probe=run_peft_probe):
    if deep and mode not in MODES:
        raise ValueError(f"deep PEFT checks require a mode from {MODES}")
    if deep:
        report["verification_level"] = "functional-peft"
    # Reuse the PyTorch environment and HIP device checks. Their findings keep the pytorch.* IDs.
    executable, selected = inspect_pytorch(report, interpreter, finding_adder(report, "pytorch", "PyTorch"),
                                           pytorch_probe)
    add = finding_adder(report, "peft", "PEFT")
    details = report["peft"] = dict(mode=mode, packages=None, functional=None)

    packages_ready = False
    if report["pytorch"]["torch"] is None:
        add("packages", "SKIP", "Transformers and PEFT checks require an importable torch")
    else:
        try:
            inspection = probe(executable, "inspect", timeout=INSPECT_TIMEOUT)
            details["packages"] = inspection["packages"]
            packages_ready = report_packages(inspection["packages"], add)
        except PROBE_ERRORS as exc:
            add("packages", "ERROR", f"Package probe incomplete: {exc}")

    if not deep:
        add("functional", "SKIP", "LoRA training step requires --deep --mode lora", required=False)
    elif selected is None:
        add("functional", "SKIP", "LoRA training step requires a visible PyTorch HIP device")
    elif not packages_ready:
        add("functional", "SKIP", "LoRA training step requires importable transformers and peft")
    else:
        try:
            result = probe(executable, mode, str(selected["index"]), timeout=LORA_TIMEOUT)
            report_lora(result, selected, add)
            details["functional"] = {key: value for key, value in result.items() if key != "python"}
        except PROBE_ERRORS as exc:
            add("functional", "ERROR", f"LoRA training probe incomplete: {exc}")


def report_packages(packages, add):
    ready = True
    for name in ("transformers", "peft"):
        package = packages[name]
        if package["status"] == "ok":
            add(name, "PASS", f"{name} {package['version']} imported")
        elif package["status"] == "absent":
            ready = False
            add(name, "FAIL", f"{name} is absent from this Python environment",
                remedy=[f"Install {name} in this environment without replacing its ROCm build of PyTorch."])
        elif package["status"] == "import":
            ready = False
            add(name, "FAIL", f"{name} import failed in this Python environment",
                [package.get("error", "Import error unavailable")],
                ["Check the installed package and its dependencies in this environment."])
        else:
            raise ValueError(f"unexpected {name} status {package['status']!r}")
    return ready


def report_lora(result, selected, add):
    outcome = result["outcome"]
    gpu = f"cuda:{selected['index']} ({selected['name']})"
    evidence = [f"{key}: {result[key]}" for key in ("dtype", "operations", "loss", "trainable_parameters",
                                                     "frozen_parameters", "adapter_changed", "tensor_devices")
                if key in result]
    if outcome == "ready":
        add("functional", "PASS", f"LoRA forward, backward and optimizer step passed on {gpu}", evidence)
        return
    messages = {
        "import": "torch, transformers or peft import failed in the LoRA worker",
        "non-hip": "LoRA worker loaded a PyTorch build without HIP",
        "compute": "LoRA training step failed",
        "synchronize": "GPU synchronization failed after the LoRA step",
        "adapter": "LoRA adapter setup did not leave only adapter weights trainable",
        "placement": "Tensors were not on the selected HIP GPU",
        "non-finite-loss": "LoRA training loss was not finite",
        "missing-gradient": "LoRA adapter weights received no gradient",
        "non-finite-gradient": "LoRA adapter gradients were not finite",
        "no-update": "The optimizer step did not change the LoRA adapter weights",
        "base-changed": "The optimizer step changed frozen base model weights",
    }
    if outcome not in messages:
        raise ValueError(f"unexpected LoRA outcome {outcome!r}")
    if "error" in result:
        evidence.insert(0, result["error"])
    for key in ("missing_gradients", "frozen_changed", "unexpected_trainable"):
        if result.get(key):
            evidence.append(f"{key}: {result[key]}")
    add("functional", "FAIL", messages[outcome], evidence)
