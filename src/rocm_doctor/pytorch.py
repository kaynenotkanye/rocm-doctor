"""Probe PyTorch in the interpreter that runs the workload."""
import json
import os
from importlib.resources import files
from pathlib import Path
import subprocess
import sys
import time

from .process import run_bounded


def run_worker(worker, marker, label, executable, mode, *args, timeout):
    """Run a packaged worker script in the target interpreter and parse its single result frame."""
    source = files("rocm_doctor").joinpath(worker).read_text(encoding="utf-8")
    code, output = run_bounded(executable, "-B", "-c", source, mode, *args,
                             timeout=timeout, label=f"{label} {mode} worker")
    if code:
        raise ValueError(f"worker exited {code}: {output.strip()[-2048:]}")
    marker += " "
    frames = [line[len(marker):] for line in output.splitlines() if line.startswith(marker)]
    if len(frames) != 1:
        raise ValueError(f"worker returned no unique diagnostic result: {output.strip()[-2048:]}")
    result = json.loads(frames[0])
    if not isinstance(result, dict) or not isinstance(result.get("outcome"), str):
        raise ValueError(f"invalid {label} worker result")
    return result


def run_pytorch_probe(executable, mode, *args, timeout):
    return run_worker("pytorch_worker.py", "ROCM_DOCTOR_PYTORCH", "PyTorch", executable, mode, *args,
                      timeout=timeout)


def finding_adder(report, prefix, label):
    """Return add(key, status, message, ...) that records findings with per-finding durations."""
    started = time.monotonic()

    def add(key, status, message, evidence=(), remedy=(), required=True):
        nonlocal started
        now = time.monotonic()
        report["findings"].append(dict(id=f"{prefix}.{key}", scope=prefix, status=status, required=required,
                                       message=f"{label}: {message}", evidence=list(evidence),
                                       remediation=list(remedy), duration_ms=round(1000 * (now - started))))
        started = now
    return add


def inspect_pytorch(report, interpreter, add, probe=run_pytorch_probe):
    """Record PyTorch environment findings. Return the interpreter path and the selected HIP device or None."""
    # Keep venv symlinks intact. The invocation path determines Python's prefix.
    executable = str(Path.cwd() / (sys.executable if interpreter is None else interpreter))
    details = report["pytorch"] = dict(requested_interpreter=executable, python=None, torch=None,
                                       devices=None, selected_device=None, functional=None)
    if interpreter == "" or not os.path.isfile(executable) or not os.access(executable, os.X_OK):
        add("python", "FAIL", f"Python executable unavailable at {executable}",
            remedy=["Pass the workload's executable Python path with --python."])
    else:
        try:
            inspection = probe(executable, "inspect", timeout=20)
            details.update(python=inspection["python"], torch=inspection.get("torch"),
                           devices=inspection.get("devices"))
            details["selected_device"] = report_inspection(inspection, add)
        except (OSError, ValueError, KeyError, IndexError, TypeError, subprocess.TimeoutExpired) as exc:
            add("inspection", "ERROR", f"Environment probe incomplete: {exc}")
    return executable, details["selected_device"]


def check_pytorch(report, interpreter=None, *, deep=False, probe=run_pytorch_probe):
    add = finding_adder(report, "pytorch", "PyTorch")
    if deep:
        report["verification_level"] = "functional-pytorch"
    executable, selected = inspect_pytorch(report, interpreter, add, probe)
    details = report["pytorch"]

    if not deep:
        add("functional", "SKIP", "Forward and backward computation requires --deep", required=False)
    elif selected is None:
        add("functional", "SKIP", "Forward and backward computation requires a visible PyTorch HIP device")
    else:
        try:
            result = probe(executable, "compute", str(selected["index"]), timeout=60)
            report_computation(result, selected, add)
            details["functional"] = {key: value for key, value in result.items() if key != "python"}
        except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
            add("functional", "ERROR", f"GPU computation probe incomplete: {exc}")


def report_inspection(result, add):
    python = result["python"]
    add("python", "PASS", f"Python {python['version']} at {python['executable']} (prefix {python['prefix']})")
    outcome = result["outcome"]
    if outcome == "absent":
        add("package", "FAIL", "torch is absent from this Python environment",
            remedy=["Select the workload interpreter or install a ROCm build of PyTorch in that environment."])
        return None
    if outcome == "import":
        add("package", "FAIL", "torch import failed in this Python environment",
            [result.get("error", "Import error unavailable")],
            ["Check the installed package and its dependencies in this environment."])
        return None

    torch = result["torch"]
    add("package", "PASS", f"torch {torch['version']} imported")
    if outcome == "non-hip":
        build = f"NVIDIA CUDA {torch['cuda']}" if torch["backend"] == "cuda" else "CPU-only"
        add("backend", "FAIL", f"{build} build detected; ROCm/HIP required",
            remedy=["Select a ROCm build of PyTorch in this environment."])
        return None

    add("backend", "PASS", f"ROCm build reports HIP {torch['hip']}")
    if outcome == "runtime":
        add("runtime", "FAIL", "HIP runtime initialization or device query failed",
            [result.get("error", "HIP error unavailable")],
            ["Check ROCm runtime libraries, device access and PyTorch compatibility."])
        return None
    if outcome == "no-devices":
        add("devices", "FAIL", "Zero HIP devices visible to this interpreter",
            [result["error"]] if "error" in result else (),
            ["Check GPU device access and HIP_VISIBLE_DEVICES, ROCR_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES."])
        return None
    if outcome != "ready":
        raise ValueError(f"unexpected inspection outcome {outcome!r}")
    devices = result["devices"]
    selected = devices[0]
    add("devices", "PASS", f"{len(devices)} visible HIP device(s); selected cuda:{selected['index']} "
        f"({selected['name']}) for the single-device functional probe",
        [f"cuda:{gpu['index']} {gpu['name']} | {gpu['gfx'] or 'unknown architecture'} | "
         f"{gpu['total_memory_bytes']} bytes of VRAM" for gpu in devices])
    return selected


def report_computation(result, selected, add):
    outcome = result["outcome"]
    if outcome == "ready":
        add("functional", "PASS", f"GPU forward and backward passed on cuda:{selected['index']} "
            f"({selected['name']})",
            [f"Output {result['output']}; gradients {result['gradients']}",
             f"Tolerance rtol={result['rtol']}, atol={result['atol']}"])
        return

    messages = {
        "import": "torch import failed in the GPU computation worker",
        "non-hip": "GPU computation worker loaded a build without HIP",
        "compute": "GPU tensor computation failed",
        "synchronize": "GPU synchronization failed",
        "missing-gradient": "Backward computation produced no gradient",
        "placement": "Tensor placement differed from the selected HIP GPU",
        "incorrect": "GPU output or gradients differed from expected values",
    }
    evidence = []
    if "error" in result:
        evidence.append(result["error"])
    if "tensor_devices" in result:
        evidence.append(f"Tensor devices: {result['tensor_devices']}")
    if outcome == "incorrect":
        evidence.extend([f"Output {result['output']}; expected {result['expected_output']}",
                         f"Gradients {result['gradients']}; expected {result['expected_gradients']}"])
    add("functional", "FAIL", messages[outcome], evidence)
