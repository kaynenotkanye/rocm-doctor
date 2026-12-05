"""Ollama installation and fixed-loopback API diagnostics."""
from importlib.resources import files
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from .pytorch import finding_adder

from .process import run_bounded


def api(path, payload=None, timeout=8):
    worker = files("rocm_doctor").joinpath("ollama_worker.py").read_text(encoding="utf-8")
    code, output = run_bounded(sys.executable, "-I", "-c", worker, path,
                               json.dumps(payload) if payload else "", timeout=timeout, label=path)
    if code:
        raise OSError(output.strip()[:512])
    result = json.loads(output)
    if not isinstance(result, dict) or "error" in result:
        raise ValueError(f"Invalid {path} response")
    return result


def installed_version(exe):
    env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
    env["OLLAMA_HOST"] = "http://127.0.0.1:11434"
    code, output = run_bounded(exe, "--version", env=env)
    matches = re.findall(r'(?:client version is|ollama version is)\s+(\S+)', output, re.I)
    if code or not matches:
        raise ValueError("Unknown Ollama client version")
    return matches[-1]


def model_row(path, name):
    rows = api(path)["models"]
    if not isinstance(rows, list) or not all(isinstance(row, dict) and isinstance(row.get("name"), str)
                                             for row in rows):
        raise ValueError(f"Invalid {path} model list")
    return next((row for row in rows if row["name"] == name), None)


def check_ollama(report, target_path=None, model=None):
    add = finding_adder(report, "ollama", "Ollama")
    if model:
        report["verification_level"] = "functional-ollama"
    errors = (OSError, ValueError, KeyError, subprocess.TimeoutExpired, RecursionError)
    exe = shutil.which("ollama", path=target_path)
    version = None
    if exe:
        try:
            version = installed_version(exe)
            add("installation", "PASS", f"Ollama client {version} at {exe}")
        except errors as exc:
            add("installation", "ERROR", f"Could not identify {exe}: {exc}")
        root = Path(exe).resolve().parent.parent / "lib/ollama"
        hip = next((p for p in root.glob("rocm*/libamdhip64.so*") if p.is_file()), None)
        if hip:
            add("bundle", "PASS", f"Bundled ROCm runtime at {hip}")
        elif any(p.is_file() for p in root.glob("libggml-cpu*.so*")):
            add("bundle", "FAIL", f"CPU backend present without bundled ROCm in {root}")
        else:
            add("bundle", "ERROR", f"Unrecognized Ollama library layout at {root}")
    else:
        add("installation", "FAIL", "Ollama executable missing")
    try:
        server = api("version")["version"]
        if not isinstance(server, str) or not server:
            raise ValueError("Missing server version")
        mismatch = version and version != server
        add("service", "WARN" if mismatch else "PASS", f"Ollama service {server}" +
            (f" differs from client {version}" if mismatch else ""))
    except errors as exc:
        add("service", "FAIL" if isinstance(exc, OSError) and not isinstance(exc, TimeoutError) else "ERROR",
            f"Could not verify local Ollama service: {exc}")
        return
    if not model:
        return
    if ":" not in model.rsplit("/", 1)[-1]:
        model += ":latest"
    try:
        row = model_row("tags", model)
        if row is None:
            add("model", "FAIL", f"{model} is absent from the local inventory")
            return
        info = api("show", {"model": model})
        if info.get("remote_model") or info.get("remote_host") or model.endswith((":cloud", "-cloud")):
            add("model", "FAIL", f"{model} uses cloud inference")
            return
        if not info.get("model_info"):
            raise ValueError("Missing local model metadata")
        digest = row["digest"]
        if not isinstance(digest, str) or not digest:
            raise ValueError("Missing model digest")
        add("model", "PASS", f"Local model {model}", [f"manifest digest: {digest}"])
    except errors as exc:
        add("model", "ERROR", f"Could not verify local model: {exc}")
        return

    stage = "generation"
    try:
        reply = api("generate", dict(model=model, prompt="Say hello.", stream=False,
                                     options={"num_predict": 8}, keep_alive="30s"), timeout=60)
        count = reply.get("eval_count")
        if reply.get("done") is not True or type(count) is not int or count < 0:
            raise ValueError("Incomplete generation response")
        add(stage, "PASS" if count else "FAIL", f"Ollama generated {count} tokens")
        stage = "offload"
        loaded = model_row("ps", model)
        if not loaded or loaded.get("digest") != digest:
            raise ValueError("Loaded model does not match local inventory")
        size, gpu = loaded["size"], loaded["size_vram"]
        if type(size) is not int or type(gpu) is not int or not 0 <= gpu <= size or size == 0:
            raise ValueError("Invalid loaded-model memory sizes")
        status, label = ("PASS", "Full offload") if gpu == size else ("WARN", "Partial offload")
        if gpu == 0:
            status, label = "FAIL", "CPU fallback"
        add(stage, status, f"{label}: {gpu} of {size} bytes in GPU memory")
    except errors as exc:
        add(stage, "ERROR", f"Could not verify Ollama {stage}: {exc}")
    finally:
        try:
            reply = api("generate", dict(model=model, stream=False, keep_alive=0))
            if reply.get("done_reason") != "unload" or reply.get("done") is not True:
                raise ValueError("Unload was not acknowledged")
            add("unload", "PASS", f"Ollama acknowledged unload of {model}")
        except errors as exc:
            add("unload", "ERROR", f"Could not confirm model unload: {exc}")
