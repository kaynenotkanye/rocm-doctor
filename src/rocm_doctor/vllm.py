"""Check vLLM imports and bounded offline inference."""
import json
from pathlib import Path
import subprocess
import tempfile

from .peft import inspect_model
from .pytorch import finding_adder, inspect_pytorch, run_pytorch_probe, run_worker


def probe(executable, mode, *args, timeout):
    with tempfile.TemporaryDirectory(prefix="rocm-doctor-vllm-") as scratch:
        return run_worker("vllm_worker.py", "ROCM_DOCTOR_VLLM", "vLLM", executable, mode, scratch, *args,
                          timeout=timeout)


def local_model(path, add):
    root = Path(path)
    try:
        for name in ("config.json", "tokenizer_config.json"):
            file = root / name
            if file.exists() and json.loads(file.read_text()).get("auto_map"):
                raise ValueError(f"{name} requests custom model or tokenizer code")
        if any(file.suffix in (".bin", ".pt", ".pth", ".pkl") for file in root.iterdir()):
            raise ValueError("pickle-based weights present")
        layouts = (("tokenizer.json",), ("tokenizer.model",), ("vocab.txt",), ("vocab.json", "merges.txt"))

        def usable(name):
            file = root / name
            return file.is_file() and file.stat().st_size > 0

        if not any(all(usable(name) for name in layout) for layout in layouts):
            raise ValueError("missing local tokenizer files")
    except (OSError, ValueError, AttributeError) as exc:
        add("model", "FAIL", str(exc))
        return None
    return inspect_model(path, add)


def check_vllm(report, interpreter=None, *, model=None, pytorch_probe=run_pytorch_probe, worker=probe):
    executable, selected = inspect_pytorch(report, interpreter, finding_adder(report, "pytorch", "PyTorch"),
                                           pytorch_probe)
    add = finding_adder(report, "vllm", "vLLM")
    details = report["vllm"] = dict(environment=None, model=None, functional=None)
    errors = (OSError, ValueError, LookupError, TypeError, subprocess.TimeoutExpired)
    ready = False
    if report["pytorch"]["python"] is None:
        add("environment", "SKIP", "Requires a working interpreter")
    else:
        try:
            env = details["environment"] = worker(executable, "inspect", timeout=90)
            ready = env["outcome"] == "ready"
            if ready and not all(env.get(k) for k in ("vllm", "triton", "platform")):
                ready = False
                raise ValueError("Missing package or platform evidence")
            add("environment", "PASS" if ready else "FAIL", f"Environment inspection: {env['outcome']}",
                [f"{key}: {value}" for key, value in env.items() if key != "outcome"])
        except errors as exc:
            add("environment", "ERROR", f"Environment probe incomplete: {exc}")
    if model is None:
        add("functional", "SKIP", "Generation requires --deep --model DIR", required=False)
        return
    report["verification_level"] = "functional-vllm"
    details["model"] = local_model(model, add)
    if not (ready and selected and details["model"]):
        add("startup", "SKIP", "Requires a local model and a usable ROCm environment")
        add("functional", "SKIP", "Generation requires a running engine")
        return
    try:
        result = details["functional"] = worker(executable, "generate", details["model"]["path"], timeout=300)
        loaded = result["loaded"]
        outcome = result["outcome"]
        if loaded is not True:
            add("startup", "FAIL", f"Engine startup failed ({outcome})", [result["error"]])
            add("functional", "SKIP", "Generation requires a running engine")
            return
        add("startup", "PASS", "Local engine started")
        if outcome != "ready":
            add("functional", "FAIL", f"Generation failed ({outcome})", [result["error"]])
            return
        tokens = result["tokens"]
        workers = result["workers"]
        expected = [f"cuda:{selected['index']}"]
        if type(tokens) is not int or not 1 <= tokens <= 4:
            add("functional", "FAIL", f"Unexpected generated token count: {tokens}")
        elif len(workers) != 1 or workers[0]["rocm"] is not True or workers[0]["devices"] != expected:
            add("functional", "FAIL", "Model placement differs from the selected ROCm GPU", [str(workers)])
        elif not isinstance(workers[0]["backends"], list) or not workers[0]["backends"] or not all(
                isinstance(name, str) and name.strip() for name in workers[0]["backends"]):
            add("functional", "ERROR", "Could not identify the engine attention backend")
        else:
            add("functional", "PASS", f"Generated {tokens} tokens on {expected[0]}", workers[0]["backends"])
    except errors as exc:
        if not any(f["id"] == "vllm.startup" for f in report["findings"]):
            add("startup", "SKIP", "Engine startup status unavailable")
        message = "timed out" if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)) else "incomplete"
        add("functional", "ERROR", f"Generation probe {message}: {exc}")
