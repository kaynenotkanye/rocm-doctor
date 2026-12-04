"""Local single-turn llama-cli inference and observed HIP layer placement."""
import re
import subprocess
from pathlib import Path


# Match diagnostics from the tested CLI, including its timestamp and severity.
LOG = r"^\d+(?:\.\d+)+ [DI] "
LOADED = re.compile(LOG + r"srv\s+server_run_i: model loaded\s*$", re.M)
OFFLOAD = re.compile(LOG + r"load_tensors: offloaded (\d+)/(\d+) layers to GPU\s*$", re.M)
PLACEMENT = re.compile(LOG + r"load_tensors: layer\s+(\d+) assigned to device ([\w-]+),", re.M)
GENERATION = re.compile(LOG + r"slot print_timing: id\s+\d+ \| task \d+ \|\s+eval time\s*=\s*"
                        r"[\d.]+ ms /\s*(\d+) tokens?\b", re.M)


def skip_inference(add, reason, status="SKIP", evidence=()):
    add("load", status, True, reason, evidence)
    for key in ("offload", "generation"):
        add(key, "SKIP", True, "Requires a completed model load probe")


def layer_result(text, device):
    # The fit estimator may emit a trial allocation before the actual model load.
    summaries = list(OFFLOAD.finditer(text))
    if summaries:
        summary = summaries[-1]
        moved, total = map(int, summary.groups())
        start = summaries[-2].end() if len(summaries) > 1 else 0
        placements = dict(PLACEMENT.findall(text[start:summary.start()]))
        count = sum(name == device for name in placements.values())
        evidence = [summary[0].strip(), f"{count} distinct layer assignments to {device}"]
        if moved == 0 and total > 0 and not count:
            return "FAIL", "CPU fallback: zero layers offloaded", evidence
        if count == moved and 0 < moved <= total:
            kind = "Full" if moved == total else "Partial"
            return "PASS", f"{kind} layer offload: {moved}/{total} layers on {device}", evidence
        return "ERROR", "Layer counts and HIP placement could not be reconciled", evidence
    return "ERROR", "No recognized offload summary for " + device, []


def check_inference(path, device, help_text, model, add, probe):
    local = Path(model).absolute()
    try:
        if not local.is_file():
            raise ValueError("expected a regular local GGUF file")
        with local.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                raise ValueError("missing GGUF header")
    except (ValueError, OSError) as exc:
        skip_inference(add, f"Cannot use model {local}: {exc}", "FAIL")
        return

    args = ["--offline", "--model", str(local), "--device", device, "--gpu-layers", "999",
            "--ctx-size", "512", "--predict", "4", "--single-turn", "--simple-io",
            "--no-warmup", "--verbose", "--prompt", "Write the number four."]
    advertised = set(re.findall(r"(?<!\S)--[\w-]+(?=[ ,\n]|$)", help_text))
    missing = [arg for arg in args if arg.startswith("--") and arg not in advertised]
    if missing:
        skip_inference(add, "Unsupported inference options: " + ", ".join(missing), "ERROR")
        return
    try:
        code, log = probe(path, *args, diagnostics_only=True, timeout=180, limit=4 * 1024 * 1024)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        skip_inference(add, f"Inference probe incomplete: {exc}", "ERROR", [str(local)])
        return

    loaded = LOADED.search(log)
    if not loaded:
        failure = re.search(r"^.*(?:out of memory|hipErrorOutOfMemory|failed to allocate|"
                            r"failed to load model|error loading model).*", log, re.I | re.M)
        skip_inference(add, f"Model load {'failed' if failure else 'unconfirmed'}: {local}",
                       "FAIL" if failure and code else "ERROR",
                       [f"Exit {code}", failure[0][:512] if failure else "Missing model-loaded diagnostic"])
        return
    add("load", "PASS", True, f"Loaded {local}", [loaded[0].strip()])
    status, message, evidence = layer_result(log[:loaded.start()], device)
    add("offload", status, True, message, evidence)
    timings = list(GENERATION.finditer(log, loaded.end()))
    if code:
        status = "FAIL" if re.search(r"out of memory|failed to allocate", log, re.I) else "ERROR"
        add("generation", status, True, f"Inference exited {code} before successful completion")
    elif len(timings) != 1 or int(timings[0][1]) > 4:
        add("generation", "ERROR", True, "Generation count unconfirmed for the bounded prompt")
    else:
        count = int(timings[0][1])
        add("generation", "PASS" if count else "FAIL", True, f"Generated {count} tokens",
            [timings[0][0]])
