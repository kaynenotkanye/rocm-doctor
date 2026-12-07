"""Isolated offline vLLM probe in the workload interpreter."""
import importlib
import json
import os
import subprocess
import sys


def inspect():
    result = {}
    # Preload the ROCm runtime before Triton registers its LLVM options.
    try:
        import torch
    except ImportError:
        pass
    failures = []
    for name in ("vllm", "triton"):
        try:
            result[name] = importlib.import_module(name).__version__
        except Exception as exc:
            absent = isinstance(exc, ModuleNotFoundError) and exc.name == name
            failures.append(dict(outcome="absent" if absent else "import", package=name, error=str(exc)))
    if failures:
        return dict(result, outcome=failures[0]["outcome"], failures=failures)
    from vllm.platforms import current_platform
    return dict(result, platform=type(current_platform).__name__,
                outcome="ready" if current_platform.is_rocm() else "non-rocm")


def model_evidence(model):
    from vllm.platforms import current_platform
    return dict(rocm=current_platform.is_rocm(),
                devices=sorted({str(p.device) for p in model.parameters()}),
                backends=sorted({layer.attn_backend.get_name() for layer in model.modules()
                                 if hasattr(layer, "attn_backend")}))


def generate(path):
    import torch  # Match the verified ROCm import order.
    from vllm import LLM, SamplingParams
    loaded = False
    try:
        # PROVISIONAL bounds and execution mode. See MVP-9.md.
        engine = LLM(model=path, trust_remote_code=False, load_format="safetensors", enforce_eager=True,
                     gpu_memory_utilization=0.10, max_model_len=128, max_num_seqs=1, tensor_parallel_size=1)
        loaded = True
        outputs = engine.generate(["The capital of France is"], SamplingParams(temperature=0, max_tokens=4),
                                  use_tqdm=False)
        tokens = len(outputs[0].outputs[0].token_ids)
        return dict(outcome="ready", loaded=True, tokens=tokens, workers=engine.apply_model(model_evidence))
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        outcome = "generation" if loaded else "startup"
        if "out of memory" in error.lower() or "outofmemory" in error.lower():
            outcome = "oom"
        elif (isinstance(exc, subprocess.CalledProcessError) and isinstance(exc.cmd, (list, tuple))
              and os.path.basename(exc.cmd[0]) in ("gcc", "g++", "clang", "clang++", "hipcc")) or any(
                  term in error.lower() for term in ("kernel", "compilation", "compileerror")):
            outcome = "kernel"
        return dict(outcome=outcome, loaded=loaded, error=error)


if __name__ == "__main__":
    scratch = sys.argv[2]
    os.chdir(scratch)
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1",
                      VLLM_ENABLE_V1_MULTIPROCESSING="0", XDG_CACHE_HOME=scratch, XDG_CONFIG_HOME=scratch,
                      HF_HOME=scratch, TRITON_CACHE_DIR=scratch, VLLM_CACHE_ROOT=scratch,
                      VLLM_CONFIG_ROOT=scratch, TORCHINDUCTOR_CACHE_DIR=scratch, HOME=scratch, TMPDIR=scratch)
    try:
        result = inspect() if sys.argv[1] == "inspect" else generate(sys.argv[3])
    except Exception as exc:
        result = dict(outcome="import", error=f"{type(exc).__name__}: {exc}")
    print("ROCM_DOCTOR_VLLM", json.dumps(result))
