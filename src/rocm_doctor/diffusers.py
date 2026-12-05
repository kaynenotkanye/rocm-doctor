"""Diffusers environment, local model layout, and denoising diagnostics."""
from contextlib import contextmanager
import json
from pathlib import Path
from stat import S_ISREG
import subprocess
import tempfile

from .pytorch import finding_adder, inspect_pytorch, run_pytorch_probe, run_worker

# Settled: only StableDiffusionPipeline with the reference component classes, and only fp16 safetensors files.
# PROVISIONAL: the worker deadlines. See the open decisions in MVP-7.md.
PIPELINE = "StableDiffusionPipeline"
COMPONENTS = {
    "unet": ["diffusers", "UNet2DConditionModel"],
    "vae": ["diffusers", "AutoencoderKL"],
    "text_encoder": ["transformers", "CLIPTextModel"],
    "tokenizer": ["transformers", "CLIPTokenizer"],
    "feature_extractor": ["transformers", "CLIPImageProcessor"],
    "scheduler": ["diffusers", "PNDMScheduler"],
}
WEIGHTS = ("unet/diffusion_pytorch_model.fp16.safetensors", "text_encoder/model.fp16.safetensors",
           "vae/diffusion_pytorch_model.fp16.safetensors")
MODEL_FILES = ("unet/config.json", "vae/config.json", "text_encoder/config.json",
               "tokenizer/merges.txt", "tokenizer/vocab.json", "tokenizer/tokenizer_config.json",
               "tokenizer/special_tokens_map.json", "feature_extractor/preprocessor_config.json",
               "scheduler/scheduler_config.json", *WEIGHTS)
INSPECT_TIMEOUT = 60
DENOISE_TIMEOUT = 180
PROBE_ERRORS = (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired)


def run_diffusers_probe(executable, mode, *args, timeout):
    return run_worker("diffusers_worker.py", "ROCM_DOCTOR_DIFFUSERS", "Diffusers", executable, mode, *args,
                      timeout=timeout)


def check_diffusers(report, interpreter=None, *, model=None, pytorch_probe=run_pytorch_probe,
                    probe=run_diffusers_probe):
    executable, selected = inspect_pytorch(report, interpreter, finding_adder(report, "pytorch", "PyTorch"),
                                           pytorch_probe)
    add = finding_adder(report, "diffusers", "Diffusers")
    details = report["diffusers"] = dict(environment=None, model=None, functional=None)
    environment_ready = False
    if report["pytorch"]["python"] is None:
        add("environment", "SKIP", "Environment inspection requires a working Python interpreter")
    else:
        try:
            result = probe(executable, "inspect", timeout=INSPECT_TIMEOUT)
            environment_ready = report_environment(result, add)
            details["environment"] = result
        except PROBE_ERRORS as exc:
            add("environment", "ERROR", f"Environment probe incomplete: {exc}")

    if model is None:
        add("functional", "SKIP", "One GPU denoising step requires --deep --model DIR", required=False)
        return

    report["verification_level"] = "functional-diffusers"
    details["model"] = inspect_model(model, add)
    if details["model"] is None or not environment_ready or selected is None:
        add("load", "SKIP", "Pipeline loading requires a usable local layout, Diffusers, and a visible HIP GPU")
        add("functional", "SKIP", "Denoising requires a loaded pipeline")
        return

    try:
        with local_pipeline(details["model"]["path"]) as directory:
            result = probe(executable, "denoise", str(selected["index"]), directory, timeout=DENOISE_TIMEOUT)
        report_denoising(result, selected, add)
        details["functional"] = result
    except (TimeoutError, subprocess.TimeoutExpired) as exc:
        add("load", "SKIP", "Pipeline load status unavailable because the probe timed out")
        add("functional", "ERROR", f"Denoising probe timed out: {exc}")
    except PROBE_ERRORS as exc:
        add("load", "SKIP", "Pipeline load status unavailable")
        add("functional", "ERROR", f"Denoising probe incomplete: {exc}")


def report_environment(result, add):
    outcome = result["outcome"]
    if outcome == "ready":
        add("environment", "PASS", f"diffusers {result['version']} imported {result['pipeline_class']}")
        return True
    if outcome == "absent":
        add("environment", "FAIL", "diffusers is absent from this Python environment",
            remedy=["Install Diffusers in the selected Python environment with ROCm PyTorch."])
        return False
    messages = {"import": "diffusers import failed", "pipeline-import": f"{PIPELINE} import failed"}
    if outcome not in messages:
        raise ValueError(f"unexpected environment outcome {outcome!r}")
    version = f"diffusers {result['version']}" if result.get("version") else None
    evidence = [item for item in (version, result.get("error")) if item]
    add("environment", "FAIL", messages[outcome], evidence,
        ["Check Diffusers and its dependencies in the selected Python environment."])
    return False


def inspect_model(path, add):
    """Inspect the local reference pipeline layout without opening weight files."""
    directory = Path.cwd() / path
    remedy = ["Stage a local Diffusers pipeline. See scripts/models/fetch-bk-sdm.sh for the reference model."]
    try:
        index = json.loads((directory / "model_index.json").read_text(encoding="utf-8"))
        if not isinstance(index, dict):
            raise ValueError("model_index.json must contain a JSON object")
    except (OSError, ValueError) as exc:
        add("model", "FAIL", f"Cannot read a valid model_index.json at {directory}", [str(exc)], remedy)
        return None

    if index.get("_class_name") != PIPELINE:
        add("model", "FAIL", f"Unsupported pipeline class {index.get('_class_name')!r}; expected {PIPELINE}")
        return None
    components = [f"{name}: expected {classes}, found {index.get(name)!r}"
                  for name, classes in COMPONENTS.items() if index.get(name) != classes]
    for name in ("safety_checker", "image_encoder"):
        if index.get(name) not in (None, [None, None]):
            components.append(f"{name}: this probe supports an absent component only")
    if components:
        add("model", "FAIL", "Unsupported or missing pipeline components", components, remedy)
        return None

    sizes = {}
    missing = []
    for name in MODEL_FILES:
        try:
            stat = (directory / name).stat()
            if not S_ISREG(stat.st_mode) or not stat.st_size:
                raise ValueError("expected a nonempty regular file")
            sizes[name] = stat.st_size
        except (OSError, ValueError) as exc:
            missing.append(f"{name}: {exc}")
    if missing:
        add("model", "FAIL", "Local pipeline files missing or unusable", missing, remedy)
        return None

    weights = [{"file": name, "bytes": sizes[name]} for name in WEIGHTS]
    add("model", "PASS", f"Found the {PIPELINE} fp16 safetensors layout at {directory}",
        [f"{weight['file']}: {weight['bytes']} bytes" for weight in weights])
    return dict(path=str(directory), pipeline_class=PIPELINE, weights=weights)


@contextmanager
def local_pipeline(path):
    # Give the loader only the checked files and known installed component classes. The large files
    # are linked without copying. The parent owns cleanup even if the worker times out.
    with tempfile.TemporaryDirectory(prefix="rocm-doctor-diffusers-") as directory:
        root = Path(directory)
        for name in MODEL_FILES:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(Path(path) / name)
        index = {**COMPONENTS, "_class_name": PIPELINE, "safety_checker": [None, None],
                 "requires_safety_checker": False}
        (root / "model_index.json").write_text(json.dumps(index), encoding="utf-8")
        yield directory


def report_denoising(result, selected, add):
    outcome = result["outcome"]
    failures = {
        "load": "Loading the local safetensors pipeline failed",
        "oom": "Insufficient GPU or host memory",
        "non-hip": "Denoising worker loaded PyTorch without HIP support",
        "compute": "UNet forward pass failed",
        "cpu-fallback": "UNet inputs or output were observed on the CPU",
        "placement": "UNet inputs or output were on a different GPU",
        "indeterminate": "Could not confirm UNet execution on the selected GPU",
        "shape": "UNet output did not have the expected shape",
        "non-finite": "UNet output contained non-finite values",
    }
    if outcome != "ready" and outcome not in failures:
        raise ValueError(f"unexpected denoising outcome {outcome!r}")
    evidence = [f"{key}: {result[key]}" for key in ("device", "precision", "pipeline_class", "input_shape",
                                                   "output_shape", "tensor_devices", "error") if key in result]
    if not result["loaded"]:
        if outcome not in ("load", "oom", "non-hip"):
            raise ValueError(f"unexpected pipeline load outcome {outcome!r}")
        add("load", "FAIL", failures[outcome], evidence)
        add("functional", "SKIP", "Denoising requires a loaded pipeline")
        return

    add("load", "PASS", f"Loaded {result['pipeline_class']} from local safetensors")
    if outcome == "ready":
        add("functional", "PASS", f"One UNet forward pass returned finite output on cuda:{selected['index']}",
            evidence)
    else:
        add("functional", "ERROR" if outcome == "indeterminate" else "FAIL", failures[outcome], evidence)
