import argparse
from dataclasses import dataclass
import json
from typing import Callable, Optional

from . import __version__
from .checks import diagnose, summarize
from .comfyui import check_comfyui
from .diffusers import check_diffusers
from .llama_cpp import check_llama_cpp
from .ollama import check_ollama
from .peft import MODES, check_peft
from .pytorch import check_pytorch
from .vllm import check_vllm


@dataclass(frozen=True)
class Target:
    """Command-line rules and dispatch for one --target value."""

    run: Callable[[dict, argparse.Namespace], None]
    # Target-specific options this target accepts, by argparse destination. --model is handled separately.
    options: tuple = ()
    # Options that this target always requires.
    requires: tuple = ()
    # Options that remain valid without --deep but that --deep requires.
    deep_requires: tuple = ()
    # When this target requires --model. --model is rejected whenever it is not required.
    needs_model: Optional[Callable[[argparse.Namespace], bool]] = None
    # The flags that go with --model, for error messages.
    model_usage: str = ""
    deep_verdict: str = "Functional verdict:"


# Look up check functions at call time so tests can patch them on this module.
TARGET_SPECS = {
    "llama.cpp": Target(run=lambda report, args: check_llama_cpp(report, args.target_path, model=args.model),
                        options=("target_path",), needs_model=lambda args: args.deep,
                        model_usage="--target llama.cpp --deep --model GGUF",
                        deep_verdict="Functional inference verdict:"),
    "pytorch": Target(run=lambda report, args: check_pytorch(report, args.python, deep=args.deep),
                      options=("python",), deep_verdict="Functional PyTorch verdict:"),
    "peft": Target(run=lambda report, args: check_peft(report, args.python, deep=args.deep, mode=args.mode,
                                                       model=args.model),
                   options=("python", "mode"), deep_requires=("mode",),
                   needs_model=lambda args: args.deep and args.mode == "qlora",
                   model_usage="--target peft --deep --mode qlora --model DIR",
                   deep_verdict="Functional PEFT verdict:"),
    "diffusers": Target(run=lambda report, args: check_diffusers(report, args.python, model=args.model),
                        options=("python",), needs_model=lambda args: args.deep,
                        model_usage="--target diffusers --deep --model DIR",
                        deep_verdict="Functional Diffusers denoising verdict:"),
    "ollama": Target(run=lambda report, args: check_ollama(report, args.target_path, args.model),
                     options=("target_path",), needs_model=lambda args: args.deep,
                     model_usage="--target ollama --deep --model NAME",
                     deep_verdict="Functional Ollama verdict:"),
    "vllm": Target(run=lambda report, args: check_vllm(report, args.python, model=args.model),
                   options=("python",), needs_model=lambda args: args.deep,
                   model_usage="--target vllm --deep --model DIR", deep_verdict="Functional vLLM verdict:"),
    "comfyui": Target(run=lambda report, args: check_comfyui(report, args.target_path, args.python, deep=args.deep),
                      options=("target_path", "python"), requires=("target_path", "python"),
                      deep_verdict="Functional ComfyUI verdict:"),
}
TARGETS = tuple(TARGET_SPECS)
# Target-specific options other than --model, in validation order, with their flag.
OPTIONS = {"target_path": "--target-path", "python": "--python", "mode": "--mode"}


def validate(parser, args):
    spec = TARGET_SPECS.get(args.target)
    wants_model = bool(spec and spec.needs_model and spec.needs_model(args))
    if args.model is not None or wants_model:
        if not (wants_model and args.model):
            usages = [spec.model_usage] if spec and spec.model_usage else \
                [other.model_usage for other in TARGET_SPECS.values() if other.model_usage]
            parser.error(f"use {' or '.join(usages)} together")
    if args.deep and not args.target:
        parser.error("--deep requires --target")
    missing = [OPTIONS[option] for option in spec.requires if getattr(args, option) is None] if spec else []
    if missing:
        parser.error(f"--target {args.target} requires {' and '.join(missing)}")
    for option in spec.deep_requires if args.deep else ():
        if getattr(args, option) is None:
            parser.error(f"--target {args.target} --deep requires {OPTIONS[option]}")
    for option, flag in OPTIONS.items():
        targets = [name for name, other in TARGET_SPECS.items() if option in other.options]
        if getattr(args, option) is not None and args.target not in targets:
            parser.error(f"{flag} requires --target {' or '.join(targets)}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rocm-doctor", allow_abbrev=False,
                                     description="Check ROCm configuration and HIP GPU enumeration.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--json", action="store_true", help="write a structured diagnostic report")
    parser.add_argument("--verbose", action="store_true", help="show all collected evidence")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--target", choices=TARGETS, help="run additional diagnostics for this target")
    selection.add_argument("--list-targets", action="store_true", help="list supported targets and exit")
    parser.add_argument("--target-path", metavar="DIR", help="search only this directory for target executables, or the ComfyUI installation directory")
    parser.add_argument("--python", metavar="PATH", help="Python interpreter for PyTorch, PEFT, Diffusers, vLLM, or ComfyUI")
    parser.add_argument("--deep", action="store_true", help="run the selected target's GPU functional probe")
    parser.add_argument("--model", metavar="MODEL",
                        help="local model: a GGUF for llama.cpp, a directory for PEFT QLoRA, Diffusers, or vLLM, or a pulled Ollama name")
    parser.add_argument("--mode", choices=MODES, help="fine-tuning mode for the PEFT target")
    args = parser.parse_args(argv)
    validate(parser, args)
    if args.list_targets:
        print(json.dumps(list(TARGETS)) if args.json else "\n".join(TARGETS))
        return 0
    report = diagnose()
    if args.target:
        report["target"] = args.target
        TARGET_SPECS[args.target].run(report, args)
        summarize(report)
    if args.json:
        print(json.dumps(report, indent=2))
        return report["exit_code"]
    env = report["environment"]
    print(f"ROCm Doctor {__version__} | {env['os'] or 'Unknown OS'} | {env['architecture']} | {env['kernel']}")
    print("ROCm version:", env["rocm_version"] or "unknown")
    if report["execution"]["effective_uid"] == 0:
        print("Running as root. Non-root GPU access has not been validated.")
    else:
        print("Effective UID:", report["execution"]["effective_uid"])
    for gpu in env["gpus"] or []:
        print(f"GPU {gpu['pci']} | {gpu['name'] or gpu['device_id'] or 'unknown'} | "
              f"{gpu['gfx'] or 'unknown architecture'} | VRAM bytes: {gpu['vram_bytes'] if gpu['vram_bytes'] is not None else 'unknown'}")
    if args.target:
        print("Target:", args.target)
    for finding in report["findings"]:
        print(f"[{finding['status']}] {finding['message']}")
        if args.verbose or finding["status"] in ("FAIL", "ERROR"):
            for line in finding["evidence"]:
                print("  ", line)
        for line in finding["remediation"]:
            print("  ", line)
    print("  ".join(f"{k.upper()} {v}" for k, v in report["summary"].items()))
    if args.deep:
        # validate() guarantees that --deep comes with a --target.
        print(TARGET_SPECS[args.target].deep_verdict, report["verdict"])
    else:
        print("Configuration and enumeration verdict:", report["verdict"])
        print("GPU computation and inference have not been tested.")
    return report["exit_code"]
