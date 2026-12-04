import argparse
from dataclasses import dataclass
import json
from typing import Callable

from . import __version__
from .checks import diagnose, summarize
from .llama_cpp import check_llama_cpp
from .peft import MODES, check_peft
from .pytorch import check_pytorch


@dataclass(frozen=True)
class Target:
    """Command-line rules and dispatch for one --target value."""

    run: Callable[[dict, argparse.Namespace], None]
    # Target-specific options this target accepts, by argparse destination.
    options: tuple = ()
    # Options that are valid only with --deep and that --deep requires.
    deep_options: tuple = ()
    # Options that remain valid without --deep but that --deep requires.
    deep_requires: tuple = ()
    deep_verdict: str = "Functional verdict:"


# Look up check functions at call time so tests can patch them on this module.
TARGET_SPECS = {
    "llama.cpp": Target(run=lambda report, args: check_llama_cpp(report, args.target_path, model=args.model),
                        options=("target_path",), deep_options=("model",),
                        deep_verdict="Functional inference verdict:"),
    "pytorch": Target(run=lambda report, args: check_pytorch(report, args.python, deep=args.deep),
                      options=("python",), deep_verdict="Functional PyTorch verdict:"),
    "peft": Target(run=lambda report, args: check_peft(report, args.python, deep=args.deep, mode=args.mode),
                   options=("python", "mode"), deep_requires=("mode",), deep_verdict="Functional PEFT verdict:"),
}
TARGETS = tuple(TARGET_SPECS)
# Target-specific options, in validation order, with their flag and metavar.
OPTIONS = {"model": ("--model", "GGUF"), "target_path": ("--target-path", "DIR"), "python": ("--python", "PATH"),
           "mode": ("--mode", "MODE")}


def owners(option, field):
    return [name for name, spec in TARGET_SPECS.items() if option in getattr(spec, field)]


def validate(parser, args):
    spec = TARGET_SPECS.get(args.target)
    for option in OPTIONS:
        targets = owners(option, "deep_options")
        if not targets:
            continue
        flag, metavar = OPTIONS[option]
        value = getattr(args, option)
        if value is not None or (args.deep and spec and option in spec.deep_options):
            if args.target not in targets or not args.deep or not value:
                parser.error(f"use --target {' or '.join(targets)} --deep {flag} {metavar} together")
    if args.deep and not args.target:
        parser.error("--deep requires --target")
    for option in spec.deep_requires if args.deep else ():
        if getattr(args, option) is None:
            parser.error(f"--target {args.target} --deep requires {OPTIONS[option][0]}")
    for option, (flag, _) in OPTIONS.items():
        targets = owners(option, "options")
        if targets and getattr(args, option) is not None and args.target not in targets:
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
    parser.add_argument("--target-path", metavar="DIR", help="search only this directory for target executables")
    parser.add_argument("--python", metavar="PATH", help="Python interpreter for the PyTorch or PEFT target")
    parser.add_argument("--deep", action="store_true", help="run the selected target's GPU functional probe")
    parser.add_argument("--model", metavar="GGUF", help="local GGUF for the deep inference check")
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
