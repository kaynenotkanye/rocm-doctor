import argparse
import json

from . import __version__
from .checks import diagnose, summarize
from .llama_cpp import check_llama_cpp
from .pytorch import check_pytorch

TARGETS = ("llama.cpp", "pytorch")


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
    parser.add_argument("--python", metavar="PATH", help="Python interpreter for the PyTorch target")
    parser.add_argument("--deep", action="store_true", help="run the selected target's GPU functional probe")
    parser.add_argument("--model", metavar="GGUF", help="local GGUF for the deep inference check")
    args = parser.parse_args(argv)
    if args.model is not None or (args.deep and args.target == "llama.cpp"):
        if args.target != "llama.cpp" or not args.deep or not args.model:
            parser.error("use --target llama.cpp --deep --model GGUF together")
    if args.deep and not args.target:
        parser.error("--deep requires --target")
    if args.target_path is not None and args.target != "llama.cpp":
        parser.error("--target-path requires --target llama.cpp")
    if args.python is not None and args.target != "pytorch":
        parser.error("--python requires --target pytorch")
    if args.list_targets:
        print(json.dumps(list(TARGETS)) if args.json else "\n".join(TARGETS))
        return 0
    report = diagnose()
    if args.target:
        report["target"] = args.target
        if args.target == "llama.cpp":
            check_llama_cpp(report, args.target_path, model=args.model)
        else:
            check_pytorch(report, args.python, deep=args.deep)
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
    if args.target == "pytorch" and args.deep:
        print("Functional PyTorch verdict:", report["verdict"])
    elif args.deep:
        print("Functional inference verdict:", report["verdict"])
    else:
        print("Configuration and enumeration verdict:", report["verdict"])
        print("GPU computation and inference have not been tested.")
    return report["exit_code"]
