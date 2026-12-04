import argparse
import json

from . import __version__
from .checks import diagnose


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rocm-doctor", allow_abbrev=False,
                                     description="Check ROCm configuration and HIP GPU enumeration.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--json", action="store_true", help="write a structured diagnostic report")
    parser.add_argument("--verbose", action="store_true", help="show all collected evidence")
    args = parser.parse_args(argv)
    report = diagnose()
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
    for finding in report["findings"]:
        print(f"[{finding['status']}] {finding['message']}")
        if args.verbose or finding["status"] in ("FAIL", "ERROR"):
            for line in finding["evidence"]:
                print("  ", line)
        for line in finding["remediation"]:
            print("  ", line)
    print("  ".join(f"{k.upper()} {v}" for k, v in report["summary"].items()))
    print("Configuration and enumeration verdict:", report["verdict"])
    print("GPU computation and inference have not been tested.")
    return report["exit_code"]
