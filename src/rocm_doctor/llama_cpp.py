"""Read-only probes for installed llama.cpp executables on Linux."""
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from .llama_inference import check_inference, skip_inference
from .process import run_bounded


def run_probe(executable, *args, timeout=8, limit=256 * 1024, diagnostics_only=False):
    env = None
    if diagnostics_only:
        env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")}
    return run_bounded(executable, *args, timeout=timeout, limit=limit,
                       diagnostics_only=diagnostics_only, env=env)


LOADER = re.compile(r"error while loading shared libraries|cannot open shared object file|"
                    r"undefined symbol:|symbol lookup error|version .+ not found \(required by|"
                    r"failed to load (?:library|.*backend)", re.I)
ARCH = re.compile(r"no kernel image is available|invalid device function|hipErrorNoBinaryForGpu", re.I)
HIP_ROW = re.compile(r"^\s*(?:ROCm|HIP)\d+:\s+\S.*$", re.M | re.I)
FIX_BUILD = "Select a HIP-enabled installation or rebuild llama.cpp with -DGGML_HIP=ON."


def hip_build_setting(executable):
    """Corroborate an empty inventory with a conventional source build's own cache."""
    binary = Path(executable).resolve()
    build = binary.parent.parent
    cache = build / "CMakeCache.txt"
    if binary.parent.name != "bin" or not cache.is_file():
        return None
    try:
        with cache.open(encoding="utf-8", errors="replace") as stream:
            config = stream.read(128 * 1024).splitlines()
    except OSError:
        return None
    if ("CMAKE_PROJECT_NAME:STATIC=llama.cpp" in config and
            f"CMAKE_CACHEFILE_DIR:INTERNAL={build}" in config):
        for value in ("OFF", "ON"):
            if f"GGML_HIP:BOOL={value}" in config:
                return value
    return None


def inspect_binary(path, add, probe):
    def run(*args):
        code, output = probe(path, *args)
        for key, pattern, remedy in (
            ("runtime", LOADER, "Check the reported dependency and this installation's backend library paths."),
            ("architecture", ARCH, "Rebuild the HIP backend for this GPU's gfx architecture."),
        ):
            line = next((line for line in output.splitlines() if pattern.search(line)), None)
            if line:
                add(key, "FAIL", True, "Target reported a loading or compatibility failure", [line[:1024]], [remedy])
                return None
        return code, output

    version = run("--version")
    if version is None:
        return
    match = re.search(r"^version:\s*(\S[^\n]*)", version[1], re.M | re.I)
    if version[0] == 0 and match:
        add("version", "PASS", False, match[0][:512])
    else:
        add("version", "WARN", False, "Build version unknown")

    help_result = run("--help")
    if help_result is None:
        return
    code, help_text = help_result
    if code or not re.search(r"^\s*--list-devices(?:\s|$)", help_text, re.M):
        add("devices", "ERROR", True, "Could not verify support for --list-devices",
            [f"--help exit {code}"], ["Check supported probe options for this llama.cpp revision."])
        return

    result = run("--list-devices")
    if result is None:
        return
    code, output = result
    header = re.search(r"^Available devices:[ \t]*$", output, re.M)
    if code or not header:
        add("devices", "ERROR", True, "Device enumeration did not return a recognized inventory",
            [f"--list-devices exit {code}", output[:1024]], ["Inspect this build's --list-devices output."])
        return
    add("runtime", "PASS", True, "Executable completed its device-list probe")
    inventory = output[header.end():].strip()
    rows = HIP_ROW.findall(inventory)
    if rows:
        add("backend", "PASS", True, "HIP backend identified by its device inventory")
        add("devices", "PASS", True, "Visible HIP device: " + rows[0].strip()[:256],
            [row.strip()[:512] for row in rows[:64]])
        add("architecture", "WARN", False, "Compiled GPU architecture compatibility is unverified by enumeration")
        return rows[0].strip().split(":", 1)[0], help_text
    elif inventory == "(none)" or re.fullmatch(r"(?:\s*CPU\d*:[^\n]+)+", inventory, re.I):
        setting = hip_build_setting(path)
        evidence = [inventory[:512]]
        if setting:
            evidence.append("Source build CMakeCache.txt: GGML_HIP=" + setting)
        if setting == "OFF":
            add("backend", "FAIL", True, "Source build configured without HIP; no GPU visible",
                evidence, [FIX_BUILD])
        else:
            add("devices", "FAIL", True, "No GPU exposed by this target", evidence,
                ["Check HIP device visibility and backend loading.", FIX_BUILD])
    elif re.fullmatch(r"(?:\s*Vulkan\d+:[^\n]+)+", inventory, re.I):
        add("backend", "FAIL", True, "Only Vulkan devices visible; HIP required", [inventory[:1024]], [FIX_BUILD])
    else:
        add("devices", "ERROR", True, "Unrecognized device inventory; HIP visibility unknown",
            [inventory[:1024]], ["Inspect the target device names and backend configuration."])


def check_llama_cpp(report, directory=None, probe=run_probe, model=None):
    started = time.monotonic()
    prefix = "llama.cpp"

    def add(key, status, required, message, evidence=(), remedy=()):
        nonlocal started
        now = time.monotonic()
        report["findings"].append(dict(id=f"{prefix}.{key}", scope="llama.cpp", status=status,
                                       required=required, message=f"{prefix.removeprefix('llama.cpp.')}: {message}", evidence=list(evidence),
                                       remediation=list(remedy), duration_ms=round(1000 * (now - started))))
        started = now

    ready = any(f["id"] == "core.runtime.enumeration" and f["status"] == "PASS" for f in report["findings"])
    found = False
    cli_context = None
    for name in ("llama-cli", "llama-server"):
        prefix = "llama.cpp." + name
        if directory is None:
            candidate = shutil.which(name)
        else:
            candidate = Path(directory) / name if directory else None
        if not candidate or not os.path.isfile(candidate):
            add("discovery", "SKIP", False, "Executable absent")
            continue
        found = True
        path = os.path.abspath(candidate)
        if not os.access(path, os.X_OK):
            add("discovery", "FAIL", True, f"Cannot execute {path}", remedy=["Check executable permissions."])
            continue
        add("discovery", "PASS", True, path)
        if not ready:
            add("devices", "SKIP", True, "Requires successful core HIP enumeration and GPU access")
            continue
        try:
            inventory = inspect_binary(path, add, probe)
            if name == "llama-cli" and inventory:
                cli_context = (path, *inventory)
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            add("probe", "ERROR", True, f"Probe incomplete: {exc}", remedy=["Inspect this executable and its probe output."])
    if not found:
        prefix = "llama.cpp"
        add("discovery", "FAIL", True, "No llama.cpp executables found",
            [f"Explicit directory: {directory}" if directory is not None else "Searched PATH"],
            ["Set --target-path to the directory containing llama-cli or llama-server."])
    if model is not None:
        prefix = "llama.cpp.llama-cli.deep"
        report["verification_level"] = "functional-inference"
        if any(f["status"] in ("FAIL", "ERROR") for f in report["findings"]):
            skip_inference(add, "Requires successful core and target checks")
        elif cli_context is None:
            skip_inference(add, "Functional probe requires llama-cli", status="ERROR")
        else:
            check_inference(*cli_context, model, add, probe)
