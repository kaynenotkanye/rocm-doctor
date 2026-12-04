"""Linux device discovery and isolated HIP probes."""
import errno
import json
import os
import platform
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from importlib.resources import files
from pathlib import Path

from . import __version__


def read(path):
    with path.open(encoding="utf-8") as stream:
        return stream.read(16384).strip()


def optional(path):
    try:
        return read(path)
    except (OSError, UnicodeError):
        return None


def discover_gpus(sysfs, issues):
    architectures = {}
    for props in sysfs.glob("class/kfd/kfd/topology/nodes/*/properties"):
        fields = dict(re.findall(r"^(\w+) (\d+)$", optional(props) or "", re.M))
        if fields.get("vendor_id") == "4098" and "gfx_target_version" in fields:
            version = int(fields["gfx_target_version"])
            if version:
                architectures[fields.get("drm_render_minor")] = (
                    f"gfx{version // 10000}{version // 100 % 100:x}{version % 100:x}"
                )
    gpus = []
    for device in sorted((sysfs / "bus/pci/devices").iterdir()):
        try:
            vendor = int(read(device / "vendor"), 16)
            kind = int(read(device / "class"), 16) >> 16 if vendor == 0x1002 else None
        except (OSError, ValueError) as exc:
            issues.append(f"{device.name}: {exc}")
            continue
        if vendor != 0x1002:
            continue
        driver = device / "driver"
        binding = os.readlink(driver).split("/")[-1] if driver.is_symlink() else None
        if kind == 0x12 and binding != "amdgpu":
            issues.append(f"Cannot identify AMD accelerator {device.name} without an amdgpu binding")
            continue
        if kind not in (3, 0x12):
            continue
        try:
            renders = sorted(node.name for node in (device / "drm").iterdir()
                             if re.fullmatch(r"renderD[0-9]+", node.name))
        except FileNotFoundError:
            renders = []
        memory = optional(device / "mem_info_vram_total")
        gpus.append(dict(pci=device.name, name=optional(device / "product_name"),
                         device_id=optional(device / "device"), driver=binding,
                         render_nodes=renders, gfx=architectures.get(renders[0][7:]) if renders else None,
                         vram_bytes=int(memory) if memory and memory.isdecimal() else None))
    return gpus


def check_node(path):
    try:
        if not stat.S_ISCHR(path.stat().st_mode):
            return "FAIL", f"{path} is not a character device"
        os.close(os.open(path, os.O_RDWR | os.O_NONBLOCK | os.O_CLOEXEC))
        return "PASS", f"Opened {path} read/write"
    except OSError as exc:
        status = "FAIL" if exc.errno in (errno.ENOENT, errno.EACCES, errno.EPERM, errno.ENODEV) else "ERROR"
        return status, f"{path}: {exc.strerror}"


def runtime_layout(opt=Path("/opt")):
    prefixes = [Path(p) for key in ("ROCM_PATH", "HIP_PATH") if (p := os.getenv(key)) and os.path.isabs(p)]
    utilities = {}
    for name in ("hipcc", "rocminfo", "amd-smi"):
        path = shutil.which(name)
        utilities[name] = path
        if path:
            prefixes.append(Path(path).resolve().parent.parent)
    prefixes.extend([opt / "rocm", *sorted(opt.glob("rocm-*"))])
    libraries = []
    versions = {}
    for prefix in dict.fromkeys(prefixes):
        version = optional(prefix / ".info/version")
        if version:
            versions[str(prefix)] = version
        for folder in ("lib", "lib64"):
            for lib in sorted((prefix / folder).glob("libamdhip64.so*")):
                if lib.is_file():
                    libraries.append(str(lib.resolve()))
        for name, path in utilities.items():
            candidate = prefix / "bin" / name
            if not path and candidate.is_file() and os.access(candidate, os.X_OK):
                utilities[name] = str(candidate)
    # Prefer the system loader's choice, including LD_LIBRARY_PATH.
    candidates = list(dict.fromkeys(["libamdhip64.so", "libamdhip64.so.7",
                                     "libamdhip64.so.6", "libamdhip64.so.5",
                                     *(Path(p).name for p in libraries), *libraries]))
    return utilities, versions, candidates


def run_hip(libraries, mode, timeout=8):
    source = files("rocm_doctor").joinpath("worker.py").read_text()
    with tempfile.TemporaryFile() as output:
        process = subprocess.run([sys.executable, "-I", "-c", source, json.dumps(libraries), mode],
                                 stdout=output, stderr=subprocess.DEVNULL, timeout=timeout)
        if process.returncode:
            raise ValueError(f"HIP probe exited {process.returncode}")
        output.seek(0)
        result = json.load(output)
        if not isinstance(result, dict):
            raise ValueError("expected a HIP probe object")
        return result


def diagnose(sysfs=Path("/sys"), dev=Path("/dev"), probe=run_hip):
    uid = os.geteuid()
    findings = []
    start = time.monotonic()

    def add(key, status, required, message, evidence=(), remedy=()):
        nonlocal start
        now = time.monotonic()
        findings.append(dict(id="core." + key, scope="core", status=status, required=required,
                             message=message, evidence=list(evidence), remediation=list(remedy),
                             duration_ms=round((now-start)*1000)))
        start = now

    release = optional(Path("/etc/os-release")) or ""
    metadata = {}
    for line in release.splitlines():
        key, sep, raw = line.partition("=")
        if sep and key in ("ID", "VERSION_ID", "PRETTY_NAME"):
            try:
                fields = shlex.split(raw, comments=True)
            except ValueError:
                continue
            if len(fields) == 1:
                metadata[key] = fields[0]
    env = dict(os=metadata.get("PRETTY_NAME"), release=metadata.get("VERSION_ID"),
               kernel=platform.release(), architecture=platform.machine(), gpus=None, rocm_version=None)
    reference_platform = (metadata.get("ID"), env["release"], env["architecture"]) == ("ubuntu", "24.04", "x86_64")
    add("platform", "PASS" if reference_platform else "WARN", False,
        (env["os"] or "OS metadata unavailable") + ("" if reference_platform else " (untested platform)"),
        [env["kernel"], env["architecture"]])
    gpus = []
    try:
        issues = []
        gpus = discover_gpus(sysfs, issues)
        env["gpus"] = gpus
        add("gpu.discovery", "ERROR" if issues else ("PASS" if gpus else "FAIL"), True,
            f"Found {len(gpus)} AMD GPU(s) in visible PCI inventory", issues,
            remedy=[] if gpus or issues else ["Verify the assigned GPU is visible in this execution environment."])
    except (OSError, ValueError) as exc:
        add("gpu.discovery", "ERROR", True, f"PCI inspection incomplete: {exc}")

    common = check_node(dev / "kfd") if gpus else None
    eligible = []
    for gpu in gpus:
        pci = gpu["pci"]
        bound = gpu["driver"] == "amdgpu"
        add("driver." + pci, "PASS" if bound else "FAIL", True, f"{pci} driver: {gpu['driver'] or 'unbound'}",
            remedy=[] if bound else ["Check the host AMDGPU driver binding."])
        if not bound:
            add("access." + pci, "SKIP", True, "GPU is not bound to amdgpu")
            continue
        nodes = [common, *(check_node(dev / "dri" / n) for n in gpu["render_nodes"])]
        if not gpu["render_nodes"]:
            nodes.append(("FAIL", "No render node associated with this PCI device"))
        status = next(s for s in ("ERROR", "FAIL", "PASS") if any(v == s for v, _ in nodes))
        add("access." + pci, status, True, f"Device access for {pci}: {status.lower()}",
            [msg for _, msg in nodes], [] if status == "PASS" else
            ["Check device passthrough, device policy and permissions for this identity."])
        if status == "PASS":
            eligible.append(pci)

    try:
        utilities, versions, libraries = runtime_layout()
    except (OSError, RuntimeError, ValueError) as exc:
        add("runtime.discovery", "ERROR", True, f"Could not inspect ROCm paths: {exc}")
        utilities, versions, libraries = {}, {}, ["libamdhip64.so"]
    env.update(utilities=utilities, prefix_versions=versions)
    values = set(versions.values())
    env["rocm_version"] = next(iter(values)) if len(values) == 1 else None
    add("environment", "WARN" if len(values) > 1 else "PASS", False,
        "Multiple ROCm versions discovered" if len(values) > 1 else "Inspected ROCm tools and library search paths",
        [f"{name}: {path or 'unavailable'}" for name, path in utilities.items()])
    if not utilities.get("rocminfo"):
        add("tools.rocminfo", "SKIP", False, "rocminfo unavailable; enumeration uses HIP directly")
    loaded = False
    try:
        result = probe(libraries, "load")
        if not isinstance(result, dict):
            raise ValueError("expected a HIP loader result")
        if "library" in result:
            if not isinstance(result["library"], str) or not result["library"]:
                raise ValueError("missing HIP library identity")
            loaded = True
        elif not isinstance(result.get("errors"), list) or not result["errors"] or not all(
            isinstance(error, str) for error in result["errors"]
        ):
            raise ValueError("missing HIP loader evidence")
        env["installation"] = ("development" if utilities.get("hipcc") else "runtime-only") if loaded else "runtime unavailable"
        add("runtime.library", "PASS" if loaded else "FAIL", True,
            f"HIP runtime loaded ({env['installation']})" if loaded else "HIP runtime could not be loaded",
            [result["library"]] if loaded else result["errors"],
            [] if loaded else ["Check the HIP runtime installation, loader paths and listed dependencies."])
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        add("runtime.library", "ERROR", True, f"HIP loader probe incomplete: {type(exc).__name__}",
            [str(exc)] if isinstance(exc, ValueError) else [])
    if loaded and eligible:
        try:
            result = probe([result["library"]], "enumerate")
            if not isinstance(result, dict) or type(result.get("status")) is not int:
                raise ValueError("missing HIP initialization status")
            status = result["status"]
            if status not in (0, 100):
                raise ValueError(f"hipGetDeviceCount did not initialize (HIP status {status})")
            visible = [] if status == 100 else result.get("devices")
            if not isinstance(visible, (list, tuple)) or not all(
                isinstance(pci, str) and re.fullmatch(r"[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", pci)
                for pci in visible
            ):
                raise ValueError("invalid HIP device inventory")
            names = result.get("names", {})
            if not isinstance(names, dict) or not all(isinstance(name, str) for name in names.values()):
                raise ValueError("invalid HIP device names")
            for gpu in gpus:
                gpu["name"] = names.get(gpu["pci"]) or gpu["name"]
            missing = sorted(set(eligible) - set(visible))
            add("runtime.enumeration", "FAIL" if missing else "PASS", True,
                f"HIP enumerated {len(visible)} device(s)", visible,
                ["Check HIP device visibility settings for " + ", ".join(missing)] if missing else [])
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            add("runtime.enumeration", "ERROR", True, f"HIP enumeration incomplete: {type(exc).__name__}",
                [str(exc)] if isinstance(exc, ValueError) else [])
    else:
        add("runtime.enumeration", "SKIP", True, "Requires a loadable HIP runtime and an accessible AMD GPU")
    if not loaded and env.get("installation") == "runtime unavailable":
        # A missing dependency names the dependency, whereas an absent candidate
        # names the requested library itself in the loader error.
        absent = all(any(message.startswith(lib + ": cannot open shared object file: No such file")
                         for lib in libraries) for message in result["errors"])
        if absent and not versions and not any(utilities.values()):
            env["installation"] = "absent from searched locations"
    add("compatibility", "WARN", False, "Official compatibility unknown (no versioned matrix bundled)")
    report = dict(schema_version=1, tool_version=__version__, target=None,
                  execution=dict(effective_uid=uid, permission_scope="root" if uid == 0 else "current-user"),
                  environment=env, findings=findings, verification_level="configuration-and-enumeration")
    summarize(report)
    return report


def summarize(report):
    counts = {s.lower(): sum(f["status"] == s for f in report["findings"])
              for s in ("PASS", "WARN", "FAIL", "SKIP", "ERROR")}
    code = 3 if counts["error"] else 1 if counts["fail"] else 0
    report.update(summary=counts, exit_code=code, verdict={0: "ready", 1: "failed", 3: "indeterminate"}[code])
