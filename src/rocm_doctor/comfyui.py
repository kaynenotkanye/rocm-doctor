"""ComfyUI installation, dependency, device-selection, and server-startup diagnostics."""
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import tempfile
import time
import tomllib

from .pytorch import finding_adder, inspect_pytorch, report_computation, run_pytorch_probe, run_worker

# The files that identify a ComfyUI installation. Validated against ComfyUI v0.47.3 (MVP-5.md).
MARKERS = ("main.py", "comfy/model_management.py", "requirements.txt")
# Deadlines in seconds: about three times the slowest first run measured on the MI300X droplet, rounded up,
# and never below the MVP-4 limit for the same PyTorch work. Measurements are in MVP-5.md "Live validation".
DEPENDENCY_TIMEOUT = 10  # measured 0.1s
DEVICE_TIMEOUT = 20      # measured 3.2s; imports torch like the MVP-4 inspection, which allows 20s
COMPUTE_TIMEOUT = 60     # measured 2.1s; the MVP-4 computation, which allows 60s
SERVER_TIMEOUT = 30      # measured 7.5s
STOP_TIMEOUT = 10        # measured 0.1s; a grace period before SIGKILL
POLL_INTERVAL = 0.5
RESPONSE_LIMIT = 1024 * 1024
LOG_TAIL_BYTES = 16 * 1024
LOG_TAIL_LINES = 25
PROBE_ERRORS = (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, HTTPException,
                subprocess.TimeoutExpired)


def run_comfyui_probe(executable, mode, *args, timeout):
    return run_worker("comfyui_worker.py", "ROCM_DOCTOR_COMFYUI", "ComfyUI", executable, mode, *args,
                      timeout=timeout)


def server_arguments(port, scratch):
    """Loopback only, no custom nodes, and every writable directory in scratch."""
    directories = {name: os.path.join(scratch, name) for name in ("user", "input", "output", "temp")}
    for directory in directories.values():
        os.makedirs(directory, exist_ok=True)
    return ["--listen", "127.0.0.1", "--port", str(port), "--disable-all-custom-nodes",
            "--user-directory", directories["user"], "--input-directory", directories["input"],
            "--output-directory", directories["output"], "--temp-directory", directories["temp"]]


def free_port():
    # Ask the kernel for a free loopback port. Another process could take it before ComfyUI binds,
    # so the server's reported command line is checked for the port as well.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def read_installation(root):
    """Return (missing markers, version, git revision details) without running anything in the installation."""
    missing = [name for name in MARKERS if not (root / name).is_file()]
    version = None
    try:
        match = re.search(r"""^__version__\s*=\s*["']([^"']+)["']""",
                          (root / "comfyui_version.py").read_text(encoding="utf-8"), re.M)
        version = match[1] if match else None
    except (OSError, UnicodeError):
        pass
    if version is None:
        try:
            with (root / "pyproject.toml").open("rb") as stream:
                found = tomllib.load(stream).get("project", {}).get("version")
            version = found if isinstance(found, str) else None
        except (OSError, ValueError):
            pass
    return missing, version, git_revision(root)


def git_revision(root):
    """Read the checked-out commit, branch, and any tag from .git without running git."""
    git = root / ".git"
    try:
        if git.is_file():
            pointer = git.read_text(encoding="utf-8").strip()
            if not pointer.startswith("gitdir: "):
                return None
            git = (root / pointer[len("gitdir: "):]).resolve()
            common = git / "commondir"
            refs_root = (git / common.read_text(encoding="utf-8").strip()).resolve() if common.is_file() else git
        else:
            refs_root = git
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        refs = {}
        try:
            peeled_from = None
            for line in (refs_root / "packed-refs").read_text(encoding="utf-8").splitlines():
                if line.startswith("^") and peeled_from:
                    refs[peeled_from + "^{}"] = line[1:]
                elif line and not line.startswith("#"):
                    commit, _, name = line.partition(" ")
                    refs[name] = commit
                    peeled_from = name
        except OSError:
            pass
        branch = None
        if head.startswith("ref: "):
            branch = head[len("ref: "):]
            loose = refs_root / branch
            commit = loose.read_text(encoding="utf-8").strip() if loose.is_file() else refs.get(branch)
        else:
            commit = head
        if not commit or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit):
            return None
        tags_dir = refs_root / "refs/tags"
        if tags_dir.is_dir():
            for tag in tags_dir.rglob("*"):
                if tag.is_file():
                    refs.setdefault(str(tag.relative_to(refs_root)), tag.read_text(encoding="utf-8").strip())
        # Lightweight tags point at the commit. Annotated tags match only through a peeled packed-refs entry.
        tags = sorted({name.removeprefix("refs/tags/").removesuffix("^{}") for name, value in refs.items()
                       if name.startswith("refs/tags/") and value == commit})
        return dict(commit=commit, branch=branch.removeprefix("refs/heads/") if branch else None, tags=tags)
    except (OSError, UnicodeError, ValueError):
        return None


def check_comfyui(report, target_path, interpreter, *, deep=False, pytorch_probe=run_pytorch_probe,
                  probe=run_comfyui_probe):
    executable, selected = inspect_pytorch(report, interpreter, finding_adder(report, "pytorch", "PyTorch"),
                                           pytorch_probe)
    add = finding_adder(report, "comfyui", "ComfyUI")
    root = Path.cwd() / target_path
    details = report["comfyui"] = dict(installation=dict(path=str(root), version=None, revision=None),
                                       dependencies=None, device=None, computation=None, server=None)
    installed = check_installation(root, details["installation"], add)
    python_ready = report["pytorch"]["python"] is not None

    if not installed or not python_ready:
        add("dependencies", "SKIP", "Dependency inspection requires a ComfyUI installation and a working Python")
    else:
        try:
            result = probe(executable, "dependencies", str(root / "requirements.txt"), timeout=DEPENDENCY_TIMEOUT)
            details["dependencies"] = result
            report_dependencies(result, add)
        except PROBE_ERRORS as exc:
            add("dependencies", "ERROR", f"Dependency probe incomplete: {exc}")

    if not deep:
        add("functional", "SKIP", "ComfyUI device selection and server startup require --deep", required=False)
        return
    report["verification_level"] = "functional-comfyui"
    if not installed or selected is None:
        reason = "a ComfyUI installation and a visible PyTorch HIP device"
        add("device", "SKIP", f"Device selection requires {reason}")
        add("computation", "SKIP", "Computation requires ComfyUI to select a HIP device")
        add("server", "SKIP", f"Server startup requires {reason}")
        return

    comfy_index = check_device(executable, root, details, add, probe)
    if comfy_index is None:
        add("computation", "SKIP", "Computation requires ComfyUI to select a HIP device")
    else:
        try:
            result = pytorch_probe(executable, "compute", str(comfy_index), timeout=COMPUTE_TIMEOUT)
            details["computation"] = {key: value for key, value in result.items() if key != "python"}
            names = {gpu["index"]: gpu["name"] for gpu in report["pytorch"]["devices"] or []}
            device = dict(index=comfy_index, name=names.get(comfy_index, "unnamed"))
            report_computation(result, device, lambda key, *args, **kwargs: add("computation", *args, **kwargs))
        except PROBE_ERRORS as exc:
            add("computation", "ERROR", f"Computation probe incomplete: {exc}")
    check_server(executable, root, selected, details, add)


def check_installation(root, details, add):
    if not root.is_dir():
        add("installation", "FAIL", f"ComfyUI installation directory unavailable at {root}",
            remedy=["Pass the ComfyUI installation directory with --target-path."])
        return False
    missing, version, revision = read_installation(root)
    details.update(version=version, revision=revision)
    if missing:
        add("installation", "FAIL", f"{root} is not a recognized ComfyUI installation",
            [f"missing {name}" for name in missing],
            ["Pass the directory that contains ComfyUI's main.py with --target-path."])
        return False
    evidence = [f"version: {version or 'unavailable'}"]
    if revision:
        evidence.append(f"commit: {revision['commit']}")
        evidence.append(f"branch: {revision['branch'] or 'detached'}")
        evidence.append(f"tags: {', '.join(revision['tags']) or 'none'}")
    else:
        evidence.append("git revision: unavailable")
    add("installation", "PASS",
        f"ComfyUI {version or 'of unknown version'} at {root}"
        + (f" (commit {revision['commit'][:12]})" if revision else ""), evidence)
    return True


def report_dependencies(result, add):
    if result["outcome"] != "ready":
        add("dependencies", "ERROR", "Dependency inspection failed", [result.get("error", "Error unavailable")])
        return
    entries = result["requirements"]
    if not isinstance(entries, list):
        raise ValueError("invalid dependency list")
    groups = {status: [entry for entry in entries if entry["status"] == status]
              for status in ("ok", "missing", "incompatible", "unresolved", "not-applicable")}
    if sum(map(len, groups.values())) != len(entries):
        raise ValueError("unexpected dependency status")
    lines = [f"missing: {entry['requirement']}" for entry in groups["missing"]]
    lines += [f"incompatible: {entry['requirement']} (installed {entry['installed']})"
              for entry in groups["incompatible"]]
    # ComfyUI imports most base requirements at startup, so any missing or incompatible one fails.
    if lines:
        add("dependencies", "FAIL", f"{len(lines)} of {len(entries)} base requirements missing or incompatible",
            lines, ["Install ComfyUI's requirements.txt in this environment without replacing the ROCm PyTorch "
                    "build."])
    else:
        add("dependencies", "PASS", f"{len(groups['ok'])} of {len(entries)} base requirements satisfied, "
            f"none missing or incompatible",
            [f"{entry['name']} {entry['installed']}" for entry in groups["ok"]])
    unresolved = groups["unresolved"]
    if unresolved:
        packaging = "" if result.get("packaging") else " (packaging is not installed in this environment)"
        add("coverage", "WARN", f"{len(unresolved)} requirements could not be fully checked{packaging}",
            [f"{entry['requirement']}: {entry['reason']}" for entry in unresolved], required=False)


def check_device(executable, root, details, add, probe):
    """Record ComfyUI's own device selection. Return the selected HIP device index or None."""
    try:
        with tempfile.TemporaryDirectory(prefix="rocm-doctor-comfyui-") as scratch:
            result = probe(executable, "device", str(root), scratch, timeout=DEVICE_TIMEOUT)
        return report_device(result, details, add)
    except PROBE_ERRORS as exc:
        add("device", "ERROR", f"Device-selection probe incomplete: {exc}")
        return None


def report_device(result, details, add):
    details["device"] = {key: value for key, value in result.items() if key != "python"}
    outcome = result["outcome"]
    evidence = [f"{key}: {result[key]}" for key in ("device", "name", "total_memory_bytes", "vram_state",
                                                   "cpu_state", "is_amd", "error") if key in result]
    evidence += result.get("unavailable", [])
    if outcome == "ready":
        index = result["index"]
        if type(index) is not int:
            raise ValueError("ComfyUI selected a HIP device without an index")
        add("device", "PASS", f"ComfyUI selects cuda:{index} ({result.get('name') or 'unnamed'})", evidence)
        return index
    messages = {
        "import": "torch import failed in the device-selection worker",
        "comfy-import": "Importing ComfyUI's device management failed",
        "non-hip": "ComfyUI selected a GPU, but PyTorch has no HIP support",
        "cpu": "ComfyUI selects the CPU instead of the AMD GPU",
        "other": f"ComfyUI selects a non-HIP device ({result.get('device')})",
    }
    if outcome not in messages:
        raise ValueError(f"unexpected device outcome {outcome!r}")
    remedy = ["Check ComfyUI's launch flags and environment, such as --cpu and the GPU visibility variables."] \
        if outcome in ("cpu", "other") else []
    add("device", "FAIL", messages[outcome], evidence, remedy)
    return None


def check_server(executable, root, selected, details, add):
    server = details["server"] = dict(port=None, startup_seconds=None, system=None, devices=None, log_tail=None)
    with tempfile.TemporaryDirectory(prefix="rocm-doctor-comfyui-server-") as scratch:
        port = server["port"] = free_port()
        log_path = os.path.join(scratch, "server.log")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   TMPDIR=scratch, XDG_CACHE_HOME=os.path.join(scratch, "cache"))
        started = time.monotonic()
        proc = None
        try:
            with open(log_path, "wb") as log:
                proc = subprocess.Popen([executable, str(root / "main.py"), *server_arguments(port, scratch)],
                                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                        cwd=scratch, env=env, start_new_session=True)
            stats = wait_for_server(proc, port, started)
            server["startup_seconds"] = round(time.monotonic() - started, 1)
            report_server(stats, port, selected, server, add)
        except ServerExited as exc:
            add("server", "FAIL", f"ComfyUI server exited during startup with code {exc.code}",
                log_tail(log_path))
        except TimeoutError:
            add("server", "ERROR", f"ComfyUI server was not ready within {SERVER_TIMEOUT}s", log_tail(log_path))
        except PROBE_ERRORS as exc:
            add("server", "ERROR", f"Server probe incomplete: {exc}", log_tail(log_path))
        finally:
            if proc is not None:
                stop(proc)
            server["log_tail"] = log_tail(log_path)


class ServerExited(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def wait_for_server(proc, port, started):
    """Poll /system_stats until it answers, the server exits, or the deadline passes."""
    while True:
        if proc.poll() is not None:
            raise ServerExited(proc.returncode)
        remaining = SERVER_TIMEOUT - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError()
        try:
            return system_stats(port, timeout=min(2, remaining))
        except (ConnectionError, socket.timeout):
            time.sleep(min(POLL_INTERVAL, max(0, remaining)))


def system_stats(port, timeout):
    # http.client contacts the loopback address directly, so no proxy settings apply.
    connection = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request("GET", "/system_stats")
        response = connection.getresponse()
        body = response.read(RESPONSE_LIMIT + 1)
    finally:
        connection.close()
    if response.status != 200:
        raise ValueError(f"/system_stats returned HTTP {response.status}")
    if len(body) > RESPONSE_LIMIT:
        raise ValueError(f"/system_stats exceeded {RESPONSE_LIMIT} bytes")
    stats = json.loads(body)
    if not isinstance(stats, dict) or not isinstance(stats.get("devices"), list) \
            or not isinstance(stats.get("system"), dict):
        raise ValueError("/system_stats response lacks system and devices")
    return stats


def report_server(stats, port, selected, server, add):
    system, devices = stats["system"], stats["devices"]
    server.update(system={key: system.get(key) for key in ("comfyui_version", "pytorch_version",
                                                         "python_version", "argv")}, devices=devices)
    argv = system.get("argv")
    # Guard against reading another server that took the port first.
    if isinstance(argv, list) and str(port) not in map(str, argv):
        add("server", "ERROR", f"The server on port {port} does not report the doctor's launch arguments",
            [f"argv: {argv}"])
        return
    if not devices or not all(isinstance(device, dict) for device in devices):
        add("server", "ERROR", "ComfyUI server reported no devices")
        return
    evidence = [f"ComfyUI {system.get('comfyui_version')} | PyTorch {system.get('pytorch_version')} | "
                f"started in {server['startup_seconds']}s on 127.0.0.1:{port}"]
    evidence += [f"{device.get('name')} | type {device.get('type')} | VRAM {device.get('vram_total')} bytes"
                 for device in devices]
    # PyTorch labels HIP devices "cuda", and the PyTorch device name must appear in the server's device name,
    # which ComfyUI v0.47.3 reports as "cuda:0 AMD Instinct MI300X VF : native".
    first = devices[0]
    name = str(first.get("name", ""))
    if first.get("type") == "cpu":
        add("server", "FAIL", "ComfyUI server started on the CPU instead of the AMD GPU", evidence,
            ["Check ComfyUI's launch flags and environment, such as --cpu and the GPU visibility variables."])
    elif first.get("type") == "cuda" and selected["name"] in name:
        add("server", "PASS", f"ComfyUI server started and reports {name}", evidence)
    else:
        add("server", "ERROR", "Could not confirm that the ComfyUI server uses the AMD GPU", evidence)


def stop(proc):
    """Stop the server, then any descendants still in its process group."""
    signal_group(proc, signal.SIGTERM)
    try:
        proc.wait(timeout=STOP_TIMEOUT)
    except subprocess.TimeoutExpired:
        pass
    signal_group(proc, signal.SIGKILL)
    proc.wait()


def signal_group(proc, sig):
    try:
        os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def log_tail(path):
    try:
        with open(path, "rb") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - LOG_TAIL_BYTES))
            text = stream.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    return [line for line in text.splitlines() if line.strip()][-LOG_TAIL_LINES:]
