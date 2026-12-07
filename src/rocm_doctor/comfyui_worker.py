"""Worker source executed by the Python interpreter that launches ComfyUI."""
import json
import os
import re
import sys

# A requirement line without packaging: name, optional extras, the rest, and an optional environment marker.
REQUIREMENT = re.compile(r"^([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(\[[^\]]*\])?\s*([^;]*?)\s*(?:;(.*))?$")


def requirement_lines(path):
    """Yield (line number, requirement text) for each line of a requirements file, without comments."""
    with open(path, encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            text = re.sub(r"(^|\s)#.*$", "", line).strip()
            if text:
                yield number, text


def evaluate(text, packaging=None):
    """Return one dependency entry. packaging is (Requirement, InvalidRequirement) or None."""
    from importlib import metadata

    entry = {"requirement": text}
    if text.startswith("-") or "://" in text or text.startswith((".", "/")):
        return dict(entry, status="unresolved", reason="option, URL, or path requirement")
    if packaging:
        requirement_class, invalid = packaging
        try:
            requirement = requirement_class(text)
        except invalid as exc:
            return dict(entry, status="unresolved", reason=f"unparsed: {exc}")
        name, specifier, marker = requirement.name, requirement.specifier, requirement.marker
        if marker is not None and not marker.evaluate():
            return dict(entry, name=name, status="not-applicable")
    else:
        match = REQUIREMENT.match(text)
        if not match:
            return dict(entry, status="unresolved", reason="unparsed without packaging")
        name, specifier, marker = match[1], match[3], match[4]
    entry["name"] = name
    try:
        installed = entry["installed"] = metadata.version(name)
    except metadata.PackageNotFoundError:
        return dict(entry, status="missing")
    if not packaging:
        if specifier or marker:
            return dict(entry, status="unresolved", reason="version or marker check needs packaging")
        return dict(entry, status="ok")
    if not specifier:
        return dict(entry, status="ok")
    try:
        satisfied = specifier.contains(installed, prereleases=True)
    except Exception as exc:  # An installed version that packaging cannot parse.
        return dict(entry, status="unresolved", reason=f"{type(exc).__name__}: {exc}")
    return dict(entry, status="ok" if satisfied else "incompatible")


def dependencies(result, path):
    try:
        import packaging as module
        from packaging.requirements import InvalidRequirement, Requirement
        packaging = (Requirement, InvalidRequirement)
        result["packaging"] = getattr(module, "__version__", "unknown")
    except ImportError:
        packaging = None
        result["packaging"] = None
    result["requirements"] = [dict(evaluate(text, packaging), line=number)
                              for number, text in requirement_lines(path)]
    result["outcome"] = "ready"


def device(result, install):
    """Ask ComfyUI's own device management which device it selects, without starting the server."""
    import torch

    result["torch"] = {"version": str(torch.__version__), "hip": getattr(torch.version, "hip", None)}
    result["outcome"] = "comfy-import"
    sys.path.insert(0, install)
    # Importing comfy.model_management outside main.py is expected to leave argument parsing off.
    # Session step 05 confirms this on the droplet. See "Droplet session" in MVP-5.md.
    import comfy.model_management as management

    selected = management.get_torch_device()
    kind = getattr(selected, "type", str(selected))
    index = getattr(selected, "index", None)
    if kind == "cuda" and index is None:
        index = torch.cuda.current_device()
    result.update(device=str(selected), type=kind, index=index)
    queries = (
        ("name", lambda: management.get_torch_device_name(selected)),
        ("total_memory_bytes", lambda: management.get_total_memory(selected)),
        ("vram_state", lambda: management.vram_state.name),
        ("cpu_state", lambda: management.cpu_state.name),
        ("is_amd", management.is_amd),
    )
    for key, query in queries:
        try:
            value = query()
            result[key] = value if isinstance(value, (str, int, float, bool)) or value is None else str(value)
        except Exception as exc:
            result.setdefault("unavailable", []).append(f"{key}: {type(exc).__name__}: {str(exc)[:200]}")
    if kind == "cuda":
        result["outcome"] = "ready" if result["torch"]["hip"] else "non-hip"
    else:
        result["outcome"] = "cpu" if kind == "cpu" else "other"


if __name__ == "__main__":
    mode = sys.argv[1]
    result = {"outcome": "import", "python": {"executable": sys.executable, "prefix": sys.prefix,
                                             "version": sys.version.split()[0]}}
    try:
        if mode == "dependencies":
            dependencies(result, sys.argv[2])
        else:
            # Run from a scratch directory so nothing is written into the installation or the caller's directory.
            os.chdir(sys.argv[3])
            device(result, sys.argv[2])
    except Exception as exc:
        result["error"] = "{}: {}".format(type(exc).__name__, str(exc)[:2048])
    print("\nROCM_DOCTOR_COMFYUI " + json.dumps(result, allow_nan=False, default=str), flush=True)
