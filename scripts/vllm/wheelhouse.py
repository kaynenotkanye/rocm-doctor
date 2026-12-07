"""Prepare Linux wheels on the Mac and install the verified bundle offline."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from urllib.parse import unquote, urlsplit


def target_tags():
    try:
        from packaging import tags
        from packaging.utils import parse_wheel_filename
    except ImportError:
        # pip bundles packaging on a typical development Mac.
        try:
            from pip._vendor.packaging import tags
            from pip._vendor.packaging.utils import parse_wheel_filename
        except ImportError as exc:
            raise ValueError("Bundle preparation requires Python with packaging or pip.") from exc

    platforms = []
    aliases = {17: "manylinux2014", 12: "manylinux2010", 5: "manylinux1"}
    for minor in range(39, 4, -1):
        platforms.append(f"manylinux_2_{minor}_x86_64")
        if minor in aliases:
            platforms.append(f"{aliases[minor]}_x86_64")
    platforms.append("linux_x86_64")
    supported = list(tags.cpython_tags((3, 12), ["cp312"], platforms))
    supported.extend(tags.compatible_tags((3, 12), "cp312", platforms))
    return {tag: rank for rank, tag in enumerate(dict.fromkeys(supported))}, parse_wheel_filename


def select_wheel(package, ranks, parse):
    choices = []
    for wheel in package.get("wheels", []):
        url = wheel["url"]
        filename = wheel.get("name") or unquote(urlsplit(url).path.rsplit("/", 1)[-1])
        if not re.fullmatch(r"[A-Za-z0-9_.+!-]+\.whl", filename):
            raise ValueError(f"Invalid wheel filename: {filename}")
        name, version, _, tags = parse(filename)
        if name != package["name"] or str(version) != package["version"]:
            raise ValueError(f"Unexpected wheel for {package['name']}: {filename}")
        compatible = tags & ranks.keys()
        if compatible:
            choices.append((min(ranks[tag] for tag in compatible), filename, url, wheel))
    if not choices:
        raise ValueError(f"No target wheel for {package['name']}=={package['version']}")
    _, filename, url, wheel = min(choices, key=lambda choice: choice[:2])
    digest = wheel.get("hashes", {}).get("sha256", "")
    if not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError(f"Missing SHA-256 in lock for {filename}")
    return filename, url, digest, wheel.get("size")


def matches(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def prepare(directory, lock):
    packages = tomllib.loads(Path(lock).read_text())["packages"]
    ranks, parse = target_tags()
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {}
    downloads = []
    for package in packages:
        name, url, digest, size = select_wheel(package, ranks, parse)
        manifest[name] = digest
        if not matches(directory / name, digest):
            downloads.append((name, url, digest, size))

    known_bytes = sum(size for _, _, _, size in downloads if size is not None)
    unknown = sum(size is None for _, _, _, size in downloads)
    free = shutil.disk_usage(directory).free
    print(f"{len(downloads)} wheels to fetch, {known_bytes:,} bytes with known size, "
          f"{unknown} sizes unavailable, {free:,} bytes free.", flush=True)
    if known_bytes > free:
        raise ValueError("Insufficient space for the remaining wheels in the wheelhouse.")

    for name, url, digest, _ in downloads:
        path = directory / name
        with tempfile.TemporaryDirectory(dir=directory) as staging:
            part = Path(staging) / name
            subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--silent",
                            "--show-error", "--output", str(part), "--", url], check=True)
            if not matches(part, digest):
                raise ValueError(f"Checksum mismatch for {name}")
            part.replace(path)
        print(f"Verified {name}", flush=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")
    Path(stream.name).replace(directory / "manifest.json")


def install(directory, requirement):
    manifest = json.loads((directory / "manifest.json").read_text())
    name, version = requirement.split("==")
    wheels = []
    for filename, digest in manifest.items():
        if not re.fullmatch(r"[A-Za-z0-9_.+!-]+\.whl", filename):
            raise ValueError(f"Invalid wheel filename: {filename}")
        path = directory / filename
        if not matches(path, digest):
            raise ValueError(f"Missing or damaged wheel: {path}. Rerun prepare.sh --wheelhouse.")
        wheels.append(str(path.resolve()))
    if not any(filename.split("-")[:2] == [name, version] for filename in manifest):
        raise ValueError(f"Wheelhouse is missing {requirement}")
    pip = [sys.executable, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check"]
    subprocess.run([*pip, "install", "--no-deps", "--no-index", *wheels], check=True)
    subprocess.run([*pip, "check"], check=True)


if __name__ == "__main__":
    try:
        mode, directory, argument = sys.argv[1:]
        {"prepare": prepare, "install": install}[mode](Path(directory), argument)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Wheelhouse error: {exc}")
