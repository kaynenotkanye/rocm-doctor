import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
import zipfile


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def wheel(root, name, version, tag):
    filename = f"{name}-{version}-{tag}.whl"
    path = root / filename
    info = f"{name}-{version}.dist-info"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{info}/METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
        archive.writestr(f"{info}/WHEEL", f"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: {tag}\n")
        archive.writestr(f"{info}/RECORD", "")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return f'{{url = "{path.as_uri()}", hashes = {{sha256 = "{digest}"}}}}'


class PreparationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bundle = self.root / "wheel house"
        self.env = {**os.environ, "PATH": str(self.root) + os.pathsep + os.environ["PATH"]}

    def script(self, name, body):
        path = self.root / name
        path.write_text("#!/bin/sh\nset -eu\n" + body)
        path.chmod(0o755)
        return path

    def invoke(self, *args, success=True):
        p = subprocess.run(args, env=self.env, capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode == 0, success, p.stdout + p.stderr)
        return p

    def resolve_fixture(self, packages):
        # Only AMD's pinned metadata package may be built. Keep the fixture offline.
        self.script("python3", 'if [ "$1 $2" = "-m pip" ]; then\n'
                    '  [ "$ROCM_SDK_TARGET_FAMILY" = gfx942 ]\n'
                    '  case "$*" in *"--no-cache-dir --no-deps --wheel-dir "*"rocm-10.0.0.tar.gz#sha256="*) exit 0;; esac\n'
                    '  exit 1\nfi\nexec ' + shlex.quote(sys.executable) + ' "$@"\n')
        lock = self.root / "fixture.toml"
        lock.write_text("\n".join(
            f'[[packages]]\nname = "{name}"\nversion = "{version}"\nwheels = [{", ".join(wheels)}]'
            for name, version, wheels in packages))
        self.script("uv", f'''for arg do
    if [ "$arg" = "-o" ]; then shift; cp {shlex.quote(str(lock))} "$1"; exit; fi
    shift
done
exit 1
''')

    def test_target_wheel_selection_and_retry(self):
        linux = wheel(self.root, "probe", "1", "cp312-cp312-manylinux_2_34_x86_64")
        mac = wheel(self.root, "probe", "1", "cp314-cp314-macosx_10_12_x86_64")
        other = wheel(self.root, "other", "1", "py3-none-any")
        self.resolve_fixture([("probe", "1", [mac, linux]), ("other", "1", [other])])
        other_path = self.root / "other-1-py3-none-any.whl"
        original = other_path.read_bytes()
        other_path.write_bytes(b"truncated")
        cmd = [SCRIPTS / "vllm/prepare.sh", "--wheelhouse", self.bundle]
        self.assertIn("Checksum mismatch", self.invoke(*cmd, success=False).stderr)
        self.assertFalse((self.bundle / "manifest.json").exists())
        # Retry must use the first verified wheel even when its source disappears.
        next(self.root.glob("*manylinux*.whl")).unlink()
        other_path.write_bytes(original)
        self.invoke(*cmd)
        manifest = json.loads((self.bundle / "manifest.json").read_text())
        self.assertEqual(set(manifest), {"probe-1-cp312-cp312-manylinux_2_34_x86_64.whl", other_path.name})

    def test_bundle_rejects_incomplete_lock_or_insufficient_disk_before_download(self):
        first = wheel(self.root, "first", "1", "py3-none-any")
        mac = wheel(self.root, "other", "1", "cp314-cp314-macosx_10_12_x86_64")
        cmd = [SCRIPTS / "vllm/prepare.sh", "--wheelhouse", self.bundle]
        self.resolve_fixture([("first", "1", [first]), ("other", "1", [mac])])
        self.assertIn("No target wheel for other", self.invoke(*cmd, success=False).stderr)
        self.assertEqual(list(self.bundle.iterdir()), [])
        too_large = first.replace("hashes =", f"size = {2**60}, hashes =")
        self.resolve_fixture([("first", "1", [too_large])])
        self.assertIn("Insufficient space", self.invoke(*cmd, success=False).stderr)
        self.assertEqual(list(self.bundle.iterdir()), [])

    def test_offline_install_in_fresh_venv(self):
        version = "0.34.0+rocm100"
        self.resolve_fixture([("vllm", version, [wheel(self.root, "vllm", version, "py3-none-any")])])
        self.invoke(SCRIPTS / "vllm/prepare.sh", "--wheelhouse", self.bundle)
        # Bypass only the Linux platform guard for this universal fixture wheel.
        python = self.script("target-python", 'if [ "$1 $2" = "-I -" ]; then cat >/dev/null; exit; fi\n'
                             + 'exec ' + shlex.quote(sys.executable) + ' "$@"\n')
        self.env["PYTHON_BIN"] = str(python)
        dest = self.root / "env"
        cmd = [SCRIPTS / "vllm/install.sh", "--wheelhouse", self.bundle, dest]
        archive = next(self.bundle.glob("*.whl"))
        contents = archive.read_bytes()
        archive.write_bytes(b"damaged")
        self.assertIn("damaged wheel", self.invoke(*cmd, success=False).stderr)
        archive.write_bytes(contents)
        # Retry with a new venv to exercise the normal creation path.
        self.invoke(*cmd[:-1], self.root / "fresh")
        python = self.root / "fresh/bin/python"
        result = self.invoke(python, "-c", "from importlib.metadata import version; print(version('vllm'))")
        self.assertEqual(result.stdout.strip(), version)
        self.assertFalse((python.parent / "uv").exists())

    def test_qwen_tokenizer_is_incremental(self):
        # Substitute tiny fixture digests while exercising the complete shell workflow.
        import re
        script = self.root / "fetch-qwen.sh"
        original = (SCRIPTS / "models/fetch-qwen.sh").read_text()
        script.write_text(re.sub(r'"([\w.]+) [a-f0-9]{64}"',
                                 lambda m: f'"{m[1]} {hashlib.sha256(m[1].encode()).hexdigest()}"', original))
        script.chmod(0o755)
        self.script("curl", '''while [ "$1" != "--output" ]; do shift; done
name=${3##*/}
printf '%s' "$name" > "$2"
echo "$name" >> "$FETCH_LOG"
''')
        log = self.root / "fetch.log"
        self.env["FETCH_LOG"] = str(log)
        dest = self.root / "qwen"
        self.invoke(script, dest)
        self.assertEqual(len(log.read_text().splitlines()), 4)
        log.write_text("")
        self.invoke(script, "--with-tokenizer", dest)
        self.assertEqual(set(log.read_text().splitlines()),
                         {"tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"})
        log.write_text("")
        self.invoke(script, "--check-only", "--with-tokenizer", dest)
        (dest / "merges.txt").unlink()
        (dest / "model.safetensors").write_bytes(b"corrupt")
        result = self.invoke(script, "--with-tokenizer", "--check-only", dest, success=False)
        self.assertIn("merges.txt", result.stderr)
        self.assertIn("model.safetensors", result.stderr)
        self.assertEqual((dest / "model.safetensors").read_bytes(), b"corrupt")
        missing = self.root / "absent"
        self.invoke(script, "--check-only", missing, success=False)
        self.assertFalse(missing.exists())
        self.assertEqual(log.read_text(), "")
