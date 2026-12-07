"""Drive the ComfyUI target through the CLI with a fake installation, fake torch, and a fake ComfyUI server."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from rocm_doctor import cli, comfyui
from rocm_doctor.comfyui_worker import evaluate
from test_cli import core_report
from test_pytorch import FAKE_TORCH

COMMIT = "0123456789abcdef0123456789abcdef01234567"

FAKE_MANAGEMENT = """
import os
from enum import Enum

import torch

case = os.environ["COMFY_CASE"]
if case == "comfy-import":
    raise ImportError("No module named 'comfy_dependency'")


class Device:
    def __init__(self, kind, index):
        self.type, self.index = kind, index

    def __str__(self):
        return self.type if self.index is None else f"{self.type}:{self.index}"


VRAMState = Enum("VRAMState", "NORMAL_VRAM")
CPUState = Enum("CPUState", "GPU CPU")
vram_state = VRAMState.NORMAL_VRAM
cpu_state = CPUState.CPU if case == "cpu" else CPUState.GPU


def get_torch_device():
    return Device("cpu", None) if case == "cpu" else Device("cuda", 0)


def get_torch_device_name(device):
    return f"{device} AMD device 0 : native"


def get_total_memory(device):
    return 4096


def is_amd():
    return True
"""

FAKE_SERVER = """
import json
import os
import signal
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

case = os.environ["SERVER_CASE"]
args = sys.argv[1:]
install = os.path.dirname(os.path.abspath(__file__))
if "--disable-all-custom-nodes" not in args or args[args.index("--listen") + 1] != "127.0.0.1":
    sys.exit("unexpected launch flags")
for flag in ("--user-directory", "--input-directory", "--output-directory", "--temp-directory"):
    directory = args[args.index(flag) + 1]
    if not os.path.isdir(directory) or directory.startswith(install):
        sys.exit(f"bad {flag}")
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
with open(os.environ["SERVER_PIDS"], "a") as pids:
    pids.write(f"{os.getpid()}\\n{child.pid}\\n")
print("Total VRAM 4096 MB", flush=True)
if case == "crash":
    print("RuntimeError: server failed to start", flush=True)
    sys.exit(1)
if case == "stubborn":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
if case == "hang":
    time.sleep(600)
port = int(args[args.index("--port") + 1])
device = dict(name="cuda:0 AMD device 0 : native", type="cuda", index=0, vram_total=4096, vram_free=4000)
if case == "cpu":
    device = dict(name="cpu", type="cpu", index=None, vram_total=0, vram_free=0)
stats = dict(system=dict(comfyui_version="0.9.0", pytorch_version="test", python_version="3.12",
                         argv=[os.path.abspath(__file__)] + ([] if case == "argv" else args)),
             devices=[] if case == "no-devices" else [device])


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"not json" if case == "garbage" else json.dumps(stats).encode()
        self.send_response(200 if self.path == "/system_stats" else 404)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


time.sleep(0.3)
HTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""

FAKE_PACKAGING = """
class InvalidRequirement(Exception):
    pass


class Specifier:
    def __init__(self, text):
        self.text = text

    def __bool__(self):
        return bool(self.text)

    def contains(self, version, prereleases=True):
        minimum = self.text.removeprefix(">=")
        return tuple(map(int, version.split("."))) >= tuple(map(int, minimum.split(".")))


class Requirement:
    def __init__(self, text):
        name, _, minimum = text.partition(">=")
        if not name.isidentifier():
            raise InvalidRequirement(text)
        self.name, self.specifier, self.marker = name, Specifier(minimum and ">=" + minimum), None
"""


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def snapshot(root):
    return sorted(str(path.relative_to(root)) for path in root.rglob("*"))


class ComfyUiTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name)
        self.site = base / "site"
        write(self.site / "torch.py", FAKE_TORCH)
        for name, version in (("fixturepkg", "1.5"), ("otherpkg", "2.0")):
            write(self.site / f"{name}-{version}.dist-info/METADATA",
                  f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
        self.packaging = base / "packaging-site"
        write(self.packaging / "packaging/__init__.py", "__version__ = 'fixture'\n")
        write(self.packaging / "packaging/requirements.py", FAKE_PACKAGING)
        self.install = base / "ComfyUI"
        write(self.install / "main.py", FAKE_SERVER)
        write(self.install / "comfy/__init__.py", "")
        write(self.install / "comfy/model_management.py", FAKE_MANAGEMENT)
        write(self.install / "comfyui_version.py", '__version__ = "0.9.0"\n')
        write(self.install / "requirements.txt", "# base requirements\nfixturepkg>=1.0\notherpkg\n")
        write(self.install / ".git/HEAD", "ref: refs/heads/master\n")
        write(self.install / ".git/refs/heads/master", COMMIT + "\n")
        write(self.install / ".git/packed-refs",
              f"# pack-refs with: peeled\n{'f' * 40} refs/tags/v0.9.0\n^{COMMIT}\n")
        self.pids = base / "pids"
        self.env = dict(PYTHONPATH=str(self.site), ROCM_TEST_TORCH="ready", COMFY_CASE="ready",
                        SERVER_CASE="ready", SERVER_PIDS=str(self.pids))

    def run_cli(self, deep=True, server_timeout=15):
        args = ["--target", "comfyui", "--target-path", str(self.install), "--python", sys.executable, "--json"]
        with patch.dict(os.environ, self.env), patch.object(cli, "diagnose", side_effect=core_report), \
                patch.object(comfyui, "SERVER_TIMEOUT", server_timeout), patch.object(comfyui, "STOP_TIMEOUT", 2), \
                redirect_stdout(io.StringIO()) as out:
            code = cli.main(args + (["--deep"] if deep else []))
        report = json.loads(out.getvalue())
        return code, {f["id"]: f for f in report["findings"]}, report

    def assert_server_stopped(self):
        pids = [int(line) for line in self.pids.read_text().split()] if self.pids.exists() else []
        deadline = time.monotonic() + 5
        for pid in pids:
            while True:
                try:
                    os.kill(pid, 0)
                except (ProcessLookupError, PermissionError):
                    break
                if time.monotonic() > deadline:
                    self.fail(f"process {pid} still running")
                try:
                    os.waitpid(pid, os.WNOHANG)
                except ChildProcessError:
                    pass
                time.sleep(0.05)

    def test_default_run(self):
        # Hide any packaging the host interpreter has, such as Ubuntu's python3-packaging in dist-packages.
        blocker = Path(self.site).parent / "no-packaging"
        write(blocker / "packaging.py", "raise ImportError('hidden by the test')\n")
        self.env["PYTHONPATH"] = os.pathsep.join((str(blocker), self.env["PYTHONPATH"]))
        code, findings, report = self.run_cli(deep=False)
        self.assertEqual(code, 0, findings)
        self.assertEqual(report["verification_level"], "configuration-and-enumeration")
        installation = report["comfyui"]["installation"]
        self.assertEqual(installation["version"], "0.9.0")
        self.assertEqual(installation["revision"], dict(commit=COMMIT, branch="master", tags=["v0.9.0"]))
        self.assertEqual(findings["comfyui.installation"]["status"], "PASS")
        self.assertEqual(findings["comfyui.dependencies"]["status"], "PASS")
        # Without packaging, the version range on fixturepkg cannot be checked.
        self.assertEqual(findings["comfyui.coverage"]["status"], "WARN")
        self.assertIn("packaging is not installed", findings["comfyui.coverage"]["message"])
        self.assertEqual(findings["comfyui.functional"]["status"], "SKIP")
        self.assertNotIn("comfyui.server", findings)
        self.assertFalse(self.pids.exists())

    def test_versions_checked_with_packaging(self):
        self.env["PYTHONPATH"] += os.pathsep + str(self.packaging)
        code, findings, report = self.run_cli(deep=False)
        self.assertEqual(code, 0, findings)
        self.assertNotIn("comfyui.coverage", findings)
        write(self.install / "requirements.txt", "fixturepkg>=2.0\notherpkg\nabsentpkg\n")
        code, findings, report = self.run_cli(deep=False)
        self.assertEqual(code, 1)
        self.assertEqual(findings["comfyui.dependencies"]["status"], "FAIL")
        self.assertEqual(findings["comfyui.dependencies"]["evidence"],
                         ["missing: absentpkg", "incompatible: fixturepkg>=2.0 (installed 1.5)"])

    def test_invalid_installation(self):
        for change in ("missing-directory", "not-comfyui"):
            with self.subTest(change=change):
                if change == "missing-directory":
                    target = self.install
                    self.install = self.install.parent / "absent"
                else:
                    (self.install / "comfy/model_management.py").unlink()
                code, findings, report = self.run_cli()
                self.assertEqual(code, 1)
                self.assertEqual(findings["comfyui.installation"]["status"], "FAIL")
                for key in ("dependencies", "device", "computation", "server"):
                    self.assertEqual(findings[f"comfyui.{key}"]["status"], "SKIP")
                if change == "missing-directory":
                    self.install = target

    def test_cpu_only_pytorch(self):
        self.env["ROCM_TEST_TORCH"] = "cpu"
        code, findings, _ = self.run_cli()
        self.assertEqual(code, 1)
        self.assertEqual(findings["pytorch.backend"]["status"], "FAIL")
        self.assertEqual(findings["comfyui.device"]["status"], "SKIP")
        self.assertEqual(findings["comfyui.server"]["status"], "SKIP")

    def test_deep_success(self):
        before = snapshot(self.install)
        code, findings, report = self.run_cli()
        self.assertEqual(code, 0, findings)
        self.assertEqual(report["verification_level"], "functional-comfyui")
        for key in ("installation", "dependencies", "device", "computation", "server"):
            self.assertEqual(findings[f"comfyui.{key}"]["status"], "PASS", findings[f"comfyui.{key}"])
        details = report["comfyui"]
        self.assertEqual(details["device"]["device"], "cuda:0")
        self.assertEqual(details["device"]["vram_state"], "NORMAL_VRAM")
        self.assertEqual(details["computation"]["outcome"], "ready")
        self.assertEqual(details["server"]["devices"][0]["type"], "cuda")
        self.assertIn("Total VRAM 4096 MB", details["server"]["log_tail"])
        self.assert_server_stopped()
        self.assertEqual(snapshot(self.install), before)

    def test_device_selection_failures(self):
        for case, status in (("cpu", "FAIL"), ("comfy-import", "FAIL")):
            with self.subTest(case=case):
                self.env["COMFY_CASE"] = case
                code, findings, report = self.run_cli()
                self.assertEqual(code, 1)
                self.assertEqual(findings["comfyui.device"]["status"], status)
                self.assertEqual(findings["comfyui.computation"]["status"], "SKIP")
                self.assertEqual(report["comfyui"]["device"]["outcome"], case)
                self.assert_server_stopped()

    def test_failed_computation(self):
        self.env["ROCM_TEST_TORCH"] = "gradient"
        code, findings, _ = self.run_cli()
        self.assertEqual(code, 1)
        self.assertEqual(findings["comfyui.computation"]["status"], "FAIL")

    def test_server_outcomes(self):
        cases = {"crash": (1, "FAIL"), "hang": (3, "ERROR"), "garbage": (3, "ERROR"), "cpu": (1, "FAIL"),
                 "no-devices": (3, "ERROR"), "argv": (3, "ERROR"), "stubborn": (0, "PASS")}
        for case, (code_expected, status) in cases.items():
            with self.subTest(case=case):
                self.env["SERVER_CASE"] = case
                if self.pids.exists():
                    self.pids.unlink()
                code, findings, report = self.run_cli(server_timeout=3 if case == "hang" else 15)
                self.assertEqual(code, code_expected, findings)
                self.assertEqual(findings["comfyui.server"]["status"], status)
                if case == "crash":
                    self.assertIn("RuntimeError: server failed to start", findings["comfyui.server"]["evidence"])
                self.assert_server_stopped()


class Requirements(unittest.TestCase):
    def test_without_packaging(self):
        cases = {
            "-r other.txt": ("unresolved", None),
            "https://example.invalid/pkg.whl": ("unresolved", None),
            "absent-package-for-rocm-doctor": ("missing", "absent-package-for-rocm-doctor"),
            "absent-package-for-rocm-doctor>=1; sys_platform == 'linux'": ("missing", "absent-package-for-rocm-doctor"),
            "!!!": ("unresolved", None),
        }
        for text, (status, name) in cases.items():
            with self.subTest(text=text):
                entry = evaluate(text)
                self.assertEqual(entry["status"], status)
                self.assertEqual(entry.get("name"), name)


class Revision(unittest.TestCase):
    def test_detached_and_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertIsNone(comfyui.git_revision(root))
            write(root / ".git/HEAD", COMMIT + "\n")
            write(root / ".git/refs/tags/v1", COMMIT + "\n")
            self.assertEqual(comfyui.git_revision(root), dict(commit=COMMIT, branch=None, tags=["v1"]))
            write(root / ".git/HEAD", "garbage\n")
            self.assertIsNone(comfyui.git_revision(root))
