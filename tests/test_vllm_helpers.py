import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import venv

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts/vllm"


class VllmHelpers(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.destination = self.root / "workload env"

    def invoke(self, script, **overrides):
        return subprocess.run([SCRIPTS / script, self.destination], text=True, capture_output=True,
                              env={**os.environ, **overrides}, timeout=15)

    def test_unrelated_directory_is_preserved(self):
        self.destination.mkdir()
        result = self.invoke("install.sh")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Choose a new directory", result.stderr)
        self.assertEqual(list(self.destination.iterdir()), [])

    @unittest.skipIf(sys.platform == "linux" and sys.version_info[:2] == (3, 12),
                     "This interpreter may match the target")
    def test_incompatible_python_fails_before_creating_environment(self):
        result = self.invoke("install.sh", PYTHON_BIN=sys.executable)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("CPython 3.12", result.stderr)
        self.assertFalse(self.destination.exists())

    def test_installer_creates_environment_and_retries_failed_resolution(self):
        # Stand in for the target interpreter and uv. The production script constructs
        # the venv path and every resolver argument, including the exact ROCm variant.
        python = self.root / "python3.12"
        python.write_text("""#!/bin/sh
set -eu
case "$1 $2" in
    "-m venv")
        mkdir -p "$3/bin"
        cp "$0" "$3/bin/python"
        cp "$0" "$3/bin/pip" ;;
    "-I -m")
        cp "$TEST_UV" "$(dirname "$0")/uv" ;;
    "-I -") cat >/dev/null ;;
    "-I -c") exit 0 ;;
    *) exit 2 ;;
esac
""")
        python.chmod(0o755)
        uv = self.root / "uv"
        uv.write_text('#!/bin/sh\nprintf "%s\\n" "$@" >> "$TEST_LOG"\nexit "${TEST_RC:-0}"\n')
        uv.chmod(0o755)
        log = self.root / "args"
        env = dict(PYTHON_BIN=str(python), TEST_UV=str(uv), TEST_LOG=str(log))
        result = self.invoke("install.sh", **env, TEST_RC="7")
        self.assertEqual(result.returncode, 7, result.stderr)
        result = self.invoke("install.sh", **env)
        self.assertEqual(result.returncode, 0, result.stderr)
        args = log.read_text().splitlines()
        self.assertEqual(args.count("vllm==0.34.0+rocm100"), 2)
        self.assertIn("https://wheels.vllm.ai/rocm/0.34.0/rocm100/", args)
        self.assertEqual(args[-4:], ["pip", "check", "--python", str(self.destination / "bin/python")])

    def test_verifier_uses_selected_interpreter_and_reports_failures(self):
        venv.EnvBuilder(with_pip=False).create(self.destination)
        python = self.destination / "bin/python"
        site = Path(subprocess.check_output(
            [python, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True).strip())
        (site / "torch.py").write_text("""
import os
from types import SimpleNamespace
__version__ = 'torch-fixture'
version = SimpleNamespace(hip='10' if os.environ['CASE'] != 'cpu' else None)
cuda = SimpleNamespace(is_available=lambda: os.environ['CASE'] != 'hidden',
                      device_count=lambda: 1, get_device_name=lambda i: 'fixture GPU')
""")
        (site / "triton.py").write_text("__version__ = 'triton-fixture'\n")
        (site / "vllm").mkdir()
        (site / "vllm/__init__.py").write_text(
            "import os\nassert os.environ['HF_HUB_OFFLINE'] == '1'\n__version__ = 'vllm-fixture'\n")
        (site / "vllm/platforms.py").write_text(
            "import os\nclass Platform:\n    def is_rocm(self): return os.environ['CASE'] != 'wrong'\n"
            "current_platform = Platform()\n")
        for case, code, message in (("ready", 0, "GPU 0: fixture GPU"), ("hidden", 1, "No HIP GPU"),
                                    ("cpu", 1, "HIP build"), ("wrong", 1, "vLLM ROCm platform")):
            with self.subTest(case=case):
                result = self.invoke("verify.sh", CASE=case)
                self.assertEqual(result.returncode, code, result.stderr)
                self.assertIn(message, result.stdout + result.stderr)
        (site / "triton.py").unlink()
        result = self.invoke("verify.sh", CASE="ready")
        self.assertEqual(result.returncode, 1)
        self.assertIn("triton", result.stderr)
