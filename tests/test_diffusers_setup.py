import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
import venv


REPO = Path(__file__).resolve().parents[1]
INSTALL = REPO / "scripts/diffusers/install.sh"
FETCH = REPO / "scripts/models/fetch-bk-sdm.sh"


class DiffusersInstallTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.venv = self.root / "test venv"
        venv.EnvBuilder().create(self.venv)
        packages = Path(subprocess.check_output(
            [self.venv / "bin/python", "-I", "-c",
             "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True,
        ).strip())
        (packages / "torch.py").write_text(
            "import os\n"
            "from pathlib import Path\n"
            "from types import SimpleNamespace\n"
            "__version__ = '2.14.1+rocm7.2'\n"
            "if 'TEST_REPLACE_TORCH' in os.environ and Path(os.environ['TEST_PIP_LOG']).exists():\n"
            "    __version__ = '2.14.2'\n"
            "version = SimpleNamespace(hip=os.environ.get('TEST_HIP', '7.2'))\n"
            "cuda = SimpleNamespace(is_available=lambda: 'TEST_NO_GPU' not in os.environ, "
            "get_device_name=lambda index: 'Fake MI300X')\n"
        )
        pip = packages / "pip"
        pip.mkdir()
        (pip / "__init__.py").touch()
        (pip / "__main__.py").write_text(
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "constraint = Path(sys.argv[sys.argv.index('--constraint') + 1])\n"
            "Path(os.environ['TEST_PIP_LOG']).write_text(json.dumps(sys.argv[1:]) + '\\n' "
            "+ constraint.read_text())\n"
        )
        pipeline = packages / "diffusers/pipelines/stable_diffusion"
        pipeline.mkdir(parents=True)
        (packages / "diffusers/__init__.py").write_text("__version__ = '0.40.0'\n")
        (packages / "transformers.py").write_text("__version__ = '5.0.0'\n")
        (pipeline / "pipeline_stable_diffusion.py").write_text("class StableDiffusionPipeline: pass\n")
        self.log = self.root / "pip.log"

    def run_installer(self, **env):
        return subprocess.run(
            [INSTALL, self.venv.name, "0.40.0"], cwd=self.root,
            env={**os.environ, "TEST_PIP_LOG": str(self.log), **env},
            capture_output=True, text=True,
        )

    def test_installs_with_constraint_and_reports_pipeline_and_gpu(self):
        result = self.run_installer()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("StableDiffusionPipeline | GPU: Fake MI300X", result.stdout)
        args, constraint = self.log.read_text().splitlines()
        self.assertEqual(json.loads(args)[-2:], ["diffusers==0.40.0", "transformers"])
        self.assertEqual(constraint, "torch==2.14.1+rocm7.2")

    def test_rejects_cpu_pytorch_before_installing(self):
        result = self.run_installer(TEST_HIP="")
        self.assertEqual(result.returncode, 1)
        self.assertIn("has no HIP support", result.stderr)
        self.assertFalse(self.log.exists())

    def test_reports_invisible_gpu_after_installing(self):
        result = self.run_installer(TEST_NO_GPU="1")
        self.assertEqual(result.returncode, 1)
        self.assertIn("cannot see a GPU", result.stderr)
        self.assertTrue(self.log.exists())

    def test_rejects_changed_pytorch_after_installing(self):
        result = self.run_installer(TEST_REPLACE_TORCH="1")
        self.assertEqual(result.returncode, 1)
        self.assertIn("PyTorch changed to 2.14.2", result.stderr)


class DiffusersFetchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.destination = self.root / "model dir"
        self.log = self.root / "curl.log"
        self.script = self.root / FETCH.name

        # Substitute fixture digests and exercise the real shell, file handling, and checksum tool.
        def fixture_digest(entry):
            name = entry[1]
            digest = hashlib.sha256(name.encode()).hexdigest()
            return f'"{name} {digest}"'

        source, self.file_count = re.subn(r'"([^"\s]+) [0-9a-f]{64}"', fixture_digest, FETCH.read_text())
        self.assertEqual(self.file_count, 13)
        self.script.write_text(source)
        curl = self.root / "curl"
        curl.write_text(
            '#!/usr/bin/env bash\n'
            'set -eu\n'
            'while [[ $1 != --output ]]; do shift; done\n'
            '[[ $3 == https://huggingface.co/nota-ai/bk-sdm-v2-tiny/resolve/68277af553777858cd47e133f92e4db47321bc74/* ]]\n'
            'name=${3#*/68277af553777858cd47e133f92e4db47321bc74/}\n'
            'printf "%s\\n" "$name" >> "$TEST_CURL_LOG"\n'
            'printf "%s" "${TEST_CORRUPT:-$name}" > "$2"\n'
            'exit "${TEST_CURL_EXIT:-0}"\n'
        )
        curl.chmod(0o755)

    def run_fetcher(self, **env):
        return subprocess.run(
            ["bash", self.script, self.destination.name], cwd=self.root,
            env={**os.environ, "PATH": f"{self.root}:{os.environ['PATH']}",
                 "TEST_CURL_LOG": str(self.log), **env},
            capture_output=True, text=True,
        )

    def test_stages_all_files_and_reuses_verified_copies(self):
        result = self.run_fetcher()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.log.read_text().splitlines()), self.file_count)
        self.log.unlink()
        model_index = self.destination / "model_index.json"
        model_index.write_text("damaged")
        result = self.run_fetcher()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.log.read_text().splitlines(), ["model_index.json"])
        self.assertEqual(model_index.read_text(), "model_index.json")

    def test_failed_downloads_leave_no_model_or_partial_file(self):
        for env in ({"TEST_CORRUPT": "damaged"}, {"TEST_CURL_EXIT": "22"}):
            with self.subTest(env=env):
                result = self.run_fetcher(**env)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(list(self.destination.iterdir()), [])
                if "TEST_CORRUPT" in env:
                    self.assertIn("Checksum mismatch", result.stderr)


SESSION = REPO / "scripts/droplet/mvp7-session.sh"
STUB = """#!/usr/bin/env bash
label="$(basename "$(dirname "$0")")/${0##*/}"
printf '%s %s\\n' "$label" "$*" >> "$TEST_CALLS"
if [[ $label == "${TEST_FAIL:-}" ]]; then
    printf 'stub failure in %s\\n' "$label" >&2
    exit 1
fi
if [[ $label == diffusers/measure.sh ]]; then
    printf 'PASS  versions  0.1s  {}\\nFAIL  layers  0.2s  RuntimeError: fixture\\nSUMMARY {}\\n'
fi
"""
DOCTOR = """import json, os, sys
with open(os.environ['TEST_CALLS'], 'a') as calls:
    hidden = os.environ.get('HIP_VISIBLE_DEVICES')
    calls.write('doctor ' + ' '.join(sys.argv[1:]) + (f' hidden={hidden}' if hidden else '') + '\\n')
findings = [{'id': 'diffusers.functional', 'status': 'FAIL', 'message': 'fixture failure', 'evidence': ['detail']}]
print(json.dumps({'verdict': 'FAIL' if '--deep' in sys.argv else 'PASS', 'verification_level': 'fixture',
                  'summary': 'fixture summary', 'findings': findings if '--deep' in sys.argv else []}))
"""


class DiffusersSessionTests(unittest.TestCase):
    """Run the droplet session script in a copy of the repository layout with stubbed steps."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.repo = self.root / "repo copy"
        session = self.repo / "scripts/droplet/mvp7-session.sh"
        session.parent.mkdir(parents=True)
        session.write_text(SESSION.read_text())
        session.chmod(0o755)
        self.session = session
        for name in ("pytorch/install.sh", "diffusers/install.sh", "diffusers/measure.sh",
                     "models/fetch-bk-sdm.sh"):
            stub = self.repo / "scripts" / name
            stub.parent.mkdir(parents=True, exist_ok=True)
            stub.write_text(STUB)
            stub.chmod(0o755)
        doctor = self.repo / "src/rocm_doctor"
        doctor.mkdir(parents=True)
        (doctor / "__init__.py").touch()
        (doctor / "__main__.py").write_text(DOCTOR)
        self.venv = self.root / "venv dir"
        python = self.venv / "bin/python"
        python.parent.mkdir(parents=True)
        python.write_text("#!/usr/bin/env bash\nprintf 'fixture==1.0\\n'\n")
        python.chmod(0o755)
        self.model = self.root / "model dir"
        self.calls = self.root / "calls.log"

    def run_session(self, **env):
        result = subprocess.run(
            [self.session, str(self.model)], cwd=self.root,
            env={**os.environ, "TEST_CALLS": str(self.calls), "VENV_DIR": str(self.venv),
                 "DIFFUSERS_VERSION": "0.40.0", **env},
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        logs = sorted((self.repo / "session-logs").glob("mvp7-*.tar.gz"))
        self.assertEqual(len(logs), 1)
        return result.stdout, self.calls.read_text().splitlines()

    def log_dir(self):
        return next(path for path in (self.repo / "session-logs").glob("mvp7-*") if path.is_dir())

    def test_runs_every_step_in_order_and_archives_logs(self):
        output, calls = self.run_session()
        python = f"{self.venv}/bin/python"
        self.assertEqual(calls, [
            f"pytorch/install.sh {self.venv}",
            f"diffusers/install.sh {self.venv} 0.40.0",
            f"models/fetch-bk-sdm.sh {self.model}",
            "doctor --json",
            f"doctor --target diffusers --python {python} --json",
            f"doctor --target diffusers --python {python} --deep --model {self.model} --json",
            f"doctor --target diffusers --python {python} --deep --model {self.model} --json",
            f"doctor --target diffusers --python {python} --deep --model {self.log_dir()}/no-such-model --json",
            f"doctor --target diffusers --python {python} --deep --model {self.model} --json hidden=-1",
            f"doctor --target peft --python {python} --deep --mode lora --json",
            f"diffusers/measure.sh {self.model} {self.venv}",
        ])
        summary = output.split("\nSummary:\n")[1]
        self.assertEqual(len([line for line in summary.splitlines() if " exit " in line]), 14)
        self.assertIn("verdict FAIL | fixture | fixture summary", output)
        self.assertIn("[FAIL] diffusers.functional: fixture failure", output)
        self.assertIn("FAIL  layers  0.2s  RuntimeError: fixture", output)
        freeze = self.log_dir() / "14-pip-freeze.log"
        self.assertEqual(freeze.read_text(), "fixture==1.0\n")

    def test_continues_after_a_failed_step(self):
        output, calls = self.run_session(TEST_FAIL="diffusers/install.sh")
        self.assertRegex(output, r"04-diffusers-install +exit 1 ")
        self.assertIn("stub failure in diffusers/install.sh", output)
        self.assertEqual(len(calls), 11)
        self.assertEqual(calls[-1], f"diffusers/measure.sh {self.model} {self.venv}")


class DiffusersMeasureTests(unittest.TestCase):
    def test_rejects_missing_model_and_python(self):
        script = REPO / "scripts/diffusers/measure.sh"
        with tempfile.TemporaryDirectory() as temp:
            result = subprocess.run([script, temp, temp], capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn("No model_index.json", result.stderr)
            Path(temp, "model_index.json").write_text("{}")
            result = subprocess.run([script, temp, temp], capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn("Python not found", result.stderr)
        result = subprocess.run([script], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
