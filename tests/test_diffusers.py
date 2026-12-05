"""Diffusers CLI and subprocess coverage using fake workload packages."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import venv

from rocm_doctor import cli
from rocm_doctor.diffusers import COMPONENTS, MODEL_FILES, run_diffusers_probe
from test_cli import core_report
from test_pytorch import FAKE_TORCH


DIFFUSERS_TORCH = """
from contextlib import nullcontext
float16 = 'float16'
inference_mode = nullcontext
cuda.OutOfMemoryError = type('OutOfMemoryError', (RuntimeError,), {})

class Device(str):
    @property
    def type(self):
        return self.split(':')[0]

def device(kind, index):
    return Device(f'{kind}:{index}')

def zeros(shape, device, dtype):
    return SimpleNamespace(shape=shape, device=device)

def tensor(value, device):
    return SimpleNamespace(device=device, value=value)

def isfinite(output):
    return SimpleNamespace(all=lambda: SimpleNamespace(item=lambda: output.finite))
"""

PIPELINE_SOURCE = """
import json
import os
from pathlib import Path
from types import SimpleNamespace
import torch

case = os.environ['ROCM_TEST_DIFFUSERS']
if case == 'broken-pipeline':
    raise ModuleNotFoundError('missing transformers dependency')

class StableDiffusionPipeline:
    @classmethod
    def from_pretrained(cls, path, **options):
        assert os.environ['HF_HUB_OFFLINE'] == '1'
        assert os.environ['TRANSFORMERS_OFFLINE'] == '1'
        assert os.environ['HF_HUB_DISABLE_TELEMETRY'] == '1'
        assert options == dict(local_files_only=True, use_safetensors=True, variant='fp16', torch_dtype=torch.float16)
        directory = Path(path)
        assert not (directory / 'pipeline.py').exists()
        assert not (directory / 'unet' / 'diffusion_pytorch_model.bin').exists()
        assert (directory / 'unet' / 'diffusion_pytorch_model.fp16.safetensors').is_symlink()
        assert json.loads((directory / 'model_index.json').read_text())['_class_name'] == cls.__name__
        if case == 'bad-weights':
            raise ValueError('cannot decode weights')
        return SimpleNamespace(unet=UNet())

class UNet:
    config = SimpleNamespace(in_channels=4, sample_size=64, cross_attention_dim=1024)

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self

    def parameters(self):
        return iter([SimpleNamespace(device=self.device)])

    def __call__(self, latent, timestep, encoder_hidden_states):
        assert timestep.value == 0
        assert encoder_hidden_states.shape == (1, 1, 1024)
        if case == 'oom':
            raise torch.cuda.OutOfMemoryError('allocation failed')
        device = {'cpu': torch.Device('cpu'), 'wrong-device': torch.device('cuda', 1),
                  'unknown-device': None}.get(case, self.device)
        shape = (1, 2) if case == 'wrong-shape' else latent.shape
        return SimpleNamespace(sample=SimpleNamespace(shape=shape, device=device, finite=case != 'non-finite'))
"""


class DiffusersTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory(prefix="rocm doctor diffusers ")
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        version = f"python{sys.version_info.major}.{sys.version_info.minor}"
        cls.interpreters = {}
        for name in ("full", "no diffusers"):
            environment = root / name
            venv.create(environment, symlinks=True)
            cls.interpreters[name] = str(environment / "bin/python")
            packages = environment / "lib" / version / "site-packages"
            (packages / "torch.py").write_text(FAKE_TORCH + DIFFUSERS_TORCH)
            if name == "full":
                pipeline = packages / "diffusers/pipelines/stable_diffusion"
                pipeline.mkdir(parents=True)
                (packages / "diffusers/__init__.py").write_text(
                    "import os\nif os.environ['ROCM_TEST_DIFFUSERS'] == 'broken-package':\n"
                    "    raise ImportError('broken package dependency')\n__version__ = 'test'\n"
                )
                (pipeline / "pipeline_stable_diffusion.py").write_text(PIPELINE_SOURCE)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.model = Path(temp.name) / "local model"
        for name in MODEL_FILES:
            path = self.model / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture")
        self.index = self.model / "model_index.json"
        self.index.write_text(json.dumps({"_class_name": "StableDiffusionPipeline", **COMPONENTS}))
        (self.model / "pipeline.py").write_text("raise RuntimeError('model-supplied code')")
        (self.model / "unet/diffusion_pytorch_model.bin").touch()

    def run_cli(self, *args, case="ready", torch="ready", environment="full"):
        with (patch.dict(os.environ, {"ROCM_TEST_DIFFUSERS": case, "ROCM_TEST_TORCH": torch}),
              patch.object(cli, "diagnose", return_value=core_report()), redirect_stdout(io.StringIO()) as out):
            code = cli.main(["--target", "diffusers", "--python", self.interpreters[environment], *args])
        return code, out.getvalue()

    def report(self, *args, **options):
        code, output = self.run_cli("--json", *args, **options)
        report = json.loads(output)
        self.assertEqual(code, report["exit_code"])
        findings = {finding["id"]: finding for finding in report["findings"]}
        return code, report, findings

    def test_default_environment_and_text(self):
        code, report, findings = self.report()
        self.assertEqual(code, 0)
        self.assertEqual(report["pytorch"]["python"]["executable"], self.interpreters["full"])
        self.assertEqual(findings["diffusers.environment"]["status"], "PASS")
        self.assertEqual(report["diffusers"]["environment"]["version"], "test")
        self.assertIsNone(report["diffusers"]["model"])
        self.assertFalse(findings["diffusers.functional"]["required"])
        code, text = self.run_cli()
        self.assertEqual(code, 0)
        self.assertIn("StableDiffusionPipeline", text)
        self.assertIn("Configuration and enumeration verdict: ready", text)

    def test_absent_and_broken_dependencies_are_distinct(self):
        for env, case, outcome in (("no diffusers", "ready", "absent"), ("full", "broken-package", "import"),
                                   ("full", "broken-pipeline", "pipeline-import")):
            with self.subTest(case=case, environment=env):
                code, report, findings = self.report(environment=env, case=case)
                self.assertEqual(code, 1)
                self.assertEqual(report["diffusers"]["environment"]["outcome"], outcome)
                self.assertEqual(findings["diffusers.environment"]["status"], "FAIL")

    def test_cpu_torch_skips_deep_probe(self):
        code, report, findings = self.report("--deep", "--model", str(self.model), torch="cpu")
        self.assertEqual(code, 1)
        self.assertIsNone(report["diffusers"]["functional"])
        self.assertEqual(findings["pytorch.backend"]["status"], "FAIL")
        self.assertEqual(findings["diffusers.load"]["status"], "SKIP")

    def test_rejects_missing_weights_and_unsupported_pipeline(self):
        name = "unet/diffusion_pytorch_model.fp16.safetensors"
        (self.model / name).unlink()
        code, _, findings = self.report("--deep", "--model", str(self.model))
        self.assertEqual(code, 1)
        self.assertIn(name, findings["diffusers.model"]["evidence"][0])
        self.assertEqual(findings["diffusers.load"]["status"], "SKIP")
        self.index.write_text('{"_class_name": "CustomPipeline"}')
        code, _, findings = self.report("--deep", "--model", str(self.model))
        self.assertEqual(code, 1)
        self.assertIn("Unsupported pipeline class", findings["diffusers.model"]["message"])

    def test_worker_outcomes(self):
        cases = [("ready", 0, "ready", "PASS"), ("bad-weights", 1, "load", "FAIL"),
                 ("cpu", 1, "cpu-fallback", "PASS"), ("wrong-device", 1, "placement", "PASS"),
                 ("wrong-shape", 1, "shape", "PASS"), ("non-finite", 1, "non-finite", "PASS"),
                 ("oom", 1, "oom", "PASS"), ("unknown-device", 3, "indeterminate", "PASS")]
        for case, expected_code, outcome, load_status in cases:
            with self.subTest(case=case):
                code, report, findings = self.report("--deep", "--model", str(self.model), case=case)
                self.assertEqual(code, expected_code, findings)
                self.assertEqual(report["verification_level"], "functional-diffusers")
                self.assertEqual(report["diffusers"]["functional"]["outcome"], outcome)
                self.assertEqual(findings["diffusers.load"]["status"], load_status)

    def test_timeout_is_indeterminate_and_temporary_layout_is_removed(self):
        layouts = []

        def probe(executable, mode, *args, timeout):
            if mode == "inspect":
                return run_diffusers_probe(executable, mode, timeout=timeout)
            layouts.append(Path(args[1]))
            with patch("rocm_doctor.pytorch.files") as files:
                files.return_value.joinpath.return_value.read_text.return_value = "import time; time.sleep(10)"
                return run_diffusers_probe(executable, mode, *args, timeout=0.1)

        def check(report, interpreter, model):
            from rocm_doctor.diffusers import check_diffusers
            check_diffusers(report, interpreter, model=model, probe=probe)

        with patch.object(cli, "check_diffusers", check):
            code, _, findings = self.report("--deep", "--model", str(self.model))
        self.assertEqual(code, 3)
        self.assertIn("timed out", findings["diffusers.functional"]["message"])
        self.assertEqual(len(layouts), 1)
        self.assertFalse(layouts[0].exists())
