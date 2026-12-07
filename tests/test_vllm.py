"""Exercise CLI verdicts and the isolated worker with fixture workload packages."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from rocm_doctor import cli, vllm
from test_cli import core_report
from test_pytorch import FAKE_TORCH


class VllmCli(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "torch.py").write_text(FAKE_TORCH)
        (self.root / "triton.py").write_text("__version__ = 'fixture'")
        self.pkg = self.root / "vllm"
        self.pkg.mkdir()
        (self.pkg / "platforms.py").write_text("""
import os
class Platform:
    def is_rocm(self):
        return os.environ['CASE'] != 'cpu'
current_platform = Platform()
""")
        (self.pkg / "__init__.py").write_text("""
import os
from types import SimpleNamespace as Obj
case = os.environ['CASE']
__version__ = 'fixture'
if case == 'absent':
    raise ModuleNotFoundError('missing vllm', name='vllm')
if case == 'import':
    raise ImportError('missing dependency')
class LLM:
    def __init__(self, **options):
        assert os.environ['HF_HUB_OFFLINE'] == '1'
        assert options['load_format'] == 'safetensors' and not options['trust_remote_code']
        if case == 'startup':
            raise RuntimeError('engine failed')
    def generate(self, *args, **kwargs):
        if case in ('oom', 'kernel'):
            raise RuntimeError('out of memory' if case == 'oom' else 'kernel failed')
        return [Obj(outputs=[Obj(token_ids=[] if case == 'zero' else [7])])]
    def apply_model(self, fn):
        backend = Obj(get_name=lambda: 'fixture')
        return [fn(Obj(parameters=lambda: [Obj(device='cpu' if case == 'placement' else 'cuda:0')],
                       modules=lambda: [] if case == "unknown" else [Obj(attn_backend=backend)]))]
SamplingParams = Obj
""")
        self.model = self.root / "model"
        self.model.mkdir()
        for name in ("config.json", "tokenizer.json", "model.safetensors"):
            (self.model / name).write_text("{}")

    def run_case(self, case):
        with patch.dict(os.environ, PYTHONPATH=str(self.root), CASE=case, ROCM_TEST_TORCH="ready"), \
                patch.object(cli, "diagnose", return_value=core_report()), redirect_stdout(io.StringIO()) as out:
            code = cli.main(["--target", "vllm", "--deep", "--python", sys.executable, "--model",
                             str(self.model), "--json"])
        report = json.loads(out.getvalue())
        return code, {f["id"]: f for f in report["findings"]}, report["vllm"]

    def test_outcomes(self):
        for case in ("absent", "import", "cpu", "startup", "oom", "kernel", "zero", "placement", "unknown", "ready"):
            with self.subTest(case=case):
                code, findings, details = self.run_case(case)
                self.assertEqual(code, {"ready": 0, "unknown": 3}.get(case, 1), findings)
                if case in ("absent", "import", "cpu"):
                    self.assertEqual(details["environment"]["outcome"], "non-rocm" if case == "cpu" else case)
                elif case in ("startup", "oom", "kernel"):
                    self.assertEqual(details["functional"]["outcome"], case)
                else:
                    self.assertEqual(findings["vllm.functional"]["status"], {"ready": "PASS", "unknown": "ERROR"}.get(case, "FAIL"))

    def test_model_and_timeout(self):
        with patch.object(vllm, "run_worker", side_effect=[
                dict(outcome="ready", platform="ROCm", vllm="fixture", triton="fixture"), TimeoutError()]):
            code, findings, _ = self.run_case("ready")
            self.assertEqual(code, 3, findings)
            self.assertIn("timed out", findings["vllm.functional"]["message"])
        (self.model / "tokenizer.json").unlink()
        code, findings, details = self.run_case("ready")
        self.assertEqual(code, 1)
        self.assertIsNone(details["functional"])
        self.assertEqual(findings["vllm.model"]["status"], "FAIL")

    def test_unsafe_model(self):
        for name, content in (("config.json", '{"auto_map": {"AutoModel": "module.Model"}}'),
                              ("tokenizer_config.json", '{"auto_map": {"AutoTokenizer": "module.Tokenizer"}}'),
                              ("model.bin", "pickle")):
            with self.subTest(name=name):
                file = self.model / name
                file.write_text(content)
                code, findings, details = self.run_case("ready")
                self.assertEqual(code, 1)
                self.assertEqual(findings["vllm.model"]["status"], "FAIL")
                self.assertIsNone(details["functional"])
                file.unlink()
                (self.model / "config.json").write_text("{}")
