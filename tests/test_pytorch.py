import contextlib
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
from rocm_doctor.checks import summarize
from rocm_doctor.pytorch import check_pytorch, run_pytorch_probe


FAKE_TORCH = """
import os
from types import SimpleNamespace

case = os.environ["ROCM_TEST_TORCH"]
if case == "broken":
    raise ImportError("libtorch_hip.so unavailable")

__version__ = "test"
version = SimpleNamespace(hip=None if case in ("cpu", "cuda") else "7.2",
                          cuda="13.0" if case == "cuda" else None)
float32 = object()

def device(kind, index):
    return f"{kind}:{index}"

class CUDA:
    def init(self):
        if case == "runtime":
            raise RuntimeError("HIP runtime initialization failed")
        if case == "hidden":
            raise RuntimeError("No HIP GPUs are available")
        if case == "hidden-cuda-wording":
            raise RuntimeError("No CUDA GPUs are available")

    def device_count(self):
        return 0 if case == "empty" else 2

    def get_device_properties(self, index):
        return SimpleNamespace(name=f"AMD device {index}", gcnArchName="gfx942", total_memory=4096)

    def synchronize(self, device):
        if case == "sync":
            raise RuntimeError("HIP synchronization failed")

cuda = CUDA()

class Tensor:
    def __init__(self, device):
        self.device = device
        self.grad = None

    def square(self):
        return self

    def __add__(self, value):
        return self

    def __rmul__(self, value):
        return self

    def sum(self):
        return self

    def backward(self):
        self.grad = Tensor(self.device)

    def item(self):
        return 14.0

    def tolist(self):
        return [4.0, 6.0, -3.0 if case == "gradient" else -4.0]

def tensor(values, device, dtype, requires_grad):
    return Tensor("cpu" if case == "fallback" else device)
"""


class PyTorchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory(prefix="rocm doctor pytorch ")
        cls.addClassCleanup(temp.cleanup)
        # Resolve symlinked temp roots, such as /var -> /private/var on macOS, to match the prefix Python reports.
        cls.root = Path(temp.name).resolve()
        cls.environments = [cls.root / name for name in ("workload", "wrong environment")]
        for environment in cls.environments:
            venv.create(environment, symlinks=True)
        cls.interpreter, cls.wrong_interpreter = [str(env / "bin" / "python") for env in cls.environments]
        version = f"python{sys.version_info.major}.{sys.version_info.minor}"
        module = cls.environments[0] / "lib" / version / "site-packages" / "torch.py"
        module.write_text(FAKE_TORCH)

    def setUp(self):
        env = patch.dict(os.environ, {"ROCM_TEST_TORCH": "ready"})
        env.start()
        self.addCleanup(env.stop)

    def report(self, interpreter, *, deep=False, **options):
        report = {"findings": [{"id": "core.runtime.enumeration", "status": "PASS"}],
                  "verification_level": "configuration-and-enumeration"}
        check_pytorch(report, interpreter, deep=deep, **options)
        summarize(report)
        return report

    def test_explicit_venv_and_default_interpreter(self):
        self.assertTrue(Path(self.interpreter).is_symlink())
        explicit = self.report(self.interpreter)
        self.assertEqual(explicit["exit_code"], 0)
        self.assertEqual(explicit["pytorch"]["python"]["prefix"], str(self.environments[0]))
        self.assertEqual(explicit["pytorch"]["python"]["executable"], self.interpreter)
        self.assertEqual([gpu["index"] for gpu in explicit["pytorch"]["devices"]], [0, 1])
        self.assertEqual(explicit["pytorch"]["selected_device"]["index"], 0)
        self.assertIsNone(explicit["pytorch"]["functional"])
        with patch.object(sys, "executable", self.wrong_interpreter):
            default = self.report(None)
        self.assertEqual(default["pytorch"]["python"]["prefix"], str(self.environments[1]))
        self.assertEqual(default["exit_code"], 1)
        self.assertIn("absent", default["findings"][-2]["message"])

    def test_invalid_path_has_no_fallback(self):
        with patch.object(sys, "executable", self.interpreter):
            report = self.report(str(self.root / "missing"), deep=True)
        self.assertEqual(report["exit_code"], 1)
        self.assertIsNone(report["pytorch"]["python"])
        self.assertEqual([item["status"] for item in report["findings"][-2:]], ["FAIL", "SKIP"])

    def test_configuration_failures(self):
        for case, key, message in [
            ("broken", "package", "import failed"),
            ("cpu", "backend", "CPU-only"),
            ("cuda", "backend", "NVIDIA CUDA 13.0"),
            ("runtime", "runtime", "HIP runtime"),
            ("hidden", "devices", "Zero HIP devices"),
            ("hidden-cuda-wording", "devices", "Zero HIP devices"),
            ("empty", "devices", "Zero HIP devices"),
        ]:
            with self.subTest(case=case), patch.dict(os.environ, {"ROCM_TEST_TORCH": case}):
                report = self.report(self.interpreter, deep=True)
                self.assertEqual(report["exit_code"], 1)
                failure, skip = report["findings"][-2:]
                self.assertEqual(failure["id"], "pytorch." + key)
                self.assertIn(message, failure["message"])
                self.assertEqual(skip["status"], "SKIP")

    def test_deep_results(self):
        for case, code, outcome in [("ready", 0, "ready"), ("gradient", 1, "incorrect"),
                                     ("fallback", 1, "placement"), ("sync", 1, "synchronize")]:
            with self.subTest(case=case), patch.dict(os.environ, {"ROCM_TEST_TORCH": case}):
                report = self.report(self.interpreter, deep=True)
                self.assertEqual(report["exit_code"], code)
                self.assertEqual(report["pytorch"]["functional"]["outcome"], outcome)
                self.assertEqual(report["verification_level"], "functional-pytorch")

    def test_timed_out_worker(self):
        def probe(executable, mode, *args, timeout):
            if mode == "inspect":
                return run_pytorch_probe(executable, mode, timeout=timeout)
            with patch("rocm_doctor.pytorch.files") as files:
                files.return_value.joinpath.return_value.read_text.return_value = "import time; time.sleep(10)"
                return run_pytorch_probe(executable, mode, *args, timeout=0.1)

        report = self.report(self.interpreter, deep=True, probe=probe)
        self.assertEqual(report["exit_code"], 3)
        self.assertEqual(report["findings"][-1]["status"], "ERROR")
        self.assertIn("exceeded", report["findings"][-1]["message"])
        self.assertIsNotNone(report["pytorch"]["selected_device"])

    def test_cli(self):
        args = ["--target", "pytorch", "--python", self.interpreter, "--json"]
        core = {"findings": [], "verification_level": "configuration-and-enumeration", "schema_version": 1}
        for flags, level in [([], "configuration-and-enumeration"), (["--deep"], "functional-pytorch")]:
            with patch.object(cli, "diagnose", return_value={**core, "findings": []}):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(cli.main(args + flags), 0)
                report = json.loads(output.getvalue())
                self.assertEqual(report["target"], "pytorch")
                self.assertEqual(report["verification_level"], level)
        with patch.object(cli, "diagnose", side_effect=AssertionError), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(["--list-targets", "--json"]), 0)
            self.assertIn("pytorch", json.loads(out.getvalue()))
        for flags in [["--deep"], ["--python", "python"], ["--target", "llama.cpp", "--python", "python"],
                      ["--target", "pytorch", "--target-path", "/opt"], ["--target", "pytorch", "--model", "test"]]:
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                cli.main(flags)
            self.assertEqual(error.exception.code, 2)
