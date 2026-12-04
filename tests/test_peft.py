from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import venv

from rocm_doctor.checks import summarize
from rocm_doctor.peft import check_peft, run_peft_probe
from rocm_doctor import peft_worker

from test_pytorch import FAKE_TORCH

FAKE_PACKAGE = """
import os

if os.environ.get("ROCM_TEST_PEFT") == "broken-{name}":
    raise ImportError("{name} dependency unavailable")
__version__ = "{version}"
"""

LORA_RESULT = {"mode": "lora", "device": "cuda:0", "dtype": "float32", "operations": ["forward", "backward",
               "optimizer-step"], "loss": 4.9, "trainable_parameters": 2048, "frozen_parameters": 90000,
               "adapter_changed": 8, "frozen_changed": [], "tensor_devices": ["cuda:0"], "device_index": 0}


class PeftBase(unittest.TestCase):
    """Fake environments, a fake local model, and report helpers shared by the PEFT tests."""

    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory(prefix="rocm doctor peft ")
        cls.addClassCleanup(temp.cleanup)
        # Resolve symlinked temp roots, such as /var -> /private/var on macOS, to match the prefix Python reports.
        root = Path(temp.name).resolve()
        version = f"python{sys.version_info.major}.{sys.version_info.minor}"
        cls.python = {}
        for name, modules in [("full", ("torch", "transformers", "peft")), ("no peft", ("torch", "transformers")),
                              ("qlora", ("torch", "transformers", "peft", "bitsandbytes")), ("empty", ())]:
            environment = root / name
            venv.create(environment, symlinks=True)
            site = environment / "lib" / version / "site-packages"
            for module in modules:
                source = FAKE_TORCH if module == "torch" else FAKE_PACKAGE.format(name=module, version=f"{module}-test")
                (site / f"{module}.py").write_text(source)
            cls.python[name] = str(environment / "bin" / "python")
        cls.model = root / "models" / "tiny model"
        cls.model.mkdir(parents=True)
        (cls.model / "config.json").write_text('{"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]}')
        (cls.model / "model.safetensors").write_bytes(b"weights")
        cls.root = root

    def setUp(self):
        env = patch.dict(os.environ, {"ROCM_TEST_TORCH": "ready", "ROCM_TEST_PEFT": "ready"})
        env.start()
        self.addCleanup(env.stop)

    def report(self, environment="full", **options):
        report = {"findings": [{"id": "core.runtime.enumeration", "status": "PASS"}],
                  "verification_level": "configuration-and-enumeration"}
        check_peft(report, self.python[environment], **options)
        summarize(report)
        return report

    def statuses(self, report):
        return {finding["id"]: finding["status"] for finding in report["findings"]}

    def lora_probe(self, outcome, expected=("lora", ("0",)), **extra):
        """Use the real inspection workers but return a canned LoRA worker result."""
        def probe(executable, mode, *args, timeout):
            if mode == "inspect":
                return run_peft_probe(executable, mode, *args, timeout=timeout)
            self.assertEqual((mode, args), expected)
            return {**LORA_RESULT, "outcome": outcome, **extra}
        return probe


class PeftTests(PeftBase):
    def test_environment_ready(self):
        report = self.report()
        self.assertEqual(report["exit_code"], 0)
        self.assertEqual(report["verification_level"], "configuration-and-enumeration")
        statuses = self.statuses(report)
        for key in ("pytorch.python", "pytorch.package", "pytorch.backend", "pytorch.devices", "peft.transformers",
                    "peft.peft"):
            self.assertEqual(statuses[key], "PASS", key)
        self.assertEqual(statuses["peft.functional"], "SKIP")
        self.assertFalse(report["findings"][-1]["required"])
        self.assertIn("--deep --mode lora", report["findings"][-1]["message"])
        self.assertNotIn("pytorch.functional", statuses)
        self.assertEqual(report["peft"]["packages"], {"transformers": {"status": "ok", "version": "transformers-test"},
                                                      "peft": {"status": "ok", "version": "peft-test"}})

    def test_package_failures(self):
        for environment, case, key, message in [("no peft", "ready", "peft.peft", "absent"),
                                                ("full", "broken-peft", "peft.peft", "import failed"),
                                                ("full", "broken-transformers", "peft.transformers", "import failed")]:
            with self.subTest(case=case, environment=environment), patch.dict(os.environ, {"ROCM_TEST_PEFT": case}):
                report = self.report(environment, deep=True, mode="lora")
                self.assertEqual(report["exit_code"], 1)
                failure = next(f for f in report["findings"] if f["id"] == key)
                self.assertEqual(failure["status"], "FAIL")
                self.assertIn(message, failure["message"])
                if message == "import failed":
                    self.assertIn("dependency unavailable", failure["evidence"][0])
                self.assertEqual(report["findings"][-1]["status"], "SKIP")
                self.assertIn("importable transformers, peft", report["findings"][-1]["message"])

    def test_pytorch_failures_are_reused(self):
        report = self.report("empty", deep=True, mode="lora")
        statuses = self.statuses(report)
        self.assertEqual((statuses["pytorch.package"], statuses["peft.packages"]), ("FAIL", "SKIP"))
        self.assertEqual(report["exit_code"], 1)
        with patch.dict(os.environ, {"ROCM_TEST_TORCH": "cpu"}):
            report = self.report(deep=True, mode="lora")
        statuses = self.statuses(report)
        self.assertEqual((statuses["pytorch.backend"], statuses["peft.peft"]), ("FAIL", "PASS"))
        self.assertIn("visible PyTorch HIP device", report["findings"][-1]["message"])
        self.assertEqual(report["exit_code"], 1)

    def test_missing_interpreter(self):
        report = {"findings": [], "verification_level": "configuration-and-enumeration"}
        check_peft(report, "/nonexistent/python", deep=True, mode="lora")
        summarize(report)
        self.assertEqual(self.statuses(report)["pytorch.python"], "FAIL")
        self.assertEqual(report["exit_code"], 1)

    def test_lora_pass(self):
        report = self.report(deep=True, mode="lora", probe=self.lora_probe("ready"))
        self.assertEqual(report["exit_code"], 0)
        self.assertEqual(report["verification_level"], "functional-peft")
        functional = report["findings"][-1]
        self.assertEqual((functional["id"], functional["status"]), ("peft.functional", "PASS"))
        self.assertIn("cuda:0 (AMD device 0)", functional["message"])
        self.assertIn("dtype: float32", functional["evidence"])
        self.assertEqual(report["peft"]["mode"], "lora")
        self.assertEqual(report["peft"]["functional"]["operations"], ["forward", "backward", "optimizer-step"])

    def test_lora_failures(self):
        for outcome, message, extra in [
            ("import", "import failed", {"error": "ImportError: no LlamaConfig"}),
            ("non-hip", "without HIP", {}),
            ("compute", "step failed", {"error": "RuntimeError: HIP error"}),
            ("synchronize", "synchronization", {}),
            ("adapter", "adapter setup", {"unexpected_trainable": ["model.embed_tokens.weight"]}),
            ("placement", "not on the selected HIP GPU", {"tensor_devices": ["cpu", "cuda:0"]}),
            ("non-finite-loss", "loss was not finite", {"loss": "nan"}),
            ("missing-gradient", "no gradient", {"missing_gradients": ["lora_A"]}),
            ("non-finite-gradient", "gradients were not finite", {}),
            ("no-update", "did not change", {"adapter_changed": 0}),
            ("base-changed", "changed frozen", {"frozen_changed": ["model.layers.0.weight"]}),
        ]:
            with self.subTest(outcome=outcome):
                report = self.report(deep=True, mode="lora", probe=self.lora_probe(outcome, **extra))
                self.assertEqual(report["exit_code"], 1)
                functional = report["findings"][-1]
                self.assertEqual((functional["id"], functional["status"]), ("peft.functional", "FAIL"))
                self.assertIn(message, functional["message"])
                for value in extra.values():
                    self.assertTrue(any(str(value) in line for line in functional["evidence"]), functional["evidence"])

    def test_indeterminate_results(self):
        report = self.report(deep=True, mode="lora", probe=self.lora_probe("unexpected"))
        self.assertEqual((report["exit_code"], report["findings"][-1]["status"]), (3, "ERROR"))

        def slow(executable, mode, *args, timeout):
            if mode == "inspect":
                return run_peft_probe(executable, mode, *args, timeout=timeout)
            with patch("rocm_doctor.pytorch.files") as files:
                files.return_value.joinpath.return_value.read_text.return_value = "import time; time.sleep(10)"
                return run_peft_probe(executable, mode, *args, timeout=0.1)

        report = self.report(deep=True, mode="lora", probe=slow)
        self.assertEqual(report["exit_code"], 3)
        self.assertEqual(report["findings"][-1]["status"], "ERROR")
        self.assertIn("exceeded", report["findings"][-1]["message"])

    def test_real_worker_lora_mode(self):
        """Run the packaged worker's lora mode against the fake packages."""
        with patch.dict(os.environ, {"ROCM_TEST_TORCH": "cpu"}):
            self.assertEqual(run_peft_probe(self.python["full"], "lora", "0", timeout=20)["outcome"], "non-hip")
        result = run_peft_probe(self.python["full"], "lora", "0", timeout=20)
        self.assertEqual(result["outcome"], "import")
        self.assertIn("LlamaConfig", result["error"])

    def test_deep_requires_mode(self):
        with self.assertRaises(ValueError):
            check_peft({"findings": []}, self.python["full"], deep=True)


class QloraTests(PeftBase):
    """QLoRA mode: the bitsandbytes backend check, local model validation, and the 4-bit training step."""

    def qlora(self, environment="qlora", model=None, probe=None, **options):
        options.setdefault("deep", True)
        if probe is not None:
            options["probe"] = probe
        return self.report(environment, mode="qlora", model=str(model or self.model), **options)

    def qlora_probe(self, outcome, **extra):
        return self.lora_probe(outcome, expected=("qlora", ("0", str(self.model))), **extra)

    def test_environment_includes_backend(self):
        report = self.report("qlora", mode="qlora")
        self.assertEqual(report["exit_code"], 0)
        backend = next(f for f in report["findings"] if f["id"] == "peft.bitsandbytes")
        self.assertEqual(backend["status"], "PASS")
        self.assertIn("bitsandbytes-test imported (4-bit quantization backend)", backend["message"])
        self.assertIn("--deep --mode qlora --model DIR", report["findings"][-1]["message"])
        self.assertIsNone(report["peft"]["model"])
        lora = self.report("qlora")
        self.assertNotIn("peft.bitsandbytes", self.statuses(lora))

    def test_backend_failures(self):
        for environment, case, message in [("full", "ready", "absent"), ("qlora", "broken-bitsandbytes", "import failed")]:
            with self.subTest(environment=environment), patch.dict(os.environ, {"ROCM_TEST_PEFT": case}):
                report = self.qlora(environment)
                self.assertEqual(report["exit_code"], 1)
                backend = next(f for f in report["findings"] if f["id"] == "peft.bitsandbytes")
                self.assertEqual(backend["status"], "FAIL")
                self.assertIn(message, backend["message"])
                self.assertIn("importable transformers, peft, bitsandbytes", report["findings"][-1]["message"])

    def test_model_failures(self):
        no_config = self.root / "models" / "no config"
        no_config.mkdir()
        (no_config / "model.safetensors").write_bytes(b"weights")
        bad_config = self.root / "models" / "bad config"
        bad_config.mkdir()
        (bad_config / "config.json").write_text("[1, 2")
        pickle_only = self.root / "models" / "pickle only"
        pickle_only.mkdir()
        (pickle_only / "config.json").write_text("{}")
        (pickle_only / "pytorch_model.bin").write_bytes(b"weights")
        no_weight_file = self.root / "models" / "no weight file"
        no_weight_file.mkdir()
        (no_weight_file / "config.json").write_text("{}")
        (no_weight_file / "model.safetensors").mkdir()
        (no_weight_file / "missing.safetensors").symlink_to(no_weight_file / "missing")
        for path, message in [(self.root / "missing", "not found"), (no_config, "config.json"),
                              (bad_config, "config.json"), (pickle_only, "No .safetensors"),
                              (no_weight_file, "No .safetensors")]:
            with self.subTest(path=path.name):
                report = self.qlora(model=path)
                self.assertEqual(report["exit_code"], 1)
                model = next(f for f in report["findings"] if f["id"] == "peft.model")
                self.assertEqual(model["status"], "FAIL")
                self.assertIn(message, model["message"])
                self.assertIn("never downloads", " ".join(model["remediation"]))
                self.assertIn("usable local model", report["findings"][-1]["message"])

    def test_qlora_pass(self):
        report = self.qlora(probe=self.qlora_probe("ready", quantized_layers=168, compute_dtype="bfloat16"))
        self.assertEqual(report["exit_code"], 0)
        self.assertEqual(report["verification_level"], "functional-peft")
        functional = report["findings"][-1]
        self.assertEqual((functional["id"], functional["status"]), ("peft.functional", "PASS"))
        self.assertIn("QLoRA forward, backward and optimizer step passed", functional["message"])
        self.assertIn("quantized_layers: 168", functional["evidence"])
        model = report["peft"]["model"]
        self.assertEqual((model["path"], model["model_type"]), (str(self.model), "qwen2"))
        self.assertEqual(model["weights"], [{"file": "model.safetensors", "bytes": 7}])

    def test_qlora_failures(self):
        for outcome, status, code, message in [
            ("load", "FAIL", 1, "4-bit failed"),
            ("not-quantized", "FAIL", 1, "no 4-bit layers"),
            ("unpacked-weights", "FAIL", 1, "packed NF4 weights"),
            ("placement", "FAIL", 1, "CPU fallback"),
            ("non-finite-loss", "FAIL", 1, "QLoRA training loss was not finite"),
            ("indeterminate", "ERROR", 3, "could not be confirmed"),
        ]:
            with self.subTest(outcome=outcome):
                report = self.qlora(probe=self.qlora_probe(outcome, error="RuntimeError: backend"))
                self.assertEqual(report["exit_code"], code)
                functional = report["findings"][-1]
                self.assertEqual(functional["status"], status)
                self.assertIn(message, functional["message"])
                self.assertEqual(functional["evidence"][0], "RuntimeError: backend")

    def test_invalid_arguments(self):
        for options in [dict(deep=True, mode="qlora"), dict(deep=True, mode="lora", model=str(self.model)),
                        dict(mode="full")]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                check_peft({"findings": []}, self.python["qlora"], **options)

    def test_real_worker_qlora_mode(self):
        with patch.dict(os.environ, {"ROCM_TEST_TORCH": "cpu"}):
            result = run_peft_probe(self.python["qlora"], "qlora", "0", str(self.model), timeout=20)
        self.assertEqual(result["outcome"], "non-hip")
        result = run_peft_probe(self.python["qlora"], "qlora", "0", str(self.model), timeout=20)
        self.assertEqual(result["outcome"], "import")
        self.assertIn("AutoModelForCausalLM", result["error"])
        inspection = run_peft_probe(self.python["qlora"], "inspect", "transformers", "bitsandbytes", timeout=20)
        self.assertEqual(sorted(inspection["packages"]), ["bitsandbytes", "transformers"])

    def test_qlora_worker_requires_packed_weights_and_exercised_gpu_layers(self):
        gpu = "cuda:0"

        class Linear4bit:
            @contextmanager
            def register_forward_hook(self, hook):
                self.hook = hook
                yield
                self.hook = None

        layer = Linear4bit()
        base = SimpleNamespace(config=SimpleNamespace(model_type="qwen2", vocab_size=128), modules=lambda: [layer])
        torch = SimpleNamespace(bfloat16="bfloat16", uint8="uint8", manual_seed=lambda seed: None)
        packages = {
            "bitsandbytes.nn": SimpleNamespace(Linear4bit=Linear4bit),
            "peft": SimpleNamespace(LoraConfig=dict, get_peft_model=lambda model, config: model),
            "transformers": SimpleNamespace(
                BitsAndBytesConfig=dict,
                AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *args, **kwargs: base)),
        }

        for weight_dtype, output_device, expected in [
            ("bfloat16", gpu, "unpacked-weights"),
            ("uint8", None, "indeterminate"),
            ("uint8", "cpu", "placement"),
            ("uint8", gpu, "ready"),
        ]:
            with self.subTest(weight_dtype=weight_dtype, output_device=output_device):
                layer.weight = SimpleNamespace(device=gpu, dtype=weight_dtype,
                                               quant_state=SimpleNamespace(quant_type="nf4"))

                def train_step(result, *args):
                    if output_device is not None:
                        layer.hook(layer, (SimpleNamespace(device=gpu),), SimpleNamespace(device=output_device))
                    result["outcome"] = "ready"

                result = {}
                with patch.dict(sys.modules, packages), patch.object(peft_worker, "train_step", train_step):
                    peft_worker.qlora_step(result, torch, gpu, str(self.model), {"": 0})
                self.assertEqual(result["outcome"], expected)
                if weight_dtype == "uint8":
                    self.assertEqual(result["quantized_layers_exercised"], int(output_device is not None))
                    self.assertIsNone(layer.hook)


@unittest.skipUnless(os.environ.get("ROCM_DOCTOR_CPU_PYTHON"),
                     "set ROCM_DOCTOR_CPU_PYTHON to a Python with CPU torch, transformers and peft")
class CpuLoraStep(unittest.TestCase):
    """Run the real LoRA step on a CPU. For development on machines without an AMD GPU."""

    def test_lora_step_on_cpu(self):
        worker = Path(__file__).resolve().parents[1] / "src" / "rocm_doctor" / "peft_worker.py"
        script = (
            "import importlib.util, json, sys, torch\n"
            "spec = importlib.util.spec_from_file_location('peft_worker', sys.argv[1])\n"
            "worker = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(worker)\n"
            "result = {}\n"
            "worker.lora_step(result, torch, torch.device('cpu'))\n"
            "print(json.dumps(result))\n"
        )
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
        output = subprocess.run([os.environ["ROCM_DOCTOR_CPU_PYTHON"], "-c", script, str(worker)], env=env,
                                capture_output=True, text=True, timeout=300, check=True).stdout
        result = json.loads(output.splitlines()[-1])
        self.assertEqual(result["outcome"], "ready", result)
        self.assertEqual(result["operations"], ["forward", "backward", "optimizer-step"])
        self.assertGreater(result["adapter_changed"], 0)
        self.assertEqual(result["frozen_changed"], [])
        self.assertEqual(result["tensor_devices"], ["cpu"])


if __name__ == "__main__":
    unittest.main()
