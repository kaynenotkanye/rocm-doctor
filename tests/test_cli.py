"""Characterization tests for the command-line interface.

These pin the current argument validation, target routing, and output so that
refactoring cli.py (for example to add new targets) cannot silently change
existing behavior. No probe, GPU, or subprocess runs here.
"""
import contextlib
import copy
import io
import json
import unittest
from unittest.mock import patch

from rocm_doctor import __version__, cli
from rocm_doctor.checks import summarize


def finding(key, status, evidence=(), remediation=()):
    return dict(id=key, scope="core", status=status, required=True, message=f"message {key}",
                evidence=list(evidence), remediation=list(remediation), duration_ms=0)


def core_report(uid=1000, findings=None):
    report = {
        "schema_version": 1,
        "verification_level": "configuration-and-enumeration",
        "environment": {"os": "Ubuntu 24.04", "architecture": "x86_64", "kernel": "6.8.0", "rocm_version": "7.2.0",
                        "gpus": [{"pci": "0000:83:00.0", "name": "AMD Instinct MI300X", "device_id": "0x74b5",
                                  "gfx": "gfx942", "vram_bytes": 4096}]},
        "execution": {"effective_uid": uid},
        "findings": findings if findings is not None else [finding("core.runtime.enumeration", "PASS")],
    }
    summarize(report)
    return report


class CliHarness(unittest.TestCase):
    """Run cli.main with diagnose and target checks replaced by recording fakes."""

    def setUp(self):
        self.report = core_report()
        self.added = {"llama.cpp": [], "pytorch": [], "peft": [], "diffusers": [], "comfyui": []}
        self.diagnose = self.patch("diagnose", side_effect=lambda: copy.deepcopy(self.report))
        self.llama = self.patch("check_llama_cpp", side_effect=self.fake_check("llama.cpp"))
        self.pytorch = self.patch("check_pytorch", side_effect=self.fake_check("pytorch"))
        self.peft = self.patch("check_peft", side_effect=self.fake_check("peft"))
        self.diffusers = self.patch("check_diffusers", side_effect=self.fake_check("diffusers"))
        self.comfyui = self.patch("check_comfyui", side_effect=self.fake_check("comfyui"))

    def patch(self, name, **options):
        patcher = patch.object(cli, name, **options)
        mock = patcher.start()
        self.addCleanup(patcher.stop)
        return mock

    def fake_check(self, target):
        def check(report, *args, **kwargs):
            report["findings"].extend(copy.deepcopy(self.added[target]))
        return check

    def run_cli(self, *args):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            try:
                code = cli.main(list(args))
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()


class ArgumentValidation(CliHarness):
    def test_rejected_combinations(self):
        model_rule = "use --target llama.cpp --deep --model GGUF together"
        any_model_rule = ("use --target llama.cpp --deep --model GGUF or "
                          "--target peft --deep --mode qlora --model DIR or "
                          "--target diffusers --deep --model DIR or --target ollama --deep --model NAME or --target vllm --deep --model DIR together")
        peft_model_rule = "use --target peft --deep --mode qlora --model DIR together"
        cases = [
            (["--model", "m.gguf"], any_model_rule),
            (["--target", "llama.cpp", "--model", "m.gguf"], model_rule),
            (["--target", "llama.cpp", "--deep"], model_rule),
            (["--target", "llama.cpp", "--deep", "--model", ""], model_rule),
            (["--target", "pytorch", "--model", "m.gguf"], any_model_rule),
            (["--target", "pytorch", "--deep", "--model", "m.gguf"], any_model_rule),
            (["--deep", "--model", "m.gguf"], any_model_rule),
            (["--list-targets", "--deep", "--model", "m.gguf"], any_model_rule),
            (["--deep"], "--deep requires --target"),
            (["--list-targets", "--deep"], "--deep requires --target"),
            (["--target-path", "/opt"], "--target-path requires --target llama.cpp or ollama or comfyui"),
            (["--target", "pytorch", "--target-path", "/opt"], "--target-path requires --target llama.cpp or ollama or comfyui"),
            (["--python", "python"], "--python requires --target pytorch or peft or diffusers or vllm or comfyui"),
            (["--target", "llama.cpp", "--python", "python"], "--python requires --target pytorch or peft or diffusers or vllm or comfyui"),
            (["--list-targets", "--python", "python"], "--python requires --target pytorch or peft or diffusers or vllm or comfyui"),
            (["--target", "unknown"], "invalid choice: 'unknown'"),
            (["--list-targets", "--target", "llama.cpp"], "not allowed with argument"),
            (["--targ", "pytorch"], "unrecognized arguments"),
            (["--mode", "lora"], "--mode requires --target peft"),
            (["--target", "pytorch", "--mode", "lora"], "--mode requires --target peft"),
            (["--target", "peft", "--deep"], "--target peft --deep requires --mode"),
            (["--target", "peft", "--mode", "fft"], "invalid choice: 'fft'"),
            (["--target", "peft", "--deep", "--mode", "lora", "--model", "m"], peft_model_rule),
            (["--target", "peft", "--deep", "--mode", "qlora"], peft_model_rule),
            (["--target", "peft", "--deep", "--mode", "qlora", "--model", ""], peft_model_rule),
            (["--target", "peft", "--mode", "qlora", "--model", "m"], peft_model_rule),
            (["--target", "peft", "--model", "m"], peft_model_rule),
            (["--target", "llama.cpp", "--deep", "--mode", "qlora", "--model", "m.gguf"],
             "--mode requires --target peft"),
            (["--target", "peft", "--target-path", "/opt"], "--target-path requires --target llama.cpp or ollama or comfyui"),
            (["--target", "vllm", "--deep"], "use --target vllm --deep --model DIR together"),
            (["--target", "vllm", "--model", "m"], "use --target vllm --deep --model DIR together"),
            (["--target", "diffusers", "--model", "m"], "use --target diffusers --deep --model DIR together"),
            (["--target", "diffusers", "--deep"], "use --target diffusers --deep --model DIR together"),
            (["--target", "diffusers", "--mode", "lora"], "--mode requires --target peft"),
            (["--target", "comfyui"], "--target comfyui requires --target-path and --python"),
            (["--target", "comfyui", "--deep"], "--target comfyui requires --target-path and --python"),
            (["--target", "comfyui", "--python", "python"], "--target comfyui requires --target-path"),
            (["--target", "comfyui", "--target-path", "/opt/ComfyUI"], "--target comfyui requires --python"),
            (["--target", "comfyui", "--target-path", "/opt/ComfyUI", "--python", "python", "--model", "m"],
             any_model_rule),
            (["--target", "comfyui", "--target-path", "/opt/ComfyUI", "--python", "python", "--deep", "--model",
              "m"], any_model_rule),
            (["--target", "comfyui", "--target-path", "/opt/ComfyUI", "--python", "python", "--mode", "lora"],
             "--mode requires --target peft"),
        ]
        for args, message in cases:
            with self.subTest(args=args):
                code, out, err = self.run_cli(*args)
                self.assertEqual(code, 2)
                self.assertEqual(out, "")
                self.assertIn(message, err)
        self.diagnose.assert_not_called()
        self.llama.assert_not_called()
        self.pytorch.assert_not_called()
        self.peft.assert_not_called()
        self.comfyui.assert_not_called()

    def test_informational_flags(self):
        code, out, _ = self.run_cli("--version")
        self.assertEqual((code, out), (0, f"rocm-doctor {__version__}\n"))
        code, out, _ = self.run_cli("--help")
        self.assertEqual(code, 0)
        for flag in ("--json", "--verbose", "--target", "--list-targets", "--target-path", "--python", "--deep",
                     "--model", "--mode"):
            self.assertIn(flag, out)
        self.diagnose.assert_not_called()

    def test_list_targets(self):
        self.assertEqual(self.run_cli("--list-targets")[:2], (0, "llama.cpp\npytorch\npeft\ndiffusers\nollama\nvllm\ncomfyui\n"))
        code, out, _ = self.run_cli("--list-targets", "--json")
        self.assertEqual((code, json.loads(out)), (0, ["llama.cpp", "pytorch", "peft", "diffusers", "ollama", "vllm", "comfyui"]))
        self.assertEqual(cli.TARGETS, ("llama.cpp", "pytorch", "peft", "diffusers", "ollama", "vllm", "comfyui"))
        self.diagnose.assert_not_called()


class Routing(CliHarness):
    def test_core_only(self):
        for args in [[], ["--verbose"], ["--json"]]:
            with self.subTest(args=args):
                self.run_cli(*args)
        self.assertEqual(self.diagnose.call_count, 3)
        self.diagnose.assert_called_with()
        self.llama.assert_not_called()
        self.pytorch.assert_not_called()
        self.peft.assert_not_called()

    def test_llama_cpp_arguments(self):
        cases = [
            (["--target", "llama.cpp"], (None,), {"model": None}),
            (["--target", "llama.cpp", "--target-path", "/opt/llama"], ("/opt/llama",), {"model": None}),
            (["--target", "llama.cpp", "--deep", "--model", "/m/a.gguf"], (None,), {"model": "/m/a.gguf"}),
            (["--target", "llama.cpp", "--target-path", "/opt/llama", "--deep", "--model", "/m/a.gguf", "--json"],
             ("/opt/llama",), {"model": "/m/a.gguf"}),
        ]
        for args, positional, keywords in cases:
            with self.subTest(args=args):
                self.llama.reset_mock()
                self.assertEqual(self.run_cli(*args)[0], 0)
                self.llama.assert_called_once()
                call = self.llama.call_args
                self.assertEqual(call.args[1:], positional)
                self.assertEqual(call.kwargs, keywords)
                self.assertEqual(call.args[0]["target"], "llama.cpp")
        self.pytorch.assert_not_called()
        self.peft.assert_not_called()

    def test_pytorch_arguments(self):
        cases = [
            (["--target", "pytorch"], (None,), {"deep": False}),
            (["--target", "pytorch", "--python", "/venv/bin/python"], ("/venv/bin/python",), {"deep": False}),
            (["--target", "pytorch", "--deep"], (None,), {"deep": True}),
            (["--target", "pytorch", "--python", "/venv/bin/python", "--deep", "--json"], ("/venv/bin/python",),
             {"deep": True}),
        ]
        for args, positional, keywords in cases:
            with self.subTest(args=args):
                self.pytorch.reset_mock()
                self.assertEqual(self.run_cli(*args)[0], 0)
                self.pytorch.assert_called_once()
                call = self.pytorch.call_args
                self.assertEqual(call.args[1:], positional)
                self.assertEqual(call.kwargs, keywords)
                self.assertEqual(call.args[0]["target"], "pytorch")
        self.llama.assert_not_called()
        self.peft.assert_not_called()

    def test_peft_arguments(self):
        cases = [
            (["--target", "peft"], (None,), {"deep": False, "mode": None, "model": None}),
            (["--target", "peft", "--mode", "lora"], (None,), {"deep": False, "mode": "lora", "model": None}),
            (["--target", "peft", "--mode", "qlora"], (None,), {"deep": False, "mode": "qlora", "model": None}),
            (["--target", "peft", "--python", "/venv/bin/python"], ("/venv/bin/python",),
             {"deep": False, "mode": None, "model": None}),
            (["--target", "peft", "--python", "/venv/bin/python", "--deep", "--mode", "lora", "--json"],
             ("/venv/bin/python",), {"deep": True, "mode": "lora", "model": None}),
            (["--target", "peft", "--deep", "--mode", "qlora", "--model", "/models/qwen"], (None,),
             {"deep": True, "mode": "qlora", "model": "/models/qwen"}),
        ]
        for args, positional, keywords in cases:
            with self.subTest(args=args):
                self.peft.reset_mock()
                self.assertEqual(self.run_cli(*args)[0], 0)
                self.peft.assert_called_once()
                call = self.peft.call_args
                self.assertEqual(call.args[1:], positional)
                self.assertEqual(call.kwargs, keywords)
                self.assertEqual(call.args[0]["target"], "peft")
        self.llama.assert_not_called()
        self.pytorch.assert_not_called()

    def test_comfyui_arguments(self):
        cases = [
            (["--target", "comfyui", "--target-path", "/opt/ComfyUI", "--python", "/opt/ComfyUI/.venv/bin/python"],
             {"deep": False}),
            (["--target", "comfyui", "--python", "/opt/ComfyUI/.venv/bin/python", "--target-path", "/opt/ComfyUI",
              "--deep", "--json"], {"deep": True}),
        ]
        for args, keywords in cases:
            with self.subTest(args=args):
                self.comfyui.reset_mock()
                self.assertEqual(self.run_cli(*args)[0], 0)
                self.comfyui.assert_called_once()
                call = self.comfyui.call_args
                self.assertEqual(call.args[1:], ("/opt/ComfyUI", "/opt/ComfyUI/.venv/bin/python"))
                self.assertEqual(call.kwargs, keywords)
                self.assertEqual(call.args[0]["target"], "comfyui")
        self.assertIn("Functional ComfyUI verdict: ready",
                      self.run_cli("--target", "comfyui", "--target-path", "/opt", "--python", "py", "--deep")[1])
        self.pytorch.assert_not_called()
        self.diffusers.assert_not_called()

    def test_target_findings_are_summarized(self):
        self.added["pytorch"] = [finding("pytorch.devices", "FAIL"), finding("pytorch.functional", "SKIP")]
        code, out, _ = self.run_cli("--target", "pytorch", "--json")
        report = json.loads(out)
        self.assertEqual(code, 1)
        self.assertEqual(report["summary"], {"pass": 1, "warn": 0, "fail": 1, "skip": 1, "error": 0})
        self.assertEqual((report["exit_code"], report["verdict"]), (1, "failed"))
        self.added["llama.cpp"] = [finding("llama.cpp.deep", "ERROR")]
        code, out, _ = self.run_cli("--target", "llama.cpp", "--deep", "--model", "m.gguf", "--json")
        self.assertEqual((code, json.loads(out)["verdict"]), (3, "indeterminate"))


class JsonOutput(CliHarness):
    def test_core_report_is_unchanged(self):
        code, out, err = self.run_cli("--json")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(json.loads(out), self.report)
        self.assertNotIn("target", json.loads(out))

    def test_exit_code_matches_report(self):
        for status, expected in [("PASS", 0), ("WARN", 0), ("FAIL", 1), ("ERROR", 3)]:
            with self.subTest(status=status):
                self.report = core_report(findings=[finding("core.check", status)])
                code, out, _ = self.run_cli("--json")
                self.assertEqual(code, expected)
                self.assertEqual(json.loads(out)["exit_code"], expected)

    def test_target_is_recorded(self):
        required = {"comfyui": ["--target-path", "/opt/ComfyUI", "--python", "python"]}
        for target in cli.TARGETS:
            with self.subTest(target=target):
                report = json.loads(self.run_cli("--target", target, *required.get(target, []), "--json")[1])
                self.assertEqual(report["target"], target)


class TextOutput(CliHarness):
    def lines(self, *args):
        code, out, err = self.run_cli(*args)
        self.assertEqual(err, "")
        return code, out.splitlines()

    def test_core_layout(self):
        code, lines = self.lines()
        self.assertEqual(code, 0)
        self.assertEqual(lines, [
            f"ROCm Doctor {__version__} | Ubuntu 24.04 | x86_64 | 6.8.0",
            "ROCm version: 7.2.0",
            "Effective UID: 1000",
            "GPU 0000:83:00.0 | AMD Instinct MI300X | gfx942 | VRAM bytes: 4096",
            "[PASS] message core.runtime.enumeration",
            "PASS 1  WARN 0  FAIL 0  SKIP 0  ERROR 0",
            "Configuration and enumeration verdict: ready",
            "GPU computation and inference have not been tested.",
        ])

    def test_root_and_unknown_fields(self):
        self.report = core_report(uid=0)
        self.report["environment"].update(os=None, rocm_version=None, gpus=[
            {"pci": "0000:84:00.0", "name": None, "device_id": "0x74a1", "gfx": None, "vram_bytes": None},
            {"pci": "0000:85:00.0", "name": None, "device_id": None, "gfx": None, "vram_bytes": 0}])
        lines = self.lines()[1]
        self.assertEqual(lines[:5], [
            f"ROCm Doctor {__version__} | Unknown OS | x86_64 | 6.8.0",
            "ROCm version: unknown",
            "Running as root. Non-root GPU access has not been validated.",
            "GPU 0000:84:00.0 | 0x74a1 | unknown architecture | VRAM bytes: unknown",
            "GPU 0000:85:00.0 | unknown | unknown architecture | VRAM bytes: 0",
        ])
        self.report["environment"]["gpus"] = None
        self.assertFalse([line for line in self.lines()[1] if line.startswith("GPU 0000:")])

    def test_evidence_and_remediation(self):
        self.report = core_report(findings=[
            finding("core.pass", "PASS", ["pass evidence"], ["pass remedy"]),
            finding("core.warn", "WARN", ["warn evidence"]),
            finding("core.fail", "FAIL", ["fail evidence"], ["fail remedy"]),
            finding("core.error", "ERROR", ["error evidence"]),
        ])
        code, lines = self.lines()
        self.assertEqual(code, 3)
        self.assertEqual(lines[4:12], [
            "[PASS] message core.pass",
            "   pass remedy",
            "[WARN] message core.warn",
            "[FAIL] message core.fail",
            "   fail evidence",
            "   fail remedy",
            "[ERROR] message core.error",
            "   error evidence",
        ])
        self.assertEqual(lines[-2], "Configuration and enumeration verdict: indeterminate")
        verbose = self.lines("--verbose")[1]
        for line in ("   pass evidence", "   warn evidence", "   fail evidence", "   error evidence"):
            self.assertIn(line, verbose)

    def test_target_and_verdict_lines(self):
        enumeration = ["Configuration and enumeration verdict: ready",
                       "GPU computation and inference have not been tested."]
        cases = [
            (["--target", "llama.cpp"], "llama.cpp", enumeration),
            (["--target", "llama.cpp", "--deep", "--model", "m.gguf"], "llama.cpp",
             ["Functional inference verdict: ready"]),
            (["--target", "pytorch"], "pytorch", enumeration),
            (["--target", "pytorch", "--deep"], "pytorch", ["Functional PyTorch verdict: ready"]),
            (["--target", "peft"], "peft", enumeration),
            (["--target", "peft", "--deep", "--mode", "lora"], "peft", ["Functional PEFT verdict: ready"]),
            (["--target", "diffusers", "--deep", "--model", "m"], "diffusers",
             ["Functional Diffusers denoising verdict: ready"]),
            (["--target", "peft", "--deep", "--mode", "qlora", "--model", "m"], "peft",
             ["Functional PEFT verdict: ready"]),
        ]
        for args, target, tail in cases:
            with self.subTest(args=args):
                lines = self.lines(*args)[1]
                self.assertIn(f"Target: {target}", lines)
                self.assertEqual(lines[lines.index(f"Target: {target}") + 1], "[PASS] message core.runtime.enumeration")
                self.assertEqual(lines[-len(tail):], tail)
        self.assertNotIn("Target:", "\n".join(self.lines()[1]))


if __name__ == "__main__":
    unittest.main()
