import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from rocm_doctor import cli
from rocm_doctor.checks import summarize
from rocm_doctor.llama_cpp import check_llama_cpp, run_probe


class TargetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="llama cpp ")
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.install("llama-cli")
        self.help = (0, "--list-devices   print list of available devices and exit")
        self.version = (0, "version: 1.1.0-dev (build 1, commit 1715275)")
        self.devices = (0, "Available devices:\n  ROCm0: AMD Instinct MI300X VF (196288 MiB, 195956 MiB free)")
        self.calls = []

    def install(self, name):
        path = self.directory / name
        path.touch()
        path.chmod(0o755)

    def probe(self, path, arg):
        self.calls.append((path, arg))
        return {"--version": self.version, "--help": self.help, "--list-devices": self.devices}[arg]

    def report(self, core="PASS", probe=None):
        report = {"findings": [{"id": "core.runtime.enumeration", "status": core}]}
        check_llama_cpp(report, str(self.directory), probe or self.probe)
        summarize(report)
        return report

    def test_cli_only_and_version_unknown(self):
        self.version = (1, "unsupported option")
        report = self.report()
        self.assertEqual(report["exit_code"], 0)
        by_id = {f["id"]: f["status"] for f in report["findings"]}
        self.assertEqual(by_id["llama.cpp.llama-cli.version"], "WARN")
        self.assertEqual(by_id["llama.cpp.llama-server.discovery"], "SKIP")
        self.assertEqual(by_id["llama.cpp.llama-cli.architecture"], "WARN")

    def test_inventories(self):
        for inventory, code in [
            ("  (none)", 1), ("  Vulkan0: AMD Radeon GPU", 1),
            ("", 3), ("junk ROCm0: AMD", 3), ("  CUDA0: unknown", 3),
        ]:
            with self.subTest(inventory=inventory):
                self.devices = (0, "Available devices:\n" + inventory)
                self.assertEqual(self.report()["exit_code"], code)
        self.devices = (1, "Available devices:\n  ROCm0: AMD")
        self.assertEqual(self.report()["exit_code"], 3)

    def test_loader_and_architecture_errors(self):
        for msg, key in [("error while loading shared libraries: libggml.so", "runtime"),
                         ("symbol lookup error: undefined symbol: hipFoo", "runtime"),
                         ("HIP error: no kernel image is available for execution", "architecture")]:
            self.devices = (1, msg)
            report = self.report()
            self.assertEqual(report["exit_code"], 1)
            self.assertEqual(report["findings"][-2]["id"], "llama.cpp.llama-cli." + key)

    def test_partial_installation_failure(self):
        self.install("llama-server")
        def mixed(path, arg):
            if path.endswith("llama-server"):
                raise TimeoutError("timed out")
            return self.probe(path, arg)
        report = self.report(probe=mixed)
        self.assertEqual(report["exit_code"], 3)
        self.assertEqual(report["findings"][-1]["id"], "llama.cpp.llama-server.probe")

    def test_no_unsupported_or_prerequisite_blocked_probe(self):
        self.help = (0, "other options")
        self.assertEqual(self.report()["exit_code"], 3)
        self.assertNotIn("--list-devices", [arg for _, arg in self.calls])
        self.calls.clear()
        self.assertEqual(self.report(core="FAIL")["exit_code"], 1)
        self.assertEqual(self.calls, [])

    def test_path_and_explicit_override(self):
        with patch.dict(os.environ, PATH=str(self.directory)):
            for path, code in [(None, 0), (str(self.directory / "invalid"), 1)]:
                report = {"findings": [{"id": "core.runtime.enumeration", "status": "PASS"}]}
                check_llama_cpp(report, path, self.probe)
                summarize(report)
                self.assertEqual(report["exit_code"], code)

    def test_args_without_hardware(self):
        with patch.object(cli, "diagnose", side_effect=AssertionError), contextlib.redirect_stderr(io.StringIO()):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(cli.main(["--list-targets"]), 0)
                self.assertEqual(out.getvalue().splitlines(), ["llama.cpp", "pytorch", "peft", "diffusers", "ollama", "vllm", "comfyui"])
            for args in [["--target", "unknown"], ["--target-path", "/tmp"],
                         ["--list-targets", "--target", "llama.cpp"]]:
                with self.assertRaises(SystemExit) as error:
                    cli.main(args)
                self.assertEqual(error.exception.code, 2)

    def test_process_bounds(self):
        with self.assertRaises(TimeoutError):
            run_probe(sys.executable, "-c", "import time; time.sleep(20)", timeout=0.1)
        with self.assertRaises(ValueError):
            run_probe(sys.executable, "-c", "print('x' * 1000000)", limit=1024)
