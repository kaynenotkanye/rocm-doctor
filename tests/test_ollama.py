"""Drive the Ollama target through the CLI with a staged layout and API fixtures."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rocm_doctor import cli
from test_cli import core_report


class OllamaTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.bin = root / "bin"
        self.bin.mkdir()
        self.exe = self.bin / "ollama"
        self.exe.write_text("#!/bin/sh\necho 'ollama version is 1.0'")
        self.exe.chmod(0o755)
        self.lib = root / "lib/ollama"
        self.hip = self.lib / "rocm_v7/libamdhip64.so.7"
        self.hip.parent.mkdir(parents=True)
        self.hip.touch()
        self.model = {"name": "tiny:latest", "digest": "abc"}
        self.responses = {
            "version": {"version": "1.0"},
            "tags": {"models": [self.model]},
            "show": {"model_info": {"general.architecture": "qwen2"}},
            "generate": {"done": True, "eval_count": 3},
            "ps": {"models": [dict(self.model, size=10, size_vram=10)]},
            "unload": {"done": True, "done_reason": "unload"},
        }
        self.calls = []

    def request(self, path, payload=None, timeout=8):
        if payload and payload.get("keep_alive") == 0:
            path = "unload"
        self.calls.append(path)
        result = self.responses[path]
        if isinstance(result, Exception):
            raise result
        return result

    def check(self, code, key, status):
        with patch.object(cli, "diagnose", side_effect=core_report), patch(
                "rocm_doctor.ollama.api", side_effect=self.request), contextlib.redirect_stdout(io.StringIO()) as out:
            result = cli.main(["--target", "ollama", "--target-path", str(self.bin),
                               "--deep", "--model", "tiny", "--json"])
        report = json.loads(out.getvalue())
        self.assertEqual(result, code, report)
        self.assertEqual(report["verification_level"], "functional-ollama")
        findings = {f["id"]: f["status"] for f in report["findings"]}
        self.assertEqual(findings["ollama." + key], status)

    def test_success(self):
        self.check(0, "offload", "PASS")
        self.assertEqual(self.calls, ["version", "tags", "show", "generate", "ps", "unload"])

    def test_missing_binary(self):
        self.exe.unlink()
        self.check(1, "installation", "FAIL")

    def test_unknown_layout(self):
        self.hip.unlink()
        self.check(3, "bundle", "ERROR")

    def test_cpu_installation(self):
        self.hip.unlink()
        (self.lib / "libggml-cpu-x64.so").touch()
        self.check(1, "bundle", "FAIL")

    def test_stopped_service(self):
        self.responses["version"] = ConnectionRefusedError()
        self.check(1, "service", "FAIL")
        self.assertEqual(self.calls, ["version"])

    def test_version_mismatch(self):
        self.responses["version"]["version"] = "2.0"
        self.check(0, "service", "WARN")

    def test_missing_model(self):
        self.responses["tags"]["models"] = []
        self.check(1, "model", "FAIL")
        self.assertNotIn("generate", self.calls)

    def test_cloud_model(self):
        self.responses["show"]["remote_host"] = "https://ollama.com"
        self.check(1, "model", "FAIL")
        self.assertNotIn("generate", self.calls)

    def test_cpu_fallback(self):
        self.responses["ps"]["models"][0]["size_vram"] = 0
        self.check(1, "offload", "FAIL")

    def test_partial_offload(self):
        self.responses["ps"]["models"][0]["size_vram"] = 5
        self.check(0, "offload", "WARN")

    def test_zero_tokens(self):
        self.responses["generate"]["eval_count"] = 0
        self.check(1, "generation", "FAIL")

    def test_timeout(self):
        self.responses["generate"] = TimeoutError()
        self.check(3, "generation", "ERROR")
        self.assertEqual(self.calls[-1], "unload")

    def test_unmatched_loaded_model(self):
        self.responses["ps"]["models"][0]["digest"] = "other"
        self.check(3, "offload", "ERROR")

    def test_incomplete_cleanup(self):
        self.responses["unload"] = {}
        self.check(3, "unload", "ERROR")
